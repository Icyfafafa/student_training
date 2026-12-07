"""Ordered SFT rounds on one Student and one AdamW optimizer."""

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from student.data import load_samples
from student.encode import DEFAULT_MAX_LENGTH, EncodedSample, encode_samples, token_counts
from student.model import load_adapter, save_adapter, set_mode
from student.train import (
    _Updates, _check_scheduler_step, _optimizer_updates, _reconcile_steps, _restore_optimizer, _restore_rng,
    _rng_state, _update_checkpoint, create_optimizer, log_event, write_json,
)

LIMITS = ("steps", "questions", "sequence_tokens", "supervised_tokens")


@dataclass(frozen=True)
class Budget:
    steps: int | None = None
    questions: int | None = None
    sequence_tokens: int | None = None
    supervised_tokens: int | None = None

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in asdict(self).values() if n is not None):
            raise ValueError("Budget limits must be nonnegative integers or None")


@dataclass(frozen=True)
class CheckpointPolicy:
    steps: tuple[int, ...] = ()
    questions: tuple[int, ...] = ()
    sequence_tokens: tuple[int, ...] = ()
    supervised_tokens: tuple[int, ...] = ()
    round_end: bool = True
    training_end: bool = True

    def __post_init__(self):
        for key in LIMITS:
            thresholds = tuple(getattr(self, key))
            if any(type(n) is not int or n < 1 for n in thresholds):
                raise ValueError("Checkpoint thresholds must be positive integers")
            object.__setattr__(self, key, tuple(sorted(set(thresholds))))


@dataclass(frozen=True)
class TrainingSample:
    question_id: str
    strategy: str
    features: EncodedSample


def prepare_round(tokenizer, strategy=None, question_ids=None, *, assignments=None,
                  add_instruction=False, max_length=DEFAULT_MAX_LENGTH):
    """Encode an ordered train_ready subset, all of one strategy, or ordered (ID, strategy) pairs."""
    if assignments is None:
        rows = load_samples(strategy, question_ids=question_ids)
        strategies = [strategy] * len(rows)
    else:
        if strategy is not None or question_ids is not None:
            raise ValueError("Supply a strategy and optional IDs, or assignments")
        assignments = list(assignments)
        grouped = defaultdict(list)
        for question_id, label in assignments:
            grouped[label].append(question_id)
        lookup = {(row["id"], label): row for label, ids in grouped.items()
                  for row in load_samples(label, question_ids=list(dict.fromkeys(ids)))}
        rows = [lookup[question_id, label] for question_id, label in assignments]
        strategies = [label for _, label in assignments]
    encoded = encode_samples(tokenizer, rows, add_instruction=add_instruction, max_length=max_length)
    return [TrainingSample(row["id"], label, feature)
            for row, label, feature in zip(rows, strategies, encoded, strict=True)]


@dataclass(frozen=True)
class Progress:
    steps: int = 0
    questions: int = 0
    sequence_tokens: int = 0
    supervised_tokens: int = 0
    padding_tokens: int = 0
    updated_steps: int = 0
    train_seconds: float = 0.0
    peak_allocated: int = 0
    peak_reserved: int = 0
    loss_token_sum: float = 0.0

    def advance(self, questions, metrics):
        return Progress(self.steps + 1, self.questions + questions,
                        self.sequence_tokens + metrics["sequence_tokens"],
                        self.supervised_tokens + metrics["supervised_tokens"],
                        self.padding_tokens + metrics["padding_tokens"],
                        self.updated_steps + int(metrics["adapter_updated"]), self.train_seconds + metrics["seconds"],
                        max(self.peak_allocated, metrics["peak_allocated"]),
                        max(self.peak_reserved, metrics["peak_reserved"]),
                        self.loss_token_sum + metrics["loss"] * metrics["supervised_tokens"])


@dataclass(frozen=True)
class RoundProgress:
    id: str
    signature: str
    budget: Budget
    progress: Progress = Progress()
    stop_reason: str | None = None


@dataclass(frozen=True)
class TrainingState:
    run_id: str
    identity: dict
    total_budget: Budget
    progress: Progress = Progress()
    round: RoundProgress | None = None
    round_ids: tuple[str, ...] = ()
    finished: bool = False


@dataclass(frozen=True)
class RoundResult:
    state: TrainingState
    checkpoints: tuple[Path, ...]
    metrics: dict


def _json(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _base_identity(config):
    return {key: value for key, value in asdict(config).items() if key not in ("local_dir", "local_files_only")}


def _identity(student, optimizer, steps):
    import torch

    set_mode(student, training=True)
    params = [p for p in student.model.parameters() if p.requires_grad]
    if student.lora is None or student.lora.bias != "none":
        raise ValueError("Rounds require a LoRA Student with a frozen base and no trainable base biases")
    if type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups) != 1:
        raise ValueError("Rounds require a single AdamW parameter group")
    group = optimizer.param_groups[0]
    if [id(p) for p in group["params"]] != [id(p) for p in params]:
        raise ValueError("AdamW must contain the trainable adapter parameters in model order")
    if any(group.get(flag) is not False for flag in
           ("amsgrad", "maximize", "capturable", "differentiable", "fused", "foreach")):
        raise ValueError("Use create_optimizer() for the supported AdamW update settings")
    # AdamW updates every adapter parameter, including parameters with zero-valued gradients.
    for p in params:
        slot = optimizer.state.get(p)
        if ((slot is None and steps != 0) or (slot is not None and slot["step"].item() != steps)):
            raise ValueError("Optimizer update counters do not match the supplied training state")
    if group["lr"] <= 0:
        raise ValueError("Training requires a positive learning rate")
    _check_scheduler_step(optimizer, steps)
    updates = _optimizer_updates(optimizer)
    optimizer_config = {key: group[key] for key in ("lr", "betas", "eps", "weight_decay")}
    if updates.scheduler is not None:
        optimizer_config["lr"] = group["initial_lr"]
    return _json({"base": _base_identity(student.base), "lora": asdict(student.lora), "seed": student.initialization_seed,
                  "optimizer": optimizer_config, **({"updates": updates.options} if updates.options else {})})


def _sample_counts(sample):
    feature = sample.features
    ids, labels = feature["input_ids"], feature["labels"]
    if (not sample.question_id or not sample.strategy or not ids or len(labels) != len(ids)
            or feature["attention_mask"] != [1] * len(ids) or labels[0] != -100
            or any(label != -100 and label != token for label, token in zip(labels, ids, strict=True))):
        raise ValueError(f"Invalid unpadded causal training sample: {sample.question_id}")
    counts = token_counts(feature)
    return counts["sequence_tokens"], counts["supervised_tokens"]


def _signature(samples, budget, checkpoints, micro_batch_size, accumulation, final_round, pad_id):
    def add(value):
        digest.update(json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8"))
        digest.update(b"\n")

    digest = hashlib.sha256()
    add([asdict(budget), asdict(checkpoints), micro_batch_size, accumulation, final_round, pad_id])
    for sample in samples:
        add([sample.question_id, sample.strategy, sample.features])
    return digest.hexdigest()


def _output(path, state):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    manifest = path / "rounds.json"
    record = {"run_id": state.run_id, "identity": state.identity, "total_budget": asdict(state.total_budget)}
    if manifest.exists():
        if _load_json(manifest) != record:
            raise ValueError(f"Training state does not belong to {path}")
    elif any(path.iterdir()):
        raise ValueError(f"Use an empty directory for a new training history: {path}")
    else:
        write_json(manifest, record)
    if any(int(p.name.removeprefix("step-")) > state.progress.steps
           for p in path.glob("step-*") if (p / "checkpoint.json").is_file()):
        raise ValueError("A newer checkpoint exists in this output directory")
    tip = path / f"step-{state.progress.steps:08d}" / "checkpoint.json"
    if not state.finished and tip.is_file() and _load_json(tip)["state"]["finished"]:
        raise ValueError("The saved training history is finalized")
    return path


def _usage(progress, budget):
    return {key: {"limit": limit, "actual": getattr(progress, key),
                  "remaining": None if limit is None else limit - getattr(progress, key)}
            for key, limit in asdict(budget).items()}


def _budgets(state):
    return {"round": _usage(state.round.progress, state.round.budget),
            "global": _usage(state.progress, state.total_budget)}


def _metrics(progress):
    return {**asdict(progress),
            "mean_loss": progress.loss_token_sum / progress.supervised_tokens if progress.supervised_tokens else None,
            "tokens_per_second": progress.sequence_tokens / progress.train_seconds if progress.train_seconds else None}


def _adapter_hashes(path):
    hashes = {}
    for name in ("student_adapter.json", "adapter_config.json", "adapter_model.safetensors"):
        with (path / name).open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


def _save(output, student, optimizer, state, triggers):
    import torch

    path = output / f"step-{state.progress.steps:08d}"
    record = {"format": 2, "state": _json(asdict(state)), "budgets": _budgets(state), "triggers": triggers}
    if path.exists():
        prior = _load_json(path / "checkpoint.json")
        previous = prior["state"]
        current = record["state"]
        same_update = {**previous, "finished": state.finished} == current
        # Empty rounds may close after the last optimizer update without changing its saved tensors.
        empty_round_transition = (state.round.progress.steps == 0
                                  and all(previous[key] == current[key]
                                          for key in ("run_id", "identity", "total_budget", "progress"))
                                  and previous["round_ids"] == current["round_ids"][:len(previous["round_ids"])])
        if not (same_update or empty_round_transition):
            raise ValueError(f"Existing checkpoint describes a different training state: {path}")
        if _optimizer_updates(optimizer).scaler is not None or state.identity.get("updates"):
            existing = torch.load(path / "training.pt", map_location="cpu", weights_only=False)
            if existing.get("updates") != _update_checkpoint(optimizer).get("updates"):
                raise ValueError(f"Existing checkpoint has different optimizer update settings or state: {path}")
        record["triggers"] = prior["triggers"] + [trigger for trigger in triggers if trigger not in prior["triggers"]]
        write_json(path / "checkpoint.json", record)
        return path
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp) / "checkpoint"
        staged.mkdir()
        save_adapter(student, staged / "adapter")
        torch.save({"format": 2, "run_id": state.run_id, "step": state.progress.steps,
                    "adapter_sha256": _adapter_hashes(staged / "adapter"),
                    "optimizer": optimizer.state_dict(), "rng": _rng_state(next(student.model.parameters()).device),
                    **_update_checkpoint(optimizer)},
                   staged / "training.pt")
        write_json(staged / "checkpoint.json", record)
        staged.rename(path)
    return path


def restore_round(checkpoint, base):
    """Restore a trusted format-2 checkpoint; train_round checks any active round's data signature."""
    import torch

    path = Path(checkpoint)
    record = _load_json(path / "checkpoint.json")
    saved = torch.load(path / "training.pt", map_location="cpu", weights_only=False)
    values = record["state"]
    if record["format"] != 2 or (saved["format"], saved["run_id"], saved["step"]) != (
            2, values["run_id"], values["progress"]["steps"]):
        raise ValueError("Round checkpoint state and optimizer do not match")
    if _adapter_hashes(path / "adapter") != saved["adapter_sha256"]:
        raise ValueError("Adapter files do not match the saved optimizer checkpoint")
    if _base_identity(base) != values["identity"]["base"]:
        raise ValueError("Base configuration does not match the round checkpoint")
    current = values["round"]
    state = TrainingState(values["run_id"], values["identity"], Budget(**values["total_budget"]),
                          Progress(**values["progress"]), RoundProgress(
                              current["id"], current["signature"], Budget(**current["budget"]),
                              Progress(**current["progress"]), current["stop_reason"]),
                          tuple(values["round_ids"]), values["finished"])
    if (not state.round_ids or state.round_ids[-1] != state.round.id
            or len(set(state.round_ids)) != len(state.round_ids)
            or any(not 0 <= getattr(state.round.progress, key) <= getattr(state.progress, key) for key in LIMITS)
            or any(item["remaining"] is not None and item["remaining"] < 0
                   for usage in _budgets(state).values() for item in usage.values())):
        raise ValueError("Invalid round checkpoint counters or budgets")
    student = load_adapter(path / "adapter", base=base, training=True)
    optimizer = create_optimizer(student, **state.identity["optimizer"], **state.identity.get("updates", {}))
    _restore_optimizer(optimizer, saved, state.progress.steps)
    if _identity(student, optimizer, state.progress.steps) != state.identity:
        raise ValueError("Restored model or optimizer does not match the training identity")
    _restore_rng(saved["rng"], next(student.model.parameters()).device)
    return student, optimizer, state


def _limit(state, addition):
    for scope, progress, budget in (("global", state.progress, state.total_budget),
                                    ("round", state.round.progress, state.round.budget)):
        for key in LIMITS:
            cap = getattr(budget, key)
            used = getattr(progress, key)
            if cap is not None and (used >= cap or used + addition.get(key, 0) > cap):
                return f"{scope}_{key}_limit"
    return None


def _next_reason(state, sizes):
    position = state.round.progress.questions
    if position == len(sizes):
        return _limit(state, {}) or "data_exhausted"
    seq, supervised = sizes[position]
    return _limit(state, {"steps": 1, "questions": 1, "sequence_tokens": seq, "supervised_tokens": supervised})


def _batch_end(state, sizes, effective_size):
    start = state.round.progress.questions
    seq = supervised = 0
    for end in range(start, min(start + effective_size, len(sizes))):
        n, m = sizes[end]
        seq += n
        supervised += m
        if _limit(state, {"steps": 1, "questions": end - start + 1,
                          "sequence_tokens": seq, "supervised_tokens": supervised}):
            return end
    return min(start + effective_size, len(sizes))


def _thresholds(before, after, policy):
    return [{"type": "threshold", "scope": "global", "metric": key, "target": threshold,
             "actual": getattr(after, key), "overshoot": getattr(after, key) - threshold}
            for key in LIMITS for threshold in getattr(policy, key)
            if getattr(before, key) < threshold <= getattr(after, key)]


def _close(state, reason, final_round):
    return replace(state, round=replace(state.round, stop_reason=reason),
                   finished=final_round or reason.startswith("global_"))


def train_round(student, optimizer, tokenizer, samples, output, *, round_id, state=None, budget=Budget(),
                total_budget=None, checkpoints=CheckpointPolicy(), micro_batch_size=1, accumulation=1,
                final_round=False, stop_requested=lambda: False):
    """Run or resume one round under strict budgets. No sample or optimizer is reset between rounds."""
    if not isinstance(round_id, str) or not round_id.strip():
        raise ValueError("A nonempty round ID is required")
    if any(type(n) is not int or n < 1 for n in (micro_batch_size, accumulation)):
        raise ValueError("Micro-batch size and accumulation must be positive integers")
    samples = list(samples)
    sizes = [_sample_counts(sample) for sample in samples]
    signature = _signature(samples, budget, checkpoints, micro_batch_size, accumulation, final_round,
                           tokenizer.pad_token_id)
    identity = _identity(student, optimizer, state.progress.steps if state else 0)
    if state is None:
        state = TrainingState(uuid4().hex, identity, total_budget or Budget())
    elif state.finished or identity != state.identity or (total_budget is not None and total_budget != state.total_budget):
        raise ValueError("Training ended or model, optimizer or global budget changed")
    if state.round is not None and state.round.stop_reason is None:
        if state.round.id != round_id or state.round.signature != signature:
            raise ValueError("Resume the active round with its original ordered samples and configuration")
        local = state.round.progress
        if (not 0 <= local.questions <= len(samples) or local.questions != local.steps * micro_batch_size * accumulation
                or sum(seq for seq, _ in sizes[:local.questions]) != local.sequence_tokens
                or sum(sup for _, sup in sizes[:local.questions]) != local.supervised_tokens):
            raise ValueError("Saved round counters do not match the prepared data prefix")
    else:
        if round_id in state.round_ids:
            raise ValueError(f"Round ID was already used: {round_id}")
        state = replace(state, round=RoundProgress(round_id, signature, budget), round_ids=(*state.round_ids, round_id))

    output = _output(output, state)
    path = output / "steps.jsonl"
    _reconcile_steps(path, state.progress.steps)
    saved = []
    updates = _Updates(student, optimizer, tokenizer, micro_batch_size)
    with path.open("a", encoding="utf-8") as log:
        log_event(log, {"event": "round_start", "round_id": round_id, "step": state.progress.steps,
                        "round_step": state.round.progress.steps, "signature": signature, "budgets": _budgets(state),
                        "micro_batch_size": micro_batch_size, "accumulation": accumulation, "final_round": final_round,
                        "checkpoint_policy": asdict(checkpoints),
                        "assignments": [[sample.question_id, sample.strategy] for sample in samples]})
        reason = _next_reason(state, sizes)
        if reason:
            state = _close(state, reason, final_round)
            if state.finished and checkpoints.training_end and state.progress.steps:
                saved.append(_save(output, student, optimizer, state, [{"type": "training_end", "reason": reason}]))
        while reason is None:
            if stop_requested():
                break
            before = state.progress
            local = state.round.progress
            end = _batch_end(state, sizes, micro_batch_size * accumulation)
            batch = samples[local.questions:end]
            context = {"step": before.steps + 1, "round_id": round_id, "round_step": local.steps + 1,
                       "question_ids": [sample.question_id for sample in batch],
                       "strategies": [sample.strategy for sample in batch]}
            metrics = updates.step([sample.features for sample in batch], log, context)
            state = replace(state, progress=before.advance(len(batch), metrics),
                            round=replace(state.round, progress=local.advance(len(batch), metrics)))
            reason = _next_reason(state, sizes)
            triggers = _thresholds(before, state.progress, checkpoints)
            if reason:
                state = _close(state, reason, final_round)
                if checkpoints.round_end:
                    triggers.append({"type": "round_end", "reason": reason})
                if state.finished and checkpoints.training_end:
                    triggers.append({"type": "training_end", "reason": reason})
            log_event(log, {"event": "step", **context, **metrics, "round": asdict(state.round.progress),
                            "global": asdict(state.progress), "checkpoint_triggers": triggers})
            if triggers:
                saved.append(_save(output, student, optimizer, state, triggers))
        if reason is None and state.round.progress.steps:
            name = _save(output, student, optimizer, state, [{"type": "interruption"}])
            if name not in saved:
                saved.append(name)
            log_event(log, {"event": "checkpoint", "step": state.progress.steps, "round_id": round_id,
                            "checkpoint": name.name, "triggers": [{"type": "interruption"}]})
        report = {"round_id": round_id, "status": "completed" if reason else "partial",
                  "stop_reason": reason or "interrupted", "training_finished": state.finished,
                  "round": _metrics(state.round.progress), "global": _metrics(state.progress), "budgets": _budgets(state),
                  "checkpoints": [item.name for item in saved]}
        log_event(log, {"event": "round_stop", "step": state.progress.steps, **report})
    write_json(output / "training_summary.json", report)
    return RoundResult(state, tuple(saved), report)


def finish_training(student, optimizer, state, output):
    """Finalize after an external controller decides to stop at a completed round."""
    if state.round is None or state.round.stop_reason is None:
        raise ValueError("Complete the active round before finalizing training")
    if _identity(student, optimizer, state.progress.steps) != state.identity:
        raise ValueError("Model or optimizer changed before finalization")
    output = _output(output, state)
    if state.finished:
        raise ValueError("Training is already finalized")
    state = replace(state, finished=True)
    checkpoints = ()
    if state.progress.steps:
        checkpoint = _save(output, student, optimizer, state, [{"type": "training_end", "reason": "finalized"}])
        checkpoints = (checkpoint,)
    report = {"round_id": state.round.id, "status": "completed", "stop_reason": "finalized",
              "training_finished": True, "round": _metrics(state.round.progress), "global": _metrics(state.progress),
              "budgets": _budgets(state), "checkpoints": [item.name for item in checkpoints]}
    with (output / "steps.jsonl").open("a", encoding="utf-8") as log:
        log_event(log, {"event": "training_end", "step": state.progress.steps, **report})
    write_json(output / "training_summary.json", report)
    return RoundResult(state, checkpoints, report)
