"""Short pilot training on an existing Student and optimizer."""

import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from student.encode import pad_batch, token_counts
from student.model import diagnostics, load_adapter, save_adapter, set_mode


class PilotDataError(RuntimeError):
    """An invariant shared by independent runs was violated."""


class PilotStepError(RuntimeError):
    """A numerical or update failure limited to a particular run."""


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 100
    lr: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    micro_batch_size: int = 1
    accumulation: int = 1
    checkpoints: tuple[int, ...] = (10, 20, 50, 100)

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.steps, self.micro_batch_size, self.accumulation)):
            raise ValueError("steps, micro_batch_size and accumulation must be positive integers")
        if not (math.isfinite(self.lr) and self.lr > 0 and math.isfinite(self.eps) and self.eps > 0
                and math.isfinite(self.weight_decay) and self.weight_decay >= 0):
            raise ValueError("Invalid AdamW learning rate, epsilon or weight decay")
        if len(self.betas) != 2 or not all(0 <= b < 1 for b in self.betas):
            raise ValueError("AdamW betas must be in [0, 1)")
        if any(type(n) is not int or n < 1 for n in self.checkpoints):
            raise ValueError("Checkpoint steps must be positive integers")


def adamw(student, config, **updates):
    return create_optimizer(student, lr=config.lr, betas=config.betas, eps=config.eps,
                            weight_decay=config.weight_decay, **updates)


def create_optimizer(student, *, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                     gradient_clip_norm=None, scheduler_step_size=None, scheduler_gamma=0.1):
    """Create AdamW and bind the optional update state to its lifetime."""
    import torch

    if gradient_clip_norm is not None and not (math.isfinite(gradient_clip_norm) and gradient_clip_norm > 0):
        raise ValueError("Gradient clipping requires a positive finite maximum norm")
    if scheduler_step_size is not None and (
        type(scheduler_step_size) is not int or scheduler_step_size < 1
        or not (math.isfinite(scheduler_gamma) and scheduler_gamma > 0)
    ):
        raise ValueError("StepLR requires a positive step size and gamma")
    set_mode(student, training=True)
    trainable = [p for p in student.model.parameters() if p.requires_grad]
    scaler = None
    if student.base.dtype == "float16":
        if not trainable or any(p.device.type != "cuda" or p.dtype != torch.float32 for p in trainable):
            raise ValueError("FP16 training requires CUDA and FP32 trainable adapter parameters")
        scaler = torch.amp.GradScaler("cuda", init_scale=4096)
    optimizer = torch.optim.AdamW(
        trainable, lr=lr, betas=betas,
        eps=eps, weight_decay=weight_decay, amsgrad=False, maximize=False,
        foreach=False, capturable=False, differentiable=False, fused=False,
    )
    options = {}
    if gradient_clip_norm is not None:
        options["gradient_clip_norm"] = gradient_clip_norm
    scheduler = None
    if scheduler_step_size is not None:
        options.update(scheduler_step_size=scheduler_step_size, scheduler_gamma=scheduler_gamma)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, scheduler_step_size, gamma=scheduler_gamma)
    if scaler is not None or options:
        optimizer._student_updates = SimpleNamespace(scaler=scaler, scheduler=scheduler, options=options)
    return optimizer


_DEFAULT_UPDATES = SimpleNamespace(scaler=None, scheduler=None, options={})


def _optimizer_updates(optimizer):
    return getattr(optimizer, "_student_updates", _DEFAULT_UPDATES)


def _update_checkpoint(optimizer):
    updates = _optimizer_updates(optimizer)
    if updates is _DEFAULT_UPDATES:
        return {}
    return {"updates": {"options": updates.options,
                        "scaler": updates.scaler.state_dict() if updates.scaler is not None else None,
                        "scheduler": updates.scheduler.state_dict() if updates.scheduler is not None else None}}


def _restore_optimizer(optimizer, saved, step):
    current = _update_checkpoint(optimizer).get("updates")
    prior = saved.get("updates")
    if (current is None) != (prior is None) or (current is not None and (
        current["options"] != prior["options"]
        or any((current[key] is None) != (prior[key] is None) for key in ("scaler", "scheduler"))
    )):
        raise ValueError("Checkpoint precision, clipping or scheduler state does not match the optimizer")
    optimizer.load_state_dict(saved["optimizer"])
    updates = _optimizer_updates(optimizer)
    if updates.scaler is not None:
        updates.scaler.load_state_dict(prior["scaler"])
    if updates.scheduler is not None:
        updates.scheduler.load_state_dict(prior["scheduler"])
    _check_scheduler_step(optimizer, step)


def _check_scheduler_step(optimizer, step):
    updates = _optimizer_updates(optimizer)
    scheduler = updates.scheduler
    if scheduler is not None and (
        scheduler.last_epoch != step or scheduler.step_size != updates.options["scheduler_step_size"]
        or scheduler.gamma != updates.options["scheduler_gamma"]
        or scheduler.get_last_lr() != [group["lr"] for group in optimizer.param_groups]
    ):
        raise ValueError("Scheduler state does not match the optimizer update boundary")


def seed_run(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def write_json(path, payload):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "record.json"
        temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(path)


def log_event(stream, event):
    stream.write(json.dumps(event, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def fingerprint(rows, config, run_identity):
    """Bind resume to the exact encoded data order and run configuration."""
    digest = hashlib.sha256(json.dumps(run_identity, sort_keys=True).encode())
    digest.update(repr(config).encode())
    for question_id, feature in rows:
        digest.update(json.dumps([question_id, feature], sort_keys=True).encode())
    return digest.hexdigest()


def _rng_state(device):
    import numpy as np
    import torch

    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def _restore_rng(rng, device):
    import numpy as np
    import torch

    if (device.type == "cuda") != (rng["cuda"] is not None):
        raise ValueError("Resume requires the same CPU/CUDA device type")
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"], device)


def restore_training(checkpoint, base, config, signature):
    """Restore a trusted local pilot checkpoint at an optimizer-step boundary."""
    import torch

    path = Path(checkpoint)
    state = torch.load(path / "training.pt", map_location="cpu", weights_only=False)
    if state.get("format") != 1 or state.get("signature") != signature:
        raise ValueError("Checkpoint does not match this pilot, hyperparameters and encoded data")
    position = state["progress"]
    if not (0 <= position["step"] <= config.steps
            and position["data_position"] == position["step"] * config.micro_batch_size * config.accumulation):
        raise ValueError("Invalid checkpoint step or data position")
    student = load_adapter(path / "adapter", base=base, training=True)
    optimizer = adamw(student, config, **state.get("updates", {}).get("options", {}))
    _restore_optimizer(optimizer, state, position["step"])
    _restore_rng(state["rng"], next(student.model.parameters()).device)
    return student, optimizer, position


def _checkpoint(path, student, optimizer, progress, signature, device):
    import torch

    target = path / f"step-{progress['step']:04d}"
    if target.exists():
        existing = torch.load(target / "training.pt", map_location="cpu", weights_only=False)
        counters = ("step", "data_position", "sequence_tokens", "supervised_tokens", "padding_tokens")
        if (existing.get("format") != 1 or existing.get("signature") != signature
                or any(existing["progress"].get(key) != progress[key] for key in counters)
                or existing.get("updates") != _update_checkpoint(optimizer).get("updates")):
            raise ValueError(f"Existing pilot checkpoint does not match the update: {target}")
        return target
    with TemporaryDirectory(dir=path) as tmp:
        staged = Path(tmp) / "checkpoint"
        staged.mkdir()
        save_adapter(student, staged / "adapter")
        torch.save({"format": 1, "signature": signature, "progress": progress,
                    "optimizer": optimizer.state_dict(), "rng": _rng_state(device),
                    **_update_checkpoint(optimizer)}, staged / "training.pt")
        staged.rename(target)
    return target


class _Updates:
    """Shared token-weighted optimizer update for pilot and formal training."""

    def __init__(self, student, optimizer, tokenizer, micro_batch_size):
        import torch

        self.student = student
        self.optimizer = optimizer
        self.updates = _optimizer_updates(optimizer)
        self.tokenizer = tokenizer
        self.micro_batch_size = micro_batch_size
        set_mode(student, training=True)
        self.trainable = [p for p in student.model.parameters() if p.requires_grad]
        self.frozen = [(p, p._version) for p in student.model.parameters() if not p.requires_grad]
        if not self.trainable or not diagnostics(student)["frozen_parameters_valid"]:
            raise PilotDataError("The student does not have the expected trainable adapter parameters")
        optimizer_ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        if sorted(optimizer_ids) != sorted(id(p) for p in self.trainable):
            raise PilotDataError("Optimizer parameters do not match the current trainable set")
        self.device = self.trainable[0].device
        if (student.base.dtype == "float16") != (self.updates.scaler is not None):
            raise ValueError("Create the optimizer for this student's precision with create_optimizer()")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

    def step(self, features, log, context):
        import torch

        batches = [pad_batch(self.tokenizer, features[i:i + self.micro_batch_size])
                   for i in range(0, len(features), self.micro_batch_size)]
        counts = [token_counts(batch) for batch in batches]
        weights = [c["supervised_tokens"] for c in counts]
        total_weight = sum(weights)
        device = self.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        tick = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        scaler = self.updates.scaler
        scale = scaler.get_scale() if scaler is not None else None
        losses = []
        for batch, count in zip(batches, weights, strict=True):
            inputs = {name: torch.tensor(data, dtype=torch.long, device=device) for name, data in batch.items()}
            if scaler is None:
                loss = self.student.model(**inputs).loss * (count / total_weight)
            else:
                with torch.autocast("cuda", dtype=torch.float16):
                    mean_loss = self.student.model(**inputs).loss
                loss = mean_loss.float() * (count / total_weight)
            if not torch.isfinite(loss).item():
                log_event(log, {**context, "event": "nonfinite_loss"})
                raise PilotStepError(f"Non-finite loss at step {context['step']}")
            (scaler.scale(loss) if scaler is not None else loss).backward()
            losses.append(loss.detach())
        if any(p.grad is None for p in self.trainable):
            raise PilotDataError(f"Missing gradient on a trainable parameter at step {context['step']}")
        if scaler is not None:
            scaler.unscale_(self.optimizer)
        norm = torch.stack([p.grad.detach().float().norm() for p in self.trainable]).norm().item()
        if not math.isfinite(norm):
            if scaler is not None:
                scaler.update()
            log_event(log, {**context, "event": "nonfinite_gradient", "gradient_finite": False})
            raise PilotStepError(f"Non-finite gradient at step {context['step']}")
        if any(p.requires_grad or p.grad is not None or p._version != version for p, version in self.frozen):
            raise PilotDataError(f"Frozen base changed or received gradients at step {context['step']}")
        clip = self.updates.options.get("gradient_clip_norm")
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(self.trainable, clip, error_if_nonfinite=True)
        before = [p.detach().clone() for p in self.trainable]
        rates = [group["lr"] for group in self.optimizer.param_groups]
        if scaler is None:
            self.optimizer.step()
        else:
            scaler.step(self.optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                log_event(log, {**context, "event": "fp16_step_skipped", "loss_scale": scale})
                raise PilotStepError(f"GradScaler skipped the optimizer update at step {context['step']}")
        with torch.no_grad():
            changed = torch.stack([(p != old).any() for p, old in zip(self.trainable, before, strict=True)]).any().item()
            finite = torch.stack([torch.isfinite(p).all() for p in self.trainable]).all().item()
        if any(p._version != version for p, version in self.frozen):
            raise PilotDataError(f"Optimizer changed a frozen parameter at step {context['step']}")
        if not finite:
            log_event(log, {**context, "event": "nonfinite_update", "gradient_finite": True})
            raise PilotStepError(f"Non-finite adapter update at step {context['step']}")
        if self.updates.scheduler is not None:
            self.updates.scheduler.step()
        del before
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - tick
        step_counts = {key: sum(c[key] for c in counts)
                       for key in ("sequence_tokens", "supervised_tokens", "padding_tokens")}
        allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
        return {"loss": torch.stack(losses).sum().item(), "gradient_norm": norm, "gradient_finite": True,
                "adapter_updated": changed, "base_frozen": True, "learning_rates": rates,
                "seconds": elapsed, **step_counts, "tokens_per_second": step_counts["sequence_tokens"] / elapsed,
                "peak_allocated": allocated, "peak_reserved": reserved}


def _reconcile_steps(path, step):
    """Remove uncommitted updates before replay and record the rollback."""
    if not path.exists():
        return
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    kept, rolled_back = [], []
    for i, line in enumerate(lines):
        try:
            item = json.loads(line)
        except (UnicodeError, ValueError):
            if i != len(lines) - 1 or line.endswith(b"\n"):
                raise
            rolled_back.append({"event": "incomplete_log_line", "bytes": len(line)})
            continue
        boundary = item.get("step", item.get("from_step", 0))
        if boundary <= step and line.endswith(b"\n"):
            kept.append(line)
        else:
            rolled_back.append(item)
    if rolled_back:
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / "steps.jsonl"
            staged.write_bytes(b"".join(kept))
            with staged.open("a", encoding="utf-8") as log:
                log_event(log, {"event": "rollback", "step": step,
                                "discarded_uncommitted_events": len(rolled_back), "abandoned_events": rolled_back})
            staged.replace(path)


def train(student, optimizer, tokenizer, rows, config, output, *, signature, stop_requested=lambda: False,
          progress=None):
    """Keep the pilot's complete-batch API and format-1 checkpoints."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    budget = config.micro_batch_size * config.accumulation
    if len(rows) < config.steps * budget:
        raise PilotDataError("There are fewer prepared questions than the training budget requires")
    totals = {"step": 0, "data_position": 0, "train_seconds": 0.0, "sequence_tokens": 0,
              "supervised_tokens": 0, "padding_tokens": 0, "peak_allocated": 0, "peak_reserved": 0,
              "updated_steps": 0} if progress is None else dict(progress)
    start = totals["step"]
    _check_scheduler_step(optimizer, start)
    checkpoint = None
    updates = _Updates(student, optimizer, tokenizer, config.micro_batch_size)
    log_path = output / "steps.jsonl"
    if progress is not None:
        if any(int(path.name.removeprefix("step-")) > start
               for path in output.glob("step-*") if (path / "training.pt").is_file()):
            raise ValueError("A newer pilot checkpoint exists in this output directory")
        _reconcile_steps(log_path, start)
    with log_path.open("a", encoding="utf-8") as log:
        log_event(log, {"event": "start", "from_step": start, "planned_steps": config.steps})
        for step in range(start + 1, config.steps + 1):
            if stop_requested():
                break
            selected = rows[totals["data_position"]:totals["data_position"] + budget]
            context = {"step": step, "question_ids": [question_id for question_id, _ in selected]}
            metrics = updates.step([feature for _, feature in selected], log, context)
            totals.update(step=step, data_position=totals["data_position"] + budget,
                          train_seconds=totals["train_seconds"] + metrics["seconds"],
                          updated_steps=totals["updated_steps"] + int(metrics["adapter_updated"]),
                          peak_allocated=max(totals["peak_allocated"], metrics["peak_allocated"]),
                          peak_reserved=max(totals["peak_reserved"], metrics["peak_reserved"]))
            for key in ("sequence_tokens", "supervised_tokens", "padding_tokens"):
                totals[key] += metrics[key]
            log_event(log, {"event": "step", **context, **metrics})
            if step in config.checkpoints or step == config.steps or stop_requested():
                checkpoint = _checkpoint(output, student, optimizer, totals, signature, updates.device)
        if totals["step"] and (checkpoint is None or checkpoint.name != f"step-{totals['step']:04d}"):
            checkpoint = _checkpoint(output, student, optimizer, totals, signature, updates.device)
    totals["status"] = "completed" if totals["step"] == config.steps else "partial"
    totals["checkpoint"] = checkpoint.name if checkpoint else None
    totals["tokens_per_second"] = totals["sequence_tokens"] / totals["train_seconds"] if totals["train_seconds"] else None
    write_json(output / "training_summary.json", totals)
    return totals
