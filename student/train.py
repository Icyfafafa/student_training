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


def adamw(student, config):
    import torch

    return torch.optim.AdamW(
        [p for p in student.model.parameters() if p.requires_grad], lr=config.lr, betas=config.betas,
        eps=config.eps, weight_decay=config.weight_decay, amsgrad=False, maximize=False,
        foreach=False, capturable=False, differentiable=False, fused=False,
    )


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


def restore_training(checkpoint, base, config, signature):
    """Restore a trusted local pilot checkpoint at an optimizer-step boundary."""
    import numpy as np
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
    optimizer = adamw(student, config)
    optimizer.load_state_dict(state["optimizer"])
    rng = state["rng"]
    device = next(student.model.parameters()).device
    if (device.type == "cuda") != (rng["cuda"] is not None):
        raise ValueError("Resume requires the same CPU/CUDA device type")
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"], device)
    return student, optimizer, position


def _checkpoint(path, student, optimizer, progress, signature, device):
    import torch

    target = path / f"step-{progress['step']:04d}"
    if target.exists():
        return target
    with TemporaryDirectory(dir=path) as tmp:
        staged = Path(tmp) / "checkpoint"
        staged.mkdir()
        save_adapter(student, staged / "adapter")
        torch.save({"format": 1, "signature": signature, "progress": progress,
                    "optimizer": optimizer.state_dict(), "rng": _rng_state(device)}, staged / "training.pt")
        staged.rename(target)
    return target


def train(student, optimizer, tokenizer, rows, config, output, *, signature, stop_requested=lambda: False,
          progress=None):
    """Train in order without recreating the model or optimizer. Checkpoint completed steps only."""
    import torch

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    set_mode(student, training=True)
    model = student.model
    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen = [(name, p, p._version) for name, p in model.named_parameters() if not p.requires_grad]
    if not trainable or not diagnostics(student)["frozen_parameters_valid"]:
        raise PilotDataError("The student does not have the expected trainable adapter parameters")
    optimizer_ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if sorted(optimizer_ids) != sorted(id(p) for p in trainable):
        raise PilotDataError("Optimizer parameters do not match the current trainable set")
    device = trainable[0].device
    sync = lambda: torch.cuda.synchronize(device) if device.type == "cuda" else None
    memory = lambda: ((torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))
                      if device.type == "cuda" else (0, 0))
    budget = config.micro_batch_size * config.accumulation
    if len(rows) < config.steps * budget:
        raise PilotDataError("There are fewer prepared questions than the training budget requires")
    totals = {"step": 0, "data_position": 0, "train_seconds": 0.0, "sequence_tokens": 0,
              "supervised_tokens": 0, "padding_tokens": 0, "peak_allocated": 0, "peak_reserved": 0,
              "updated_steps": 0} if progress is None else dict(progress)
    start = totals["step"]
    checkpoint = None
    if device.type == "cuda":
        sync()
        torch.cuda.reset_peak_memory_stats(device)
    with (output / "steps.jsonl").open("a", encoding="utf-8") as log:
        log_event(log, {"event": "start", "from_step": start, "planned_steps": config.steps})
        for step in range(start + 1, config.steps + 1):
            if stop_requested():
                break
            selected = rows[totals["data_position"]:totals["data_position"] + budget]
            batches = [pad_batch(tokenizer, [f for _, f in selected[i:i + config.micro_batch_size]])
                       for i in range(0, budget, config.micro_batch_size)]
            counts = [token_counts(batch) for batch in batches]
            weights = [c["supervised_tokens"] for c in counts]
            total_weight = sum(weights)
            sync()
            tick = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for batch, count in zip(batches, weights, strict=True):
                inputs = {name: torch.tensor(data, dtype=torch.long, device=device) for name, data in batch.items()}
                loss = model(**inputs).loss * (count / total_weight)
                if not torch.isfinite(loss).item():
                    log_event(log, {"event": "nonfinite_loss", "step": step, "question_ids": [r[0] for r in selected]})
                    raise PilotStepError(f"Non-finite loss at step {step}")
                loss.backward()
                losses.append(loss.detach())
            if any(p.grad is None for p in trainable):
                raise PilotDataError(f"Missing gradient on a trainable parameter at step {step}")
            grads = [p.grad.detach().float().norm() for p in trainable]
            norm = torch.stack(grads).norm().item()
            if not math.isfinite(norm):
                log_event(log, {"event": "nonfinite_gradient", "step": step, "gradient_finite": False,
                                "question_ids": [r[0] for r in selected]})
                raise PilotStepError(f"Non-finite gradient at step {step}")
            if any(p.requires_grad or p.grad is not None or p._version != version for _, p, version in frozen):
                raise PilotDataError(f"Frozen base changed or received gradients at step {step}")
            before = [p.detach().clone() for p in trainable]
            optimizer.step()
            with torch.no_grad():
                changed = torch.stack([(p != original).any() for p, original in zip(trainable, before)]).any().item()
                finite = torch.stack([torch.isfinite(p).all() for p in trainable]).all().item()
            if any(p._version != version for _, p, version in frozen):
                raise PilotDataError(f"Optimizer changed a frozen parameter at step {step}")
            if not finite:
                log_event(log, {"event": "nonfinite_update", "step": step, "gradient_finite": True,
                                "question_ids": [r[0] for r in selected]})
                raise PilotStepError(f"Non-finite adapter update at step {step}")
            del before
            sync()
            elapsed = time.perf_counter() - tick
            step_counts = {k: sum(c[k] for c in counts) for k in ("sequence_tokens", "supervised_tokens", "padding_tokens")}
            allocated, reserved = memory()
            totals.update(step=step, data_position=totals["data_position"] + budget,
                          train_seconds=totals["train_seconds"] + elapsed,
                          updated_steps=totals["updated_steps"] + int(changed),
                          peak_allocated=max(totals["peak_allocated"], allocated),
                          peak_reserved=max(totals["peak_reserved"], reserved))
            for key, value in step_counts.items():
                totals[key] += value
            log_event(log, {"event": "step", "step": step, "question_ids": [r[0] for r in selected],
                            "loss": torch.stack(losses).sum().item(), "gradient_norm": norm,
                            "gradient_finite": True, "adapter_updated": changed, "base_frozen": True,
                            "seconds": elapsed, **step_counts, "tokens_per_second": step_counts["sequence_tokens"] / elapsed,
                            "peak_allocated": allocated, "peak_reserved": reserved})
            if step in config.checkpoints or step == config.steps or stop_requested():
                checkpoint = _checkpoint(output, student, optimizer, totals, signature, device)
        if totals["step"] and checkpoint is None:
            checkpoint = _checkpoint(output, student, optimizer, totals, signature, device)
        if totals["step"] and checkpoint.name != f"step-{totals['step']:04d}":
            checkpoint = _checkpoint(output, student, optimizer, totals, signature, device)
    totals["status"] = "completed" if totals["step"] == config.steps else "partial"
    totals["checkpoint"] = checkpoint.name if checkpoint else None
    totals["tokens_per_second"] = totals["sequence_tokens"] / totals["train_seconds"] if totals["train_seconds"] else None
    write_json(output / "training_summary.json", totals)
    return totals
