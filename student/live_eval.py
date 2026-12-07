"""Evaluate a live Student without changing its training state."""

import json
import time

from student.checkpoint_eval import (
    SEED, evaluate_state, frozen_json, generate_batch, output_lock, package_versions, read_progress,
)
from student.evaluate import GENERATION, generation_config
from student.model import set_mode
from student.train import _restore_rng, _rng_state, write_json


def positive_batch_size(value):
    size = int(value)
    if size < 1:
        raise ValueError("Batch size must be positive")
    return size


def transformers_batch(student, tokenizer, config, block, *, seed):
    # The checkpoint evaluator derives its seed from the first index plus SEED.
    # Offset the indices here to keep the frozen B1/B2 implementation intact.
    offset = seed - SEED
    seeded = [(index + offset, row) for index, row in block]
    for record in generate_batch(student.model, tokenizer, config, seeded):
        index = record.pop("dev_index") - offset
        first = record.pop("batch_start_index") - offset
        yield {**record, "evaluation_index": index, "batch_start_index": first}


def evaluate_live(student, tokenizer, indexed_rows, output, *, seed, batch_size, split,
                  identity, runtime, generate=transformers_batch, backend="transformers",
                  stop_requested=lambda: False):
    import torch

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be a positive integer")
    if not indexed_rows:
        raise ValueError("Select at least one evaluation question")
    if type(seed) is not int or not 0 <= seed < 2**63 - max(index for index, _ in indexed_rows):
        raise ValueError("Use a nonnegative integer seed in the supported range")
    output = output.resolve()
    model = student.model
    device = next(model.parameters()).device
    was_training = model.training
    rng = _rng_state(device)
    # The existing Transformers generator calls torch.manual_seed, which also
    # seeds other visible CUDA devices. Restore their streams as well.
    other_devices = [i for i in range(torch.cuda.device_count()) if i != device.index]
    with output_lock(output), torch.random.fork_rng(devices=other_devices):
        if not (output / "plan.json").exists() and any(
                (output / name).exists() for name in ("answers.jsonl", "generation.json", "evaluation.json")):
            raise ValueError("Existing evaluation artifacts have no matching plan")
        try:
            set_mode(student, training=False)
            config = generation_config(model, tokenizer)
            frozen_json(output / "plan.json", {
                "split": split, "state": identity, "rows": [[index, row] for index, row in indexed_rows],
                "backend": backend, "batch_size": batch_size, "seed": seed,
                "seed_policy": "seed plus the first split index in a Transformers batch"
                               if backend == "transformers" else "backend-defined",
                "prompt": "B", "enable_thinking": False, "generation": GENERATION,
                "runtime": runtime, "versions": package_versions(), "base_dtype": student.base.dtype,
                "adapter_dtype": student.lora.adapter_dtype if student.lora else None,
            })
            frozen_json(output / "generation.json", config.to_dict())
            summary = output / "evaluation.json"
            if summary.is_file():
                completed = json.loads(summary.read_text(encoding="utf-8"))
                if completed["status"] == "completed":
                    if len(read_progress(output / "answers.jsonl", indexed_rows, batch_size)) != len(indexed_rows):
                        raise ValueError("Completed evaluation has missing answers")
                    return completed
            try:
                return evaluate_state(output, indexed_rows, batch_size,
                                      lambda block: generate(student, tokenizer, config, block, seed=seed),
                                      stop_requested)
            except torch.cuda.OutOfMemoryError as error:
                committed = read_progress(output / "answers.jsonl", indexed_rows, batch_size)
                write_json(output / f"failure-{time.time_ns()}.json", {
                    "status": "oom", "completed": len(committed), "planned": len(indexed_rows),
                    "batch_size": batch_size, "message": str(error),
                })
                raise
        finally:
            set_mode(student, training=was_training)
            _restore_rng(rng, device)
