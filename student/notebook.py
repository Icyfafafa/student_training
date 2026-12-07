"""Train successive CUDA rounds or evaluate a standalone adapter in a notebook."""

import argparse
import json
from pathlib import Path

from student.checkpoint_eval import ROOT, WEIGHTS_HASH, evaluation_rows, run, sha256
from student.data import load_samples
from student.encode import MODEL, REVISION, load_tokenizer
from student.live_eval import positive_batch_size
from student.model import BaseModelConfig, LoRAConfig, create_student
from student.rounds import prepare_round, restore_round, train_round
from student.train import _update_checkpoint, create_optimizer, seed_run


def train(args):
    if args.questions < 1 or args.offset < 0:
        raise ValueError("Use a positive question count and a nonnegative offset")
    fresh_options = (args.lr, args.seed, args.gradient_clip_norm, args.scheduler_step_size, args.scheduler_gamma)
    if args.resume is not None and any(value is not None for value in fresh_options):
        raise ValueError("Resume inherits the seed and optimizer, clipping and scheduler settings")
    if args.scheduler_gamma is not None and args.scheduler_step_size is None:
        raise ValueError("--scheduler-gamma requires --scheduler-step-size")
    if sha256(args.model_dir / "model.safetensors") != WEIGHTS_HASH:
        raise ValueError("Base weights do not match the pinned model")
    base = BaseModelConfig(local_dir=args.model_dir, dtype=args.dtype, device=args.device, local_files_only=True)
    tokenizer = load_tokenizer(args.model_dir, local_files_only=True)
    ids = [row["id"] for row in load_samples(args.strategy)[args.offset:args.offset + args.questions]]
    if len(ids) != args.questions:
        raise ValueError("The requested range extends beyond train_ready")
    samples = prepare_round(tokenizer, args.strategy, ids)
    if args.resume is None:
        seed = 42 if args.seed is None else args.seed
        seed_run(seed)
        student = create_student(base, LoRAConfig(), seed=seed)
        optimizer = create_optimizer(
            student, lr=2e-4 if args.lr is None else args.lr, gradient_clip_norm=args.gradient_clip_norm,
            scheduler_step_size=args.scheduler_step_size,
            scheduler_gamma=0.1 if args.scheduler_gamma is None else args.scheduler_gamma,
        )
        state = None
    else:
        student, optimizer, state = restore_round(args.resume, base)
    before = _update_checkpoint(optimizer).get("updates")
    result = train_round(
        student, optimizer, tokenizer, samples, args.output, round_id=args.round_id, state=state,
        micro_batch_size=args.micro_batch_size, accumulation=args.accumulation, final_round=args.final_round,
    )
    after = _update_checkpoint(optimizer).get("updates")
    print(json.dumps({**result.metrics, "dtype": args.dtype, "updates_before": before, "updates_after": after},
                     indent=2, allow_nan=False))


def portable_adapter_identity(path):
    metadata = json.loads((path / "student_adapter.json").read_text(encoding="utf-8"))
    if (metadata.get("model_dtype") not in ("float16", "bfloat16")
            or metadata.get("adapter_dtypes") != ["torch.float32"]
            or (metadata.get("base_model_id"), metadata.get("revision"), metadata.get("format_version"))
            != (MODEL, REVISION, 1)):
        raise ValueError("Expected FP32 LoRA weights for the pinned notebook or pilot model")
    return {name: sha256(path / name) for name in
            ("student_adapter.json", "adapter_config.json", "adapter_model.safetensors")}


def evaluate_adapter(args):
    path = args.adapter_dir
    identity = portable_adapter_identity(path)
    rows = evaluation_rows(ROOT / "splits/dev.jsonl", args.benchmark)
    # The unchanged evaluator validates base weights and PEFT identity when it loads this state.
    return run(args, rows, {"adapter": path}, {"adapter": identity})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    evaluation = commands.add_parser("evaluate-adapter")
    for command in (training, evaluation):
        command.add_argument("--model-dir", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
        command.add_argument("--device", default="cuda:0")
    training.add_argument("--strategy", choices=("mathOnly", "principle", "mistake", "human"), default="principle")
    training.add_argument("--round-id", required=True)
    training.add_argument("--questions", type=int, required=True)
    training.add_argument("--offset", type=int, default=0)
    training.add_argument("--micro-batch-size", type=int, default=1)
    training.add_argument("--accumulation", type=int, default=1)
    training.add_argument("--seed", type=int)
    training.add_argument("--lr", type=float)
    training.add_argument("--gradient-clip-norm", type=float)
    training.add_argument("--scheduler-step-size", type=int)
    training.add_argument("--scheduler-gamma", type=float)
    training.add_argument("--resume", type=Path)
    training.add_argument("--final-round", action="store_true")
    evaluation.add_argument("--adapter-dir", type=Path, required=True)
    evaluation.add_argument("--batch-size", type=positive_batch_size, default=1)
    evaluation.add_argument("--benchmark", action="store_true")
    evaluation.add_argument("--stop-at", type=float, default=float("inf"), help="Save deadline, Unix seconds")
    args = parser.parse_args()
    if args.command == "train":
        return train(args)
    return evaluate_adapter(args)


if __name__ == "__main__":
    raise SystemExit(main())
