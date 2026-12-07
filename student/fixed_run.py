"""Train one formal fixed strategy, with the Controller's question schedule and no online evaluation."""

import argparse
import json
from pathlib import Path

from controller_student import FORMATS, load_examples, read_jsonl, round_question_ids
from student.checkpoint_eval import ROOT, Stop, frozen_json, output_lock, sha256
from student.controller_backend import StudentBackend, local_base
from student.data import load_samples
from student.model import LoRAConfig
from student.rounds import Budget, CheckpointPolicy, TrainingState


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def formal_config(path):
    config = read(path)
    contract = read(ROOT / "student/formal-training.json")
    expected = read(ROOT / contract["student_config"])
    if {k: v for k, v in config.items() if k not in ("model_dir", "dtype")} != {
            k: v for k, v in expected.items() if k not in ("model_dir", "dtype")}:
        raise ValueError("Only model_dir and dtype can differ from the formal Student configuration")
    if config["dtype"] not in ("float16", "bfloat16") or config["round_budget"] != {
            "questions": contract["questions_per_round"]}:
        raise ValueError("Expected supported precision and matching CLI and round question budgets")
    return config, contract


def round_plan(rows, subjects, contract):
    result = []
    for turn in range(contract["rounds"]):
        subject = subjects[turn % len(subjects)]
        ids = round_question_ids(rows, subject, turn // len(subjects), contract["questions_per_round"],
                                 contract["controller_seed"])
        if len(ids) != contract["questions_per_round"]:
            raise ValueError(f"Insufficient train_ready questions in {subject}")
        result.append({"round": turn, "subject": subject, "question_ids": ids})
    return result


def next_round(state, planned, per_round):
    if state is None:
        return 0
    latest = int(state.round.id)
    done = state.round.stop_reason is not None
    if not 0 <= latest < planned or state.finished != (done and latest == planned - 1):
        raise ValueError("Checkpoint does not belong to the formal round schedule")
    used = state.round.progress.questions
    expected = latest * per_round + used
    if used > per_round or (done and used != per_round) or expected != state.progress.questions:
        raise ValueError("Checkpoint question counts differ from the formal round schedule")
    return latest + int(done)


def run(config_path, strategy, output, rounds, n, stop_at, *, plan_only=False):
    config, contract = formal_config(config_path)
    if (rounds, n) != (contract["rounds"], contract["questions_per_round"]):
        raise ValueError("The formal launcher requires --rounds 180 --n 25")
    # Only the subject labels match the Controller's schedule. Training IDs come from train_ready.
    subjects = sorted({row["subject"] for row in read_jsonl("splits/reward.jsonl")})
    ready = {row["id"]: row for row in read_jsonl("splits/train_ready.jsonl")}
    eligible = load_examples()[strategy]
    if ready.keys() != eligible.keys() or any(ready[qid]["subject"] != row["subject"] for qid, row in eligible.items()):
        raise ValueError("Formal fixed strategies require the Controller's complete train_ready question pool")
    rows = round_plan(ready, subjects, contract)
    load_samples(strategy, question_ids=list(dict.fromkeys(qid for row in rows for qid in row["question_ids"])))
    manifest = {"config": config, "strategy": strategy, "contract": contract, "round_plan": rows,
                "source_sha256": {name: sha256(ROOT / name) for name in (
                    "splits/train_ready.jsonl", "splits/reward.jsonl", f"teacher_outputs/{strategy}.jsonl",
                    "student/templates/qwen3_training.jinja", "controller_student.py", "student/fixed_run.py")}}
    if plan_only:
        print(json.dumps(manifest, indent=2))
        return 0
    output = output.resolve()
    training = output / "training"
    with output_lock(output):
        plan_file = output / "fixed-plan.json"
        if training.exists() and not plan_file.is_file():
            raise ValueError("Existing training history has no fixed-strategy plan")
        frozen_json(plan_file, manifest)
        model_dir = (config_path.parent / config["model_dir"]).resolve()
        base, runtime = local_base(model_dir, config["dtype"], config["device"])
        checkpoint = max((path.parent for path in training.glob("step-*/checkpoint.json")), default=None)
        if checkpoint is None:
            backend = StudentBackend.start(base, LoRAConfig(**config["lora"]), training, runtime,
                                           seed=config["seed"], optimizer_options=config["optimizer"])
            if (training / "rounds.json").is_file():
                saved = read(training / "rounds.json")
                backend.state = TrainingState(saved["run_id"], saved["identity"], Budget(**saved["total_budget"]))
        else:
            backend = StudentBackend.restore(checkpoint, base, training, runtime)
        stop = Stop(stop_at)
        for row in rows[next_round(backend.state, rounds, n):]:
            if stop():
                return 2
            turn = row["round"]
            result = backend.train(
                str(turn), [(qid, strategy) for qid in row["question_ids"]],
                budget=Budget(**config["round_budget"]), total_budget=Budget(**config.get("total_budget", {})),
                checkpoints=CheckpointPolicy(steps=tuple(config["checkpoint_steps"])),
                micro_batch_size=config["micro_batch_size"], accumulation=config["accumulation"],
                add_instruction=config["training_prompt"] == "B", max_length=config["max_length"],
                stop_requested=stop, final_round=turn == rounds - 1,
            )
            print(json.dumps({"round": turn, "subject": row["subject"], **result.metrics}), flush=True)
            if result.metrics["status"] != "completed":
                return 2
            next_round(result.state, rounds, n)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-config", type=Path, default=ROOT / "student/controller-final.json")
    parser.add_argument("--strategy", choices=FORMATS, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int, default=180)
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--stop-at", type=float, default=float("inf"))
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if not args.plan_only and args.output is None:
        parser.error("--output is required for training")
    return run(args.student_config, args.strategy, args.output, args.rounds, args.n, args.stop_at,
               plan_only=args.plan_only)


if __name__ == "__main__":
    raise SystemExit(main())
