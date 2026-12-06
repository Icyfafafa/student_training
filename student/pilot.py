"""Run sequential, independently initialized student experiments on one GPU."""

import argparse
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

from student.data import load_samples
from student.encode import MODEL, REVISION, encode_samples, load_tokenizer
from student.evaluate import evaluate, prepare_dev
from student.model import BaseModelConfig, LoRAConfig, create_student, diagnostics, load_adapter, load_base_model
from student.train import PilotStepError, TrainConfig, adamw, fingerprint, restore_training, seed_run, train, write_json

ROOT = Path(__file__).resolve().parents[1]
QV = ("q_proj", "v_proj")
QKVO = ("q_proj", "k_proj", "v_proj", "o_proj")
STRATEGIES = ("mathOnly", "principle", "mistake")
MIB = 1024 ** 2


@dataclass(frozen=True)
class Run:
    strategy: str = "principle"
    stage: int = 0
    steps: int = 100
    rank: int = 4
    alpha: int = 8
    targets: tuple[str, ...] = QV
    lr: float = 2e-4
    instruction: bool = False


RUNS = {
    "smoke": Run(steps=10),
    **{f"stress-{strategy}": Run(strategy, steps=1) for strategy in STRATEGIES},
    **{f"E{i:02}": Run(strategy, stage=1) for i, strategy in enumerate(STRATEGIES, 1)},
    "E04": Run(stage=2, rank=2, alpha=4),
    "E05": Run(stage=2, rank=2, alpha=4, targets=QKVO),
    "E06": Run(stage=2, rank=8, alpha=16),
    "E07": Run(stage=2, rank=2, alpha=4, targets=QKVO + ("gate_proj", "up_proj", "down_proj")),
    "E08": Run(stage=3, lr=1e-4),
    "E09": Run(stage=3, lr=5e-4),
    "E10": Run(stage=3, instruction=True),
}


class Stop:
    def __init__(self, until):
        self.until = until
        self.requested = False
        for sig in (signal.SIGTERM, getattr(signal, "SIGUSR1", signal.SIGINT)):
            signal.signal(sig, self.request)

    def request(self, *_):
        self.requested = True

    def __call__(self):
        return self.requested or time.time() >= self.until


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_ordered_samples(strategy, question_ids):
    samples = load_samples(strategy, question_ids=question_ids)
    if [row["id"] for row in samples] != question_ids:
        raise ValueError(f"{strategy}: load_samples returned different question IDs or order from the pilot plan")
    return samples


def prepare(args):
    tokenizer = load_tokenizer(args.model_dir, local_files_only=True)
    common, longest = None, {}
    for strategy in STRATEGIES:
        rows = load_samples(strategy)
        ids = [row["id"] for row in rows]
        if common is None:
            common = ids
        if ids != common or len(ids) < 100:
            raise ValueError("Expected at least 100 training questions with identical IDs and order for all strategies")
        maximum = 0
        for start in range(0, len(rows), 32):
            block = rows[start:start + 32]
            features = encode_samples(tokenizer, block, max_length=args.max_length)
            for row, feature in zip(block, features, strict=True):
                length = len(feature["input_ids"])
                if length > maximum:
                    longest[strategy] = {"id": row["id"], "tokens": length}
                    maximum = length
    ids = random.Random(args.seed).sample(sorted(common), 100)
    for strategy in STRATEGIES:
        selected = load_ordered_samples(strategy, ids)
        if strategy == "principle":
            ids = [row["id"] for row in selected]
            encode_samples(tokenizer, selected, add_instruction=True, max_length=args.max_length)
    dev, reason = prepare_dev(args.dev_file or ROOT / "splits/dev.jsonl", ROOT / "splits", args.seed)
    write_json(args.output / "plan.json", {"question_ids": ids, "longest": longest,
                                          "dev": dev, "evaluation_skip_reason": reason})


def software(torch):
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True, check=False)
    return {"python": sys.version, "packages": {p: version(p) for p in
            ("torch", "transformers", "peft", "accelerate", "tokenizers", "huggingface-hub", "jinja2")},
            "cuda": torch.version.cuda, "driver": sorted(set(driver.stdout.split())),
            "gpu": gpu.name, "capability": [gpu.major, gpu.minor], "gpu_bytes": gpu.total_memory,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def adapter_values(student):
    return {name: parameter.detach().cpu().clone() for name, parameter in student.model.named_parameters()
            if parameter.requires_grad}


def evaluate_checkpoint(args, base, tokenizer, dev, directory, stop, checkpoint=None):
    if not dev or stop() or os.environ.get("PILOT_SKIP_EVAL") == "1":
        return {"status": "skipped", "reason": "Development baseline unavailable or save window reached"}
    target = directory / f"eval-{time.time_ns()}"
    target.mkdir()
    started = time.monotonic()
    try:
        seed_run(args.seed)
        student = load_adapter(checkpoint, base=base) if checkpoint else load_base_model(base)
        return {**evaluate(student, tokenizer, dev, target, seed=args.seed, stop_requested=stop),
                "directory": target.name}
    except Exception as exc:
        traceback.print_exc()
        return {"status": "failed", "reason": str(exc), "directory": target.name,
                "wall_seconds": time.monotonic() - started}


def latest_checkpoint(directory):
    paths = sorted(p for p in directory.glob("step-*") if p.is_dir() and (p / "training.pt").is_file())
    return paths[-1] if paths else None


def recover_progress(directory, status):
    """Report durable progress separately from training completion."""
    checkpoint = latest_checkpoint(directory)
    if checkpoint:
        status["checkpoint"] = checkpoint.name
        status["saved_step"] = int(checkpoint.name.removeprefix("step-"))
    path = directory / "training_summary.json"
    if path.is_file() and "training" not in status:
        status["training"] = read_json(path)
    return status


def training_worker(args, name, directory, stop):
    import torch

    torch.cuda.set_device(args.device)
    base = BaseModelConfig(local_dir=args.model_dir, device=args.device, dtype=args.dtype, local_files_only=True)
    plan = read_json(args.output / "plan.json")
    tokenizer = load_tokenizer(args.model_dir, local_files_only=True)
    if name == "base-eval":
        result = evaluate_checkpoint(args, base, tokenizer, plan["dev"], directory, stop)
        return {"status": result["status"], "evaluation": result}
    run = RUNS[name]
    ids = ([plan["longest"][run.strategy]["id"]] if name.startswith("stress-")
           else plan["question_ids"][:run.steps])
    samples = load_ordered_samples(run.strategy, ids)
    ids = [row["id"] for row in samples]
    encoded = encode_samples(tokenizer, samples, add_instruction=run.instruction, max_length=args.max_length)
    rows = list(zip(ids, encoded, strict=True))
    lora = LoRAConfig(rank=run.rank, alpha=run.alpha, target_modules=run.targets)
    config = TrainConfig(steps=run.steps, lr=run.lr)
    identity = {"model": MODEL, "revision": REVISION, "dtype": args.dtype, "lora": asdict(lora),
                "run": asdict(run), "seed": args.seed, "max_length": args.max_length}
    signature = fingerprint(rows, config, identity)
    checkpoint = latest_checkpoint(directory)
    seed_run(args.seed)
    if checkpoint:
        student, optimizer, progress = restore_training(checkpoint, base, config, signature)
    else:
        student = create_student(base, lora, seed=args.seed)
        optimizer, progress = adamw(student, config), None
    info = diagnostics(student)
    if info["model_dtypes"] != [str(getattr(torch, args.dtype))] or info["adapter_dtypes"] != ["torch.float32"]:
        raise RuntimeError("Unexpected model or adapter dtype")
    if name == "smoke" and info["trainable_parameters"] != 573_440:
        raise RuntimeError("Unexpected trainable count for default Q/V adapter")
    recorded_optimizer = {key: value for key, value in optimizer.defaults.items() if key != "params"}
    source = ROOT / "student/templates/qwen3_training.jinja"
    write_json(directory / "config.json", {**identity, "base": {**asdict(base), "local_dir": str(args.model_dir)},
               "question_ids": ids, "train_config": asdict(config), "optimizer": {"name": "AdamW", **recorded_optimizer},
               "scheduler": None, "warmup_steps": 0, "gradient_clipping": None, "quantization": None,
               "split": "train_ready", "thinking": False, "tokenizer_repository": MODEL, "tokenizer_revision": REVISION,
               "template": str(source.relative_to(ROOT)), "template_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "software": software(torch), "student": info, "data_signature": signature})
    training = train(student, optimizer, tokenizer, rows, config, directory, signature=signature,
                     stop_requested=stop, progress=progress)
    if training["status"] != "completed":
        return {"status": "partial", "training": training}
    checkpoint = directory / training["checkpoint"]
    if name == "smoke":
        expected = adapter_values(student)
    del student, optimizer
    torch.cuda.empty_cache()
    if run.stage == 0 and training["updated_steps"] != run.steps:
        raise PilotStepError("Every feasibility step must change the intended adapter")
    if name == "smoke" and not stop():
        restored, _, progress = restore_training(checkpoint, base, config, signature)
        actual = adapter_values(restored)
        if expected.keys() != actual.keys() or progress["step"] != run.steps:
            raise PilotStepError("Smoke checkpoint has incorrect parameter names or step")
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    elif name == "smoke":
        return {"status": "partial", "reason": "Save window reached before smoke checkpoint verification",
                "training": training}
    record = {"status": "completed", "training": training}
    if run.stage:
        write_json(directory / "status.json", {**record, "evaluation": {"status": "pending"}})
        record["evaluation"] = evaluate_checkpoint(args, base, tokenizer, plan["dev"], directory, stop,
                                                   checkpoint / "adapter")
    return record


def run_worker(args):
    import torch

    directory = args.output / args.worker
    stop = Stop(args.deadline - args.reserve)
    start = time.monotonic()
    try:
        if args.worker == "prepare":
            prepare(args)
            status = {"status": "completed"}
        else:
            status = training_worker(args, args.worker, directory, stop)
    except Exception as exc:
        traceback.print_exc()
        status = {"status": "failed", "reason": str(exc),
                  "isolated_failure": isinstance(exc, (PilotStepError, torch.cuda.OutOfMemoryError))}
        recover_progress(directory, status)
    write_json(directory / "status.json", {**status, "wall_seconds": time.monotonic() - start})
    return int(status["status"] == "failed")


def launch(args, name, stop, *, allow_eval):
    directory = args.output / name
    directory.mkdir(exist_ok=True)
    status_path = directory / "status.json"
    if status_path.exists() and read_json(status_path)["status"] == "completed":
        return read_json(status_path)
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
               PILOT_SKIP_EVAL="0" if allow_eval else "1")
    if name == "integration":
        cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests",
               "-p", "test_model.py", "-k", "test_real_qwen_default_adapter", "-v"]
        env.update(STUDENT_GPU_TEST="1", STUDENT_MODEL_DIR=str(args.model_dir),
                   STUDENT_GPU_DEVICE=args.device, STUDENT_MODEL_DTYPE=args.dtype, TMPDIR=str(args.model_dir.parent))
    else:
        cmd = [sys.executable, "-B", "-m", "student.pilot", *sys.argv[1:], "--worker", name]
    logfile = directory / f"process-{time.time_ns()}.log"
    start = time.monotonic()
    started_ns = time.time_ns()
    with logfile.open("wb") as log:
        process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        notified = False
        while process.poll() is None:
            if stop() and not notified:
                process.terminate()
                notified = True
            if time.time() >= args.deadline - 5:
                process.kill()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
    if name != "integration" and status_path.exists() and status_path.stat().st_mtime_ns >= started_ns:
        status = read_json(status_path)
    else:
        passed = False
        if name == "integration":
            line = logfile.read_text(encoding="utf-8", errors="replace")
            passed = process.returncode == 0 and "Ran 1 test" in line and "OK" in line.splitlines()
        status = recover_progress(directory, {
            "status": "completed" if passed else "partial" if notified else "failed",
            "reason": None if passed else f"Worker returned {process.returncode}; see {logfile.name}"})
    status.update(process_log=logfile.name, wall_seconds=time.monotonic() - start)
    if status.get("evaluation", {}).get("status") == "pending":
        status["evaluation"] = {"status": "partial", "reason": "Evaluation process ended after checkpointing"}
    write_json(status_path, status)
    print(f"{name}: {status['status']}", flush=True)
    return status


def summarize(output, results):
    plan = output / "plan.json"
    reason = read_json(plan)["evaluation_skip_reason"] if plan.exists() else "Preparation did not finish"
    write_json(output / "summary.json", {"evaluation_skip_reason": reason, "runs": results})
    table = ["# Student pilot", "", reason or "Development evaluation uses a fixed set of 32 questions.", "",
             "Matched questions and steps can consume different token budgets. Pilot losses and small development sets do not establish strategy superiority.", "",
             "| Run | Status | Steps | Sequence tokens | Supervised tokens | Train s | Eval s | Dev correct | Peak allocated / reserved GiB |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, status in results.items():
        train_record = status.get("training", {})
        ev = status.get("evaluation", {})
        step = f"{train_record.get('step', status.get('saved_step', '—'))}/{RUNS[name].steps}" if name in RUNS else "—"
        accuracy = f"{ev['correct']}/{ev['planned']}" if ev.get("status") == "completed" else "—"
        peak = (f"{train_record['peak_allocated'] / 2**30:.2f} / {train_record['peak_reserved'] / 2**30:.2f}"
                if train_record else "—")
        table.append(f"| {name} | {status['status']} | {step} | {train_record.get('sequence_tokens', '—')} | "
                     f"{train_record.get('supervised_tokens', '—')} | {train_record.get('train_seconds', 0):.1f} | "
                     f"{ev.get('seconds', 0):.1f} | {accuracy} | {peak} |")
    table += ["", "See summary.json and each run directory for skip or failure reasons and raw measurements."]
    (output / "comparison.md").write_text("\n".join(table) + "\n", encoding="utf-8")


def estimate(name, results):
    reference = results.get("E02", {})
    smoke = results.get("smoke", {})
    setup = max(10, smoke.get("wall_seconds", 0) - smoke.get("training", {}).get("train_seconds", 0))
    if name == "base-eval":
        return max(600, setup * 2)
    if reference.get("status") == "completed":
        training = reference["training"]["train_seconds"]
    else:
        training = smoke.get("training", {}).get("train_seconds", 0) * 10
    ev = results.get("base-eval", {}).get("evaluation", {})
    return 1.25 * (setup + training + ev.get("seconds", 0))


def output_usage(output, slurm_log):
    """Count result and default Slurm log growth against the verified quota."""
    paths = [output, *output.rglob("*")]
    if slurm_log is not None and not slurm_log.is_relative_to(output):
        paths.append(slurm_log)
    total = 0
    for path in paths:
        try:
            stat = path.lstat()
        except FileNotFoundError:
            continue
        total += max(stat.st_size, getattr(stat, "st_blocks", 0) * 512)
    return total


def storage_needed(name, directory, model_dir, *, allow_eval):
    # Reserve space for suite summaries, per-run metadata and logs.
    needed = (12 + 16 * allow_eval) * MIB
    if name not in RUNS:
        return needed
    run = RUNS[name]
    model = read_json(model_dir / "config.json")
    hidden = model["hidden_size"]
    q = model["num_attention_heads"] * model["head_dim"]
    kv = model["num_key_value_heads"] * model["head_dim"]
    mlp = model["intermediate_size"]
    widths = {"q_proj": hidden + q, "k_proj": hidden + kv, "v_proj": hidden + kv,
              "o_proj": q + hidden, "gate_proj": hidden + mlp, "up_proj": hidden + mlp, "down_proj": mlp + hidden}
    parameters = run.rank * model["num_hidden_layers"] * sum(widths[target] for target in run.targets)
    last = latest_checkpoint(directory)
    saved = int(last.name.removeprefix("step-")) if last else 0
    checkpoints = set(TrainConfig().checkpoints) | {run.steps}
    remaining = sum(saved < step <= run.steps for step in checkpoints)
    # FP32 adapter plus two FP32 AdamW moments, serialization overhead and one interruption checkpoint.
    return needed + (remaining + 1) * (parameters * 12 + MIB)


def run_suite(args):
    stop = Stop(args.deadline - args.reserve)
    args.output.mkdir(parents=True, exist_ok=True)
    starting_usage = output_usage(args.output, args.slurm_log)
    suite = args.output / "suite.json"
    data_files = [ROOT / "splits" / f"{name}.jsonl" for name in ("train_ready", "train_pool", "reward", "test")]
    data_files.extend(ROOT / "teacher_outputs" / f"{name}.jsonl" for name in STRATEGIES)
    dev_file = args.dev_file or ROOT / "splits/dev.jsonl"
    if dev_file.is_file():
        data_files.append(dev_file)
    hashes = {}
    for path in data_files:
        with path.open("rb") as source:
            hashes[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = (
                hashlib.file_digest(source, "sha256").hexdigest()
            )
    config = {"model": MODEL, "revision": REVISION, "device": args.device, "dtype": args.dtype,
              "seed": args.seed, "max_length": args.max_length, "dev": str(args.dev_file),
              "data_sha256": hashes,
              "runs": json.loads(json.dumps({name: asdict(run) for name, run in RUNS.items()}))}
    if suite.exists():
        if not args.resume or read_json(suite) != config:
            raise ValueError("Use --resume with the original suite configuration and output directory")
    else:
        write_json(suite, config)
    results = {}
    blocked = None
    for name in ("integration", "prepare", *list(RUNS)[:4], "base-eval", *list(RUNS)[4:]):
        path = args.output / name / "status.json"
        previous = read_json(path) if path.is_file() else {}
        core = name in ("integration", "prepare") or (name in RUNS and RUNS[name].stage == 0)
        if previous.get("status") == "completed":
            status = previous
        elif blocked or stop():
            status = previous or {"status": "skipped", "reason": blocked or "Save window reached"}
        elif name == "base-eval" and not read_json(args.output / "plan.json")["dev"]:
            status = {"status": "skipped", "reason": read_json(args.output / "plan.json")["evaluation_skip_reason"]}
        elif not core and args.deadline - args.reserve - time.time() < estimate(name, results):
            status = previous or {"status": "skipped", "reason": "Insufficient measured time before save window"}
        else:
            allow_eval = name == "base-eval" or (name in RUNS and RUNS[name].stage > 0 and
                         results.get("base-eval", {}).get("evaluation", {}).get("status") == "completed")
            required = storage_needed(name, args.output / name, args.model_dir, allow_eval=allow_eval)
            filesystem_free = shutil.disk_usage(args.output).free
            available = filesystem_free
            if args.home_free_kib is not None:
                growth = max(0, output_usage(args.output, args.slurm_log) - starting_usage)
                available = min(filesystem_free, args.home_free_kib * 1024 - growth)
            if available < required:
                blocked = (f"Insufficient storage before {name}: {max(0, available) / MIB:.1f} MiB available, "
                           f"{required / MIB:.1f} MiB required")
                status = {**(previous or {"status": "skipped"}), "reason": blocked,
                          "available_bytes": max(0, available), "required_bytes": required}
                print(blocked, flush=True)
            else:
                status = launch(args, name, stop, allow_eval=allow_eval)
        if core and status["status"] != "completed":
            blocked = blocked or f"Required feasibility check {name} did not complete"
        if not core and name != "base-eval" and status["status"] == "failed" and not status.get("isolated_failure"):
            blocked = f"{name} failed with an unverified shared environment or data pipeline"
        results[name] = status
        summarize(args.output, results)
    return int(any(result["status"] == "failed" for result in results.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Complete pinned local snapshot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True, help="Hard deadline as Unix epoch seconds")
    parser.add_argument("--reserve", type=int, default=300, help="Seconds reserved for saving")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--dev-file", type=Path)
    parser.add_argument("--home-free-kib", type=int, help="Verified quota headroom at job start")
    parser.add_argument("--slurm-log", type=Path, help="Path to the batch log outside the results directory")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", choices=("prepare", "base-eval", *RUNS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.device.startswith("cuda:") or args.reserve <= 5 or args.max_length < 1:
        parser.error("Specify one CUDA device, reserve more than five seconds, and use a positive max length")
    if args.home_free_kib is not None and args.home_free_kib < 1:
        parser.error("--home-free-kib must be positive")
    args.output = args.output.resolve()
    args.model_dir = args.model_dir.resolve()
    if args.dev_file:
        args.dev_file = args.dev_file.resolve()
    if args.slurm_log:
        args.slurm_log = args.slurm_log.resolve()
    return run_worker(args) if args.worker else run_suite(args)


if __name__ == "__main__":
    sys.exit(main())
