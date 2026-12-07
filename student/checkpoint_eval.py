"""Evaluate an existing base and pilot adapters on the frozen development set."""

import argparse
import hashlib
import json
import os
import platform
import random
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from student.encode import MODEL, REVISION, encode_prompt, load_tokenizer
from student.evaluate import GENERATION, generation_config, read_dev
from student.model import BaseModelConfig, load_adapter, load_base_model
from student.train import write_json

ROOT = Path(__file__).resolve().parents[1]
DEV_HASH = "63195a6f34a167de32b0ae65a3613f76bc9999ba0299035fecb9992f17b4f6f6"
MATRIX = ("base", *(f"E{i:02}:100" for i in range(1, 11)), "E02:10", "E02:20", "E02:50")
SEED = 42
PACKAGES = (
    "torch", "transformers", "peft", "accelerate", "tokenizers", "safetensors", "jinja2",
    "math-verify", "antlr4-python3-runtime", "pyarrow",
)
BASE_FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer_config.json", "tokenizer.json")
WEIGHTS_HASH = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
SOURCES = ("student/checkpoint_eval.py", "student/evaluate.py", "student/model.py", "student/encode.py", "math_utils.py")


class Stop:
    def __init__(self, until):
        self.until = until
        self.requested = False
        for sig in {signal.SIGTERM, getattr(signal, "SIGUSR1", signal.SIGINT), signal.SIGINT}:
            signal.signal(sig, self.request)

    def request(self, *_):
        self.requested = True

    def __call__(self):
        return self.requested or time.time() >= self.until


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def state_paths(pilot_dir, selectors):
    states = {}
    for name in selectors:
        if name == "base":
            states["base"] = None
            continue
        match = re.fullmatch(r"(E0[1-9]|E10):(10|20|50|100)", name)
        if not match:
            raise ValueError(f"Invalid state {name!r}; use base or a selector such as E02:50")
        run, step = match.groups()
        checkpoint = f"step-{int(step):04}"
        states[f"{run}-{checkpoint}"] = pilot_dir / run / checkpoint / "adapter"
    return states


def adapter_identity(path):
    if path is None:
        return None
    meta = json.loads((path / "student_adapter.json").read_text(encoding="utf-8"))
    actual = (meta.get("base_model_id"), meta.get("revision"), meta.get("model_dtype"),
              meta.get("adapter_dtypes"), meta.get("format_version"))
    if actual != (MODEL, REVISION, "bfloat16", ["torch.float32"], 1):
        raise ValueError(f"Checkpoint does not match the pilot base and dtype: {path}")
    return {name: sha256(path / name) for name in (
        "student_adapter.json", "adapter_config.json", "adapter_model.safetensors")}


def evaluation_rows(dev_file, benchmark):
    if sha256(dev_file) != DEV_HASH:
        raise ValueError("Development file differs from the finalized 64-question splits/dev.jsonl")
    rows = read_dev(dev_file, ROOT / "splits")
    if len(rows) != 64:
        raise ValueError("Expected all 64 finalized development questions")
    indexed = list(enumerate(rows))
    if benchmark:
        return random.Random(SEED).sample(sorted(indexed, key=lambda item: item[1]["id"]), 8)
    return indexed


def left_pad(prompts, pad_id):
    width = max(len(prompt["input_ids"]) for prompt in prompts)
    inputs = {"input_ids": [], "attention_mask": []}
    for prompt in prompts:
        count = width - len(prompt["input_ids"])
        inputs["input_ids"].append([pad_id] * count + prompt["input_ids"])
        inputs["attention_mask"].append([0] * count + prompt["attention_mask"])
    return inputs


def completion(tokens, eos, limit):
    """Remove post-EOS batch padding and distinguish EOS from a length stop."""
    eos = {eos} if isinstance(eos, int) else set(eos)
    for i, token in enumerate(tokens[:limit]):
        if token in eos:
            return tokens[:i + 1], False
    if len(tokens) != limit:
        raise ValueError("Generation ended early without an EOS")
    return tokens, True


def frozen_json(path, record):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != record:
            raise ValueError(f"Existing evaluation configuration differs: {path}")
    else:
        write_json(path, record)


@contextmanager
def output_lock(directory):
    """Hold a process lock on this output directory, including across resumes."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock evaluation output {directory}: {exc}") from exc
        yield


def read_progress(path, indexed_rows, batch_size):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    expected = [row["id"] for _, row in indexed_rows]
    if ([record["id"] for record in records] != expected[:len(records)]
            or (len(records) != len(expected) and len(records) % batch_size)):
        raise ValueError(f"Invalid or incomplete saved batch in {path}")
    return records


def save_answers(path, records):
    """Commit a complete batch at once, so an interruption leaves a usable prefix."""
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "answers.jsonl"
        with staged.open("w", encoding="utf-8", newline="\n") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
        staged.replace(path)


def generate_batch(model, tokenizer, config, indexed_rows):
    import torch

    from math_utils import is_correct, last_boxed

    batch_start = time.perf_counter()
    device = next(model.parameters()).device
    prompts = [encode_prompt(tokenizer, row["question"], add_instruction=True) for _, row in indexed_rows]
    inputs = {key: torch.tensor(value, device=device) for key, value in left_pad(prompts, config.pad_token_id).items()}
    batch_seed = SEED + indexed_rows[0][0]
    torch.manual_seed(batch_seed)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs, generation_config=config)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    generated = outputs[:, inputs["input_ids"].shape[1]:]
    decode_steps = generated.shape[1]
    records = []
    for (index, row), prompt, tokens in zip(indexed_rows, prompts, generated.tolist(), strict=True):
        tokens, truncated = completion(tokens, config.eos_token_id, config.max_new_tokens)
        response = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        records.append({
            **row, "dev_index": index, "batch_start_index": indexed_rows[0][0], "seed": batch_seed,
            "response": response, "answer": last_boxed(response), "correct": is_correct(row["gold"], response),
            "generated_tokens": len(tokens), "generated_token_ids": tokens, "truncated": truncated,
            "generation_seconds": elapsed, "timing_scope": "batch" if len(indexed_rows) > 1 else "question",
            "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
            "prompt_tokens": len(prompt["input_ids"]), "decode_steps": decode_steps,
            "input_seconds": start - batch_start,
        })
    postprocess_seconds = time.perf_counter() - start - elapsed
    for record in records:
        record["postprocess_seconds"] = postprocess_seconds
        yield record


def evaluate_state(directory, indexed_rows, batch_size, generate, stop):
    answers = directory / "answers.jsonl"
    records = read_progress(answers, indexed_rows, batch_size)
    write_seconds = 0.0
    for start in range(len(records), len(indexed_rows), batch_size):
        if stop():
            break
        block = indexed_rows[start:start + batch_size]
        fresh = list(generate(block))
        if [row["id"] for row in fresh] != [row["id"] for _, row in block]:
            raise ValueError("Generation did not return the expected questions in order")
        records.extend(fresh)
        start_write = time.perf_counter()
        save_answers(answers, records)
        write_seconds += time.perf_counter() - start_write
        print(f"{directory.name}: {len(records)}/{len(indexed_rows)}", flush=True)

    result = summarize_answers(records, len(indexed_rows), batch_size)
    result["attempt_answer_write_seconds"] = write_seconds
    write_json(directory / "evaluation.json", result)
    return result


def summarize_answers(records, planned, batch_size):
    batches = records[::batch_size]
    seconds = sum(row["generation_seconds"] for row in batches)
    tokens = sum(row["generated_tokens"] for row in records)
    result = {"status": "completed" if len(records) == planned else "partial",
              "completed": len(records), "planned": planned, "correct": sum(r["correct"] for r in records),
              "truncated": sum(r["truncated"] for r in records), "generated_tokens": tokens,
              "generation_seconds": seconds, "tokens_per_second": tokens / seconds if seconds else None,
              "generation_questions_per_second": len(records) / seconds if seconds else None,
              "accuracy": sum(r["correct"] for r in records) / len(records) if records else None,
              "peak_allocated_bytes": max((r["peak_allocated_bytes"] for r in batches), default=0),
              "peak_reserved_bytes": max((r["peak_reserved_bytes"] for r in batches), default=0)}
    if records and all("decode_steps" in row for row in batches):
        slots = sum(row["decode_steps"] * min(batch_size, len(records) - i * batch_size)
                    for i, row in enumerate(batches))
        result.update(decode_slots=slots, decode_slots_per_second=slots / seconds if seconds else None,
                      input_seconds=sum(row["input_seconds"] for row in batches),
                      postprocess_seconds=sum(row["postprocess_seconds"] for row in batches),
                      max_generated_tokens=max(row["generated_tokens"] for row in records))
    return result


def package_versions():
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return packages


def check_grader():
    from math_utils import is_correct

    # Check the symbolic path as imports and exact string matches can succeed on a broken grader.
    gold = r"\frac{1}{2}"
    if not is_correct(gold, r"\boxed{\frac{2}{4}}") or is_correct(gold, r"\boxed{\frac{3}{4}}"):
        raise RuntimeError("Symbolic grading failed its preflight. Check Math-Verify and ANTLR; "
                           "on Windows, use a working Linux/WSL grader environment.")


def cuda_profile(device_name, dtype, *, smoke=False):
    import torch

    if not re.fullmatch(r"cuda:[0-9]+", device_name):
        raise ValueError("Select a single device as cuda:<visible index>")
    device = torch.device(device_name)
    if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {device} is unavailable")
    torch.cuda.set_device(device)
    gpu = torch.cuda.get_device_properties(device)
    native_bf16 = gpu.major >= 8 and torch.cuda.is_bf16_supported(including_emulation=False)
    if dtype == "bfloat16" and not native_bf16:
        raise ValueError(f"{gpu.name} has no native BF16 support. Select --dtype float16 explicitly.")
    if smoke:
        matrix = torch.ones((32, 32), dtype=getattr(torch, dtype), device=device)
        if (matrix @ matrix)[0, 0].item() != 32:
            raise RuntimeError(f"{device} failed the {dtype} CUDA smoke test")
        del matrix
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    )
    return device, {
        "device": gpu.name, "device_bytes": gpu.total_memory, "device_capability": [gpu.major, gpu.minor],
        "runtime": {
            "system": platform.system(), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "driver": sorted(set(driver.split())), "native_bf16": native_bf16,
            "matmul_precision": torch.get_float32_matmul_precision(),
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "grader_versions": {name: version(name) for name in ("sympy", "latex2sympy2-extended")},
            "sdpa": {name: getattr(torch.backends.cuda, f"{name}_sdp_enabled")()
                     for name in ("flash", "mem_efficient", "math", "cudnn")},
        },
    }


def evaluation_protocol(model_dir, rows, dtype, batch_size, benchmark):
    hashes = {name: sha256(model_dir / name) for name in BASE_FILES}
    if hashes["model.safetensors"] != WEIGHTS_HASH:
        raise ValueError(f"Base weights do not match {MODEL}@{REVISION}: {model_dir}")
    return {"model": MODEL, "revision": REVISION, "base_dtype": dtype, "adapter_dtype": "float32",
            "base_sha256": hashes, "dev_sha256": DEV_HASH,
            "generation": GENERATION, "prompt": "B", "enable_thinking": False,
            "seed": SEED, "batch_size": batch_size, "benchmark": benchmark,
            "seed_policy": "base seed plus first original dev row index in each batch",
            "question_ids": [row["id"] for _, row in rows], "engine": "transformers",
            "source_sha256": {name: sha256(ROOT / name) for name in SOURCES}}


def run(args, rows, states, identities, *, expected_protocol=None):
    started = time.perf_counter()
    check_grader()
    device, profile = cuda_profile(args.device, args.dtype)
    base = BaseModelConfig(local_dir=args.model_dir, device=str(device), dtype=args.dtype, local_files_only=True)
    protocol = evaluation_protocol(args.model_dir, rows, args.dtype, args.batch_size, args.benchmark)
    if expected_protocol is not None and protocol != expected_protocol:
        raise ValueError("Worker inputs do not match the allocation")
    plan = {**protocol, **profile, "python": sys.version.split()[0], "versions": package_versions()}
    with output_lock(args.output):
        return run_states(args, rows, states, identities, plan, base, device, started)


def run_states(args, rows, states, identities, plan, base, device, started):
    import torch

    frozen_json(args.output / "plan.json", plan)
    stop = Stop(args.stop_at)
    summaries = {path.parent.name: json.loads(path.read_text(encoding="utf-8"))
                 for path in sorted(args.output.glob("*/evaluation.json"))}
    attempts = {}
    tokenizer = None
    failed = False
    try:
        for name, adapter in states.items():
            if stop():
                break
            start = time.perf_counter()
            directory = args.output / name
            directory.mkdir(exist_ok=True)
            frozen_json(directory / "checkpoint.json", {"state": name, "adapter_sha256": identities[name]})
            existing = read_progress(directory / "answers.jsonl", rows, args.batch_size)
            attempt = attempts[name] = {"previously_completed": len(existing)}
            torch.cuda.reset_peak_memory_stats(device)
            student = None
            try:
                generate = None
                if len(existing) < len(rows):
                    if tokenizer is None:
                        tokenizer_start = time.perf_counter()
                        tokenizer = load_tokenizer(base.local_dir, local_files_only=True)
                        attempt["tokenizer_load_seconds"] = time.perf_counter() - tokenizer_start
                    load_start = time.perf_counter()
                    student = load_base_model(base) if adapter is None else load_adapter(adapter, base=base)
                    torch.cuda.synchronize(device)
                    attempt.update(model_load_seconds=time.perf_counter() - load_start,
                                   load_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                   load_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
                    config = generation_config(student.model, tokenizer)
                    if student.model.training or not config.use_cache:
                        raise ValueError("Expected eval mode and an enabled generation KV cache")
                    frozen_json(args.output / "generation.json", config.to_dict())

                    def generate(block):
                        return generate_batch(student.model, tokenizer, config, block)

                summaries[name] = evaluate_state(directory, rows, args.batch_size, generate, stop)
                attempt["status"] = summaries[name]["status"]
            except Exception as exc:
                failed = True
                attempt.update(status="oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "error",
                               error_type=type(exc).__name__, error=str(exc),
                               failure_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                               failure_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
                print(f"{name}: {attempt['status']}: {exc}", file=sys.stderr, flush=True)
                if not args.benchmark:
                    raise
            finally:
                del student
                torch.cuda.empty_cache()
                committed = read_progress(directory / "answers.jsonl", rows, args.batch_size)
                if attempt.get("status") in ("error", "oom"):
                    attempt["progress"] = summarize_answers(committed, len(rows), args.batch_size)
                attempt["wall_seconds"] = time.perf_counter() - start
                attempt["new_questions"] = len(committed) - len(existing)
                attempt["questions_per_second"] = attempt["new_questions"] / attempt["wall_seconds"]
            write_json(args.output / "summary.json", summaries)
    finally:
        wall = time.perf_counter() - started
        count = sum(attempt.get("new_questions", 0) for attempt in attempts.values())
        write_json(args.output / "attempt.json", {
            "batch_size": args.batch_size, "device": args.device, "wall_seconds": wall, "new_questions": count,
            "questions_per_second": count / wall, "states": attempts,
        })
    return int(failed or any(summaries.get(name, {}).get("status") != "completed" for name in states))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Pinned Qwen3-0.6B snapshot directory")
    parser.add_argument("--pilot-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dev-file", type=Path, default=ROOT / "splits/dev.jsonl")
    parser.add_argument("--states", nargs="+", default=MATRIX, metavar="STATE")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--probe", action="store_true", help="Report dependencies and smoke-test CUDA and the chosen dtype")
    parser.add_argument("--benchmark", action="store_true", help="Use eight fixed development questions")
    parser.add_argument("--check-only", action="store_true", help="Validate data and checkpoint files without CUDA")
    parser.add_argument("--stop-at", type=float, default=float("inf"), help="Stop starting batches at this Unix time")
    args = parser.parse_args()
    if args.probe:
        versions = package_versions()
        print(json.dumps({"python": sys.version.split()[0], "versions": versions}, indent=2), flush=True)
        if any(value is None for value in versions.values()):
            parser.exit(1, "Evaluation dependencies are missing from this interpreter\n")
        import accelerate  # noqa: F401
        import peft  # noqa: F401
        import transformers  # noqa: F401
        check_grader()
        device, profile = cuda_profile(args.device, args.dtype, smoke=True)
        import torch

        print(json.dumps({**profile, "visible_device": str(device), "dtype": args.dtype,
                          "free_bytes": torch.cuda.mem_get_info(device)[0]}, indent=2))
        return 0
    if args.pilot_dir is None:
        parser.error("--pilot-dir is required for checkpoint evaluation")
    if args.batch_size < 1 or (not args.check_only and (args.model_dir is None or args.output is None)):
        parser.error("Use a positive batch size and supply --model-dir and --output for generation")
    rows = evaluation_rows(args.dev_file, args.benchmark)
    states = state_paths(args.pilot_dir, args.states)
    identities = {name: adapter_identity(path) for name, path in states.items()}
    if args.check_only:
        print(json.dumps({"states": list(states), "question_ids": [row["id"] for _, row in rows]}, indent=2))
        return 0
    return run(args, rows, states, identities)


if __name__ == "__main__":
    sys.exit(main())
