"""Offline Dev/Test evaluation using the same vLLM generation and grading as Reward."""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from student.checkpoint_eval import (
    BASE_FILES, DEV_HASH, ROOT, SEED, WEIGHTS_HASH, Stop, check_grader, cuda_profile, frozen_json,
    output_lock, package_versions, save_answers, sha256,
)
from student.encode import MODEL, REVISION, load_tokenizer
from student.train import write_json
from student.vllm_eval import MAX_LORA_RANKS, adapter_request, engine_options, generate_records, load_engine, sampling_options

TEST_HASH = "ceac800ea66ffa95f0f4423f7c9d49f68bc57b6ed351a5492fc79eaf40fd618a"
DEV30_HASH = "6aa9b1a6cdd14ebf83b69353a7567f2789842a4eeefa71bd3368ccca8528d24a"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text_sha256(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def cohort_rows(cohort):
    path = ROOT / ("splits/test.jsonl" if cohort == "test" else "splits/dev.jsonl")
    checksum, count = (TEST_HASH, 1193) if cohort == "test" else (DEV_HASH, 64)
    if text_sha256(path) != checksum:
        raise ValueError(f"Frozen split hash differs: {path}")
    rows = [{key: row[key] for key in ("id", "subject", "question", "gold")}
            for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())]
    index = {row["id"]: i for i, row in enumerate(rows)}
    if not (len(rows) == len(index) == count):
        raise ValueError(f"Expected {count} distinct questions in {path}")
    indexed = list(enumerate(rows))
    if cohort == "dev30":
        manifest = ROOT / "student/offline_dev30.json"
        if text_sha256(manifest) != DEV30_HASH:
            raise ValueError("Frozen Dev-30 order differs")
        order = read(manifest)["question_ids"]
        if len(order) != 30 or len(set(order)) != 30:
            raise ValueError("Expected 30 distinct questions")
        indexed = [indexed[index[qid]] for qid in order]
    return indexed, checksum


def inspect_adapter(path, allow_unverified):
    if path is None:
        return None, None
    path = path.resolve()
    if not (path / "adapter_config.json").is_file():
        path = path / "adapter"
    config_path, weights = path / "adapter_config.json", path / "adapter_model.safetensors"
    config = read(config_path)
    ranks = [config.get("r"), *(config.get("rank_pattern") or {}).values()]
    if config.get("peft_type") != "LORA" or any(
            type(rank) is not int or not 1 <= rank <= MAX_LORA_RANKS[-1] for rank in ranks):
        raise ValueError(f"Expected a vLLM-compatible PEFT LoRA of rank 1–{MAX_LORA_RANKS[-1]}: {path}")
    if config.get("task_type") not in (None, "CAUSAL_LM"):
        raise ValueError("The adapter must target a causal LM")
    meta_path = path / "student_adapter.json"
    metadata = read(meta_path) if meta_path.is_file() else {}
    if (metadata and (metadata.get("base_model_id"), metadata.get("revision")) != (MODEL, REVISION)
            or config.get("revision") not in (None, "", REVISION)):
        raise ValueError("The adapter identifies a different base model or revision")
    known_model = config.get("base_model_name_or_path") == MODEL
    if not (metadata or known_model or allow_unverified):
        raise ValueError("Adapter base is unverified. Confirm its provenance and pass --allow-unverified-adapter.")
    paths = [config_path, weights] + ([meta_path] if meta_path.is_file() else [])
    return path, {"rank": max(ranks), "verified_revision": REVISION if metadata or config.get("revision") else None,
                  "trained_base_dtype": metadata.get("model_dtype"),
                  "sha256": {file.name: sha256(file) for file in paths}}


def batch_questions(indexed, samples, seed, flat, seconds):
    ids = [(row["id"], k) for _, row in indexed for k in range(samples)]
    if [(row["id"], row["sample"]) for row in flat] != ids:
        raise ValueError("vLLM returned different question or sample identities")
    return [{**row, "split_index": index, "seed": seed + index, "generation_seconds": seconds,
             "timing_scope": "batch" if len(indexed) > 1 else "question",
             "samples": flat[pos * samples:(pos + 1) * samples]}
            for pos, (index, row) in enumerate(indexed)]


def batch_history(directory, plan):
    files = sorted((directory / "batches").glob("batch-*.json"))
    records = []
    for file in files:
        offset = len(records)
        batch = read(file)
        expected = plan["question_ids"][offset:offset + plan["batch_size"]]
        if (file.name != f"batch-{offset:08d}.json" or not expected
                or [row["id"] for row in batch["questions"]] != expected):
            raise ValueError(f"Missing, incomplete or out-of-order committed batch: {file}")
        for row, index in zip(batch["questions"], plan["split_indices"][offset:offset + len(expected)], strict=True):
            if (row["split_index"] != index or row["seed"] != plan["seed"] + index
                    or [(sample["id"], sample["sample"]) for sample in row["samples"]]
                    != [(row["id"], k) for k in range(plan["sampling"]["n"])]):
                raise ValueError(f"Inconsistent sample identities in {file}")
        records.extend(batch["questions"])
    return records


def run_batches(directory, plan, indexed, generate, stop):
    journal = directory / "batches"
    journal.mkdir(exist_ok=True)
    records = batch_history(directory, plan)
    n, size = plan["sampling"]["n"], plan["batch_size"]
    if len(records) < len(indexed):
        for offset in range(len(records), len(indexed), size):
            if stop():
                break
            block = indexed[offset:offset + size]
            flat, seconds = generate([row for _, row in block], [plan["seed"] + i for i, _ in block])
            questions = batch_questions(block, n, plan["seed"], flat, seconds)
            write_json(journal / f"batch-{offset:08d}.json", {"questions": questions})
            records.extend(questions)
            print(f"{len(records)}/{len(indexed)} questions", flush=True)
    return records


def scores(rows):
    answers = [sample for row in rows for sample in row["samples"]]
    n = len(answers)
    correct = sum(sample["correct"] for sample in answers)
    solved = sum(any(sample["correct"] for sample in row["samples"]) for row in rows)
    tokens = sum(sample["generated_tokens"] for sample in answers)
    truncations = sum(sample["truncated"] for sample in answers)
    return {"questions": len(rows), "answers": n, "correct_samples": correct,
            "mean_sample_accuracy": correct / n if n else None, "questions_solved": solved,
            "any_correct_rate": solved / len(rows) if rows else None,
            "generated_tokens": tokens, "mean_generated_tokens": tokens / n if n else None,
            "truncated_samples": truncations, "truncation_rate": truncations / n if n else None}


def write_csv(path, rows):
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with staged.open("w", encoding="utf-8", newline="") as stream:
            if rows:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        staged.replace(path)


def write_archive(directory, archive):
    archive.parent.mkdir(parents=True, exist_ok=True)
    files = [directory / name for name in ("plan.json", "answers.jsonl", "questions.csv", "subjects.csv", "evaluation.json")]
    files.extend(sorted((directory / "batches").glob("batch-*.json")))
    files.extend(sorted(directory.glob("attempt-*.json")))
    with TemporaryDirectory(dir=archive.parent) as temp:
        staged = Path(temp) / archive.name
        with ZipFile(staged, "w", ZIP_DEFLATED) as package:
            for path in files:
                package.write(path, path.relative_to(directory).as_posix())
        staged.replace(archive)


def export_results(directory, plan, records, archive=None):
    by_subject = defaultdict(list)
    for record in records:
        by_subject[record["subject"]].append(record)
    subjects = {subject: scores(rows) for subject, rows in sorted(by_subject.items())}
    summary = scores(records)
    seconds = sum(row["generation_seconds"] for row in records[::plan["batch_size"]])
    planned = len(plan["question_ids"])
    summary.update(status="completed" if len(records) == planned else "partial", planned=planned,
                   samples_per_question=plan["sampling"]["n"], cohort=plan["cohort"], generation_seconds=seconds,
                   tokens_per_second=summary["generated_tokens"] / seconds if seconds else None,
                   questions_per_second=len(records) / seconds if seconds else None, by_subject=subjects)
    save_answers(directory / "answers.jsonl", records)
    write_csv(directory / "questions.csv", [
        {**{key: row[key] for key in ("id", "subject", "generation_seconds", "timing_scope")}, **scores([row])}
        for row in records])
    write_csv(directory / "subjects.csv", [{"subject": key, **value} for key, value in subjects.items()])
    write_json(directory / "evaluation.json", summary)
    if archive is not None:
        write_archive(directory, archive)
    return summary


def evaluate(args, plan, indexed, adapter):
    import torch

    if sys.platform != "linux" or torch.cuda.device_count() != 1:
        raise ValueError("Use Linux with exactly one visible CUDA device per evaluation worker")
    check_grader()
    _, gpu = cuda_profile("cuda:0", args.dtype)
    hashes = {name: sha256(args.model_dir / name) for name in BASE_FILES}
    if hashes["model.safetensors"] != WEIGHTS_HASH:
        raise ValueError("Base weights do not match the pinned Qwen3 revision")
    plan["base_sha256"] = hashes
    plan["runtime"] = {**gpu, "python": sys.version.split()[0],
                       "versions": {**package_versions(), "vllm": version("vllm")},
                       "attention_backend": os.environ.get("VLLM_ATTENTION_BACKEND"),
                       "vllm_use_v1": os.environ.get("VLLM_USE_V1")}
    stop = Stop(args.stop_at)
    with output_lock(args.output):
        if not (args.output / "plan.json").exists() and any(
                path.name != ".writer.lock" for path in args.output.iterdir()):
            raise ValueError("Use an empty output directory for a new evaluation")
        frozen_json(args.output / "plan.json", plan)
        existing = batch_history(args.output, plan)
        if len(existing) == len(indexed) or stop():
            return export_results(args.output, plan, existing, args.archive)
        started = time.perf_counter()
        attempt = {"previous_questions": len(existing)}
        try:
            tokenizer = load_tokenizer(args.model_dir, local_files_only=True)
            engine = load_engine(args.model_dir, plan["engine_options"])
            request = adapter_request(adapter, 1) if adapter else None
            attempt["model_setup_seconds"] = time.perf_counter() - started

            def generate(rows, seeds):
                return generate_records(engine, tokenizer, rows, samples=args.samples, seed=seeds,
                                        lora=request, strict=True)

            records = run_batches(args.output, plan, indexed, generate, stop)
            result = export_results(args.output, plan, records)
            attempt.update(status=result["status"], completed_questions=len(records))
        except BaseException as error:
            attempt.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            attempt["wall_seconds"] = time.perf_counter() - started
            write_json(args.output / f"attempt-{time.time_ns()}.json", attempt)
        if args.archive:
            write_archive(args.output, args.archive)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "evaluate", "export"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Full checkpoint directory or PEFT adapter directory; omit for Base")
    parser.add_argument("--allow-unverified-adapter", action="store_true")
    parser.add_argument("--cohort", choices=("dev30", "dev64", "test"), default="dev30")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--gpu-memory", type=float, default=0.75)
    parser.add_argument("--stop-at", type=float, default=float("inf"))
    args = parser.parse_args()
    if args.action == "export":
        with output_lock(args.output):
            plan = read(args.output / "plan.json")
            report = export_results(args.output, plan, batch_history(args.output, plan), args.archive)
        print(json.dumps(report, indent=2))
        return 0
    if args.cohort == "test" and args.samples is None and args.action == "evaluate":
        parser.error("Set --samples explicitly for the final Test protocol")
    args.samples = args.samples if args.samples is not None else 1
    if (args.samples < 1 or args.batch_size < 1 or not 0 < args.gpu_memory <= 1
            or not 0 <= args.seed < 2**63 - 1193):
        parser.error("Invalid sample count, batch size, seed or GPU memory fraction")
    indexed, checksum = cohort_rows(args.cohort)
    adapter, identity = inspect_adapter(args.checkpoint, args.allow_unverified_adapter)
    plan = {"engine": "vllm", "model": MODEL, "revision": REVISION, "cohort": args.cohort,
            "split_sha256": checksum, "question_ids": [row["id"] for _, row in indexed],
            "split_indices": [i for i, _ in indexed], "adapter": identity, "prompt": "B", "thinking": False,
            "seed": args.seed, "seed_policy": "base seed plus original split row index, per request",
            "batch_size": args.batch_size, "sampling": sampling_options(args.samples),
            "engine_options": engine_options(args.dtype, identity["rank"] if identity else None, args.gpu_memory),
            "source_sha256": {name: text_sha256(ROOT / name) for name in (
                "student/offline_vllm.py", "student/vllm_eval.py", "student/encode.py", "math_utils.py")}}
    if args.action == "plan":
        print(json.dumps(plan, indent=2))
        return 0
    if not args.model_dir:
        parser.error("evaluate requires --model-dir")
    result = evaluate(args, plan, indexed, adapter)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
