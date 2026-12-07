"""Notebook deployment helpers for isolated single-GPU workers."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import time
from zipfile import ZIP_DEFLATED, ZipFile


MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer_config.json", "tokenizer.json")
POLICIES = {"MathOnly": "mathOnly", "Principle": "principle", "Mistake": "mistake", "Controller": "thompson"}


def gpu_mask(index):
    if type(index) is not int or index < 0:
        raise ValueError("GPUS must contain distinct nonnegative visible GPU indices")
    parent_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if parent_mask is None:
        return str(index)
    devices = parent_mask.split(",")
    if index >= len(devices) or devices[index].strip() in ("", "-1"):
        raise ValueError(f"GPU {index} is outside the notebook's CUDA_VISIBLE_DEVICES")
    return devices[index].strip()


def environment(gpu):
    return {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_mask(gpu), "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}


def gpu_profile(python, gpu, needs_vllm):
    probe = """import json, torch
import sys
from importlib.metadata import version
p = torch.cuda.get_device_properties(0)
print(json.dumps(dict(name=p.name, capability=[p.major,p.minor], memory_bytes=p.total_memory,
                      dtype='bfloat16' if p.major>=8 and torch.cuda.is_bf16_supported(including_emulation=False) else 'float16',
                      torch=torch.__version__, cuda=torch.version.cuda,
                      vllm=version('vllm') if sys.argv[1] == '1' else None)))
"""
    return json.loads(subprocess.check_output([str(python), "-B", "-c", probe, str(int(needs_vllm))],
                                              env=environment(gpu), text=True))


def freeze(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != data:
        raise ValueError(f"Existing settings differ at {path}. Choose a distinct run name.")
    if not path.exists():
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def check_model(python, model_dir, fetch):
    if fetch:
        cmd = """import sys
from huggingface_hub import snapshot_download
from student.encode import MODEL, REVISION
snapshot_download(MODEL, revision=REVISION, local_dir=sys.argv[1], allow_patterns=sys.argv[2:])
"""
        env = {**os.environ, "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
        subprocess.run([str(python), "-B", "-c", cmd, str(model_dir), *MODEL_FILES], env=env, check=True)
    missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Set MODEL_DIR to the pinned snapshot or select FETCH_MODEL. Missing: {missing}")


def training_command(python, repo, model_dir, work, run_id, task, dtype):
    contract = json.loads((repo / "student/formal-training.json").read_text(encoding="utf-8"))
    config = json.loads((repo / contract["student_config"]).read_text(encoding="utf-8"))
    actual = (config["optimizer"]["lr"], config["lora"]["rank"], config["lora"]["alpha"],
              config["training_prompt"], config["micro_batch_size"], config["accumulation"],
              config["round_budget"], config["eval_samples"], config["eval_backend"])
    if (actual != (2e-5, 4, 8, "B", 1, 1, {"questions": 25}, 4, "vllm") or config.get("reward_limit") is not None
            or (contract["rounds"], contract["questions_per_round"], contract["controller_seed"]) != (180, 25, 0)):
        raise ValueError("Unexpected upstream formal configuration")
    runtime = work / "configs" / f"{run_id}.json"
    freeze(runtime, {**config, "model_dir": str(model_dir.resolve()), "dtype": dtype})
    common = ["--student-config", str(runtime), "--rounds", str(contract["rounds"]),
              "--n", str(contract["questions_per_round"])]
    if task == "Controller":
        return [str(python), "-B", "controller.py", "--backend", "lora", "--policy", "thompson", "--run", run_id,
                "--seed", str(contract["controller_seed"]), *common]
    return [str(python), "-B", "-m", "student.fixed_run", "--strategy", POLICIES[task],
            "--output", str(run_directory(repo, run_id, task)), *common]


def run_directory(repo, name, task):
    return repo / "results" / ("controller" if task == "Controller" else "student") / run_id(name)


def run_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value) or len(value) > 96:
        raise ValueError(f"Invalid run label {value!r}")
    return value


def run_jobs(repo, work, labels, gpus, command):
    """Spread independent jobs over the GPUs, with one process at a time per GPU."""
    if not labels or not gpus or len(set(labels)) != len(labels) or len(set(gpus)) != len(gpus):
        raise ValueError("Supply distinct nonempty run names and visible GPU indices")
    for gpu in gpus:
        gpu_mask(gpu)
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    attempt = time.time_ns()

    def worker(gpu, names):
        outcomes = {}
        for name in names:
            label = run_id(name)
            path = logs / f"{label}-{attempt}.log"
            print(f"{label} -> GPU {gpu}, log {path}", flush=True)
            with path.open("w", encoding="utf-8") as log:
                try:
                    cmd = command(name, gpu)
                    log.write(json.dumps(cmd) + "\n")
                    log.flush()
                    rc = subprocess.run(cmd, cwd=repo, env=environment(gpu), stdout=log, stderr=log).returncode
                except Exception as error:
                    log.write(f"{type(error).__name__}: {error}\n")
                    rc = 1
            outcomes[label] = {"returncode": rc, "log": str(path)}
        return outcomes

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, gpu, labels[i::len(gpus)]) for i, gpu in enumerate(gpus)]
        return {label: result for future in futures for label, result in future.result().items()}


def export_training(repo, work, tasks, full=False):
    archive = work / f"training-export-{time.time_ns()}.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as package:
        for name, task in tasks.items():
            source = run_directory(repo, name, task)
            if not source.exists():
                continue
            if full:
                files = (path for path in source.rglob("*") if path.is_file())
            else:
                files = [path for path in (source / "log.jsonl", source / "student-config.json",
                                           source / "fixed-plan.json",
                                           source / "training.runtime.json",
                                           source / "training/training_summary.json") if path.is_file()]
                tip = max(source.glob("training/step-*/checkpoint.json"), default=None)
                if tip:
                    files.extend([tip, *(tip.parent / "adapter" / file for file in
                                         ("student_adapter.json", "adapter_config.json", "adapter_model.safetensors"))])
            for path in files:
                package.write(path, f"{name}/{path.relative_to(source).as_posix()}")
            profile = work / "profiles" / f"{name}.json"
            if profile.is_file():
                package.write(profile, f"{name}/notebook-gpu-profile.json")
    return archive
