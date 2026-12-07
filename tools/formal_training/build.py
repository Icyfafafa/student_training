"""Build the formal training ZIP and a minimal overlay for the earlier b09b39a training package."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "b09b39a0e17fb2ff77e4f644b5ac27adbadc75bd"
FILES = (
    "controller.py", "controller_student.py", "math_utils.py",
    *(f"student/{name}.py" for name in ("__init__", "checkpoint_eval", "controller_backend", "controller_run",
                                       "data", "encode", "evaluate", "fixed_run", "live_eval", "model", "rounds",
                                       "train", "vllm_eval")),
    "student/controller-final.json", "student/formal-training.json", "student/requirements.txt",
    "student/templates/qwen3_training.jinja", "student/templates/LICENSE", "student/templates/README.md",
    "splits/train_ready.jsonl", "splits/reward.jsonl",
    *(f"teacher_outputs/{name}.jsonl" for name in ("mathOnly", "principle", "mistake", "solutions")),
    "tools/formal_training/README.md", "tools/formal_training/launch.py", "tools/formal_training/formal_training.ipynb",
)
UPDATES = {"controller.py", "controller_student.py", "student/fixed_run.py", "student/formal-training.json",
           "tools/formal_training/README.md", "tools/formal_training/launch.py",
           "tools/formal_training/formal_training.ipynb"}


def text(data):
    return data.replace(b"\r\n", b"\n")


def write_zip(out, payload, manifest):
    with ZipFile(out, "w") as archive:
        for name, data in sorted({**payload, "PACKAGE.json": json.dumps(manifest, indent=2).encode()}.items()):
            archive.writestr(ZipInfo(name, (2020, 1, 1, 0, 0, 0)), data, compress_type=ZIP_DEFLATED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = {name: text((ROOT / name).read_bytes()) for name in FILES}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    inherited = sorted(files.keys() - UPDATES)
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
    if git_status:
        source += " + working tree"
    for name in inherited:
        expected = subprocess.check_output(["git", "show", f"{BASE}:{name}"], cwd=ROOT)
        if files[name] != text(expected):
            raise ValueError(f"Training input changed since the supported base: {name}")
    tree_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    contract = {"format": 1, "source": source, "source_tree_sha256": tree_hash, "overlay_base": BASE, "files": hashes}
    args.output.mkdir(parents=True, exist_ok=True)
    write_zip(args.output / "291k-formal-training-runners.zip", files, {**contract, "inherited": []})
    write_zip(args.output / "291k-formal-training-runners-overlay.zip",
              {name: files[name] for name in UPDATES}, {**contract, "inherited": inherited})
    (args.output / "291k-formal-training-runners.ipynb").write_bytes(files["tools/formal_training/formal_training.ipynb"])


if __name__ == "__main__":
    main()
