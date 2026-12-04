"""Build filtered MATH splits (levels 3-4, no geometry, no [asy]) into splits/:
test.jsonl (MATH test), reward.jsonl and train_pool.jsonl (MATH train). Stratified by subject.
Also teacher_pool.jsonl: the train_pool rows the 0.6B baseline got wrong.

    python make_splits.py [--no-include-precalc] [--seed 0] [--test-per-subject 200] [--reward-per-subject 60]
"""
import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from math_utils import MATH_SUBJECTS, load_math

ap = argparse.ArgumentParser()
ap.add_argument("--include-precalc", action=argparse.BooleanOptionalAction, default=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--test-per-subject", type=int, default=200)
ap.add_argument("--reward-per-subject", type=int, default=60)
ap.add_argument("--out-dir", default="splits")
args = ap.parse_args()

# Baseline correctness by id, and the old Mac baseline problems (no ids, so match by question text).
base = {m: {r["id"]: r["correct"] for r in map(json.loads, gzip.open(f"results/math_full/Qwen3-{m}.jsonl.gz", "rt"))}
        for m in ["0.6B", "1.7B"]}
mac = {r["question"].strip() for r in map(json.loads, open("results/baseline_Qwen3-0.6B.jsonl"))
       if r["set"].startswith("math_L")}

# Filter, counting drops in order. load_math already skips solutions without a \boxed answer.
rows = load_math()
n_raw = sum(pq.read_metadata(f"data/hendrycks_math/{s}/{sp}-00000-of-00001.parquet").num_rows
            for s in MATH_SUBJECTS for sp in ["train", "test"])
filters = [("no boxed answer", lambda r: True),
           ("level not 3/4", lambda r: r["level"] in ("Level 3", "Level 4")),
           ("geometry", lambda r: r["subject"] != "geometry"),
           ("[asy]", lambda r: "[asy]" not in r["question"]),
           ("precalc", lambda r: args.include_precalc or r["subject"] != "precalculus")]
dropped = {"no boxed answer": n_raw - len(rows)}
for name, keep in filters[1:]:
    dropped[name] = len(rows) - len(kept := [r for r in rows if keep(r)])
    rows = kept
for r in rows:
    r["correct_0.6b"], r["correct_1.7b"] = base["0.6B"].get(r["id"]), base["1.7B"].get(r["id"])

# Split per subject with a fixed seed.
rng = random.Random(args.seed)
out = {"test": [], "reward": [], "train_pool": []}
for subject in sorted({r["subject"] for r in rows}):
    test = [r for r in rows if r["subject"] == subject and r["split"] == "test"]
    train = [r for r in rows if r["subject"] == subject and r["split"] == "train"]
    rng.shuffle(test), rng.shuffle(train)
    eligible = [r for r in train if r["question"].strip() not in mac]
    for name, pool, n in [("test", test, args.test_per_subject), ("reward", eligible, args.reward_per_subject)]:
        if len(pool) < n:
            print(f"WARNING: {subject} has only {len(pool)} {name} problems (wanted {n}); taking all")
        out[name] += pool[:n]
    reward_ids = {r["id"] for r in out["reward"]}
    out["train_pool"] += [r for r in train if r["id"] not in reward_ids]

Path(args.out_dir).mkdir(exist_ok=True)
for name, split_rows in out.items():
    with open(f"{args.out_dir}/{name}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in split_rows)
# Teacher pool: train_pool problems the 0.6B student got wrong (a subset of train_pool, not a separate split).
teacher = [r for r in out["train_pool"] if r["correct_0.6b"] is False]
with open(f"{args.out_dir}/teacher_pool.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in teacher)
print(f"teacher_pool: {len(teacher)} rows " + str(dict(sorted(Counter(r["subject"] for r in teacher).items()))))

# Sanity checks.
print("\n1. Rows per subject x level")
for name, split_rows in out.items():
    c = Counter((r["subject"], r["level"]) for r in split_rows)
    print(f"{name} ({len(split_rows)} rows)")
    for s in sorted({s for s, _ in c}):
        print(f"  {s:26s} L3 {c[s, 'Level 3']:5d}  L4 {c[s, 'Level 4']:5d}")

print("\n2. Overlap checks")
for key in ["id", "question"]:
    seen = Counter(v for split_rows in out.values() for v in {r[key].strip() for r in split_rows})
    assert all(n == 1 for n in seen.values()), f"{key} appears in more than one file"
assert not any(r["question"].strip() in mac for r in out["reward"]), "Mac-baseline problem in reward"
print(f"  OK: no shared id or question across files; none of {len(mac)} Mac-baseline problems in reward")

print("\n3. Baseline accuracy (0.6B / 1.7B); ! = 0.6B below 15% or above 90%")
for name in ["reward", "test"]:
    print(name)
    by = defaultdict(list)
    for r in out[name]:
        by[r["subject"]].append(r)
    for s, rs in sorted(by.items()):
        acc = {m: sum(bool(r[f"correct_{m}"]) for r in rs) / len(rs) for m in ["0.6b", "1.7b"]}
        missing = sum(r["correct_0.6b"] is None or r["correct_1.7b"] is None for r in rs)
        flag = " !" if not 0.15 <= acc["0.6b"] <= 0.90 else ""
        print(f"  {s:26s} n={len(rs):4d}  {acc['0.6b']:6.1%}  {acc['1.7b']:6.1%}{flag}"
              + (f"  ({missing} missing baseline rows)" if missing else ""))

print(f"\n4. Dropped by each filter (applied in order, from {n_raw} raw problems)")
for name, n in dropped.items():
    print(f"  {name:16s} {n:6d}")
