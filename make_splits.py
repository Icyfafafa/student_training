"""Build filtered MATH splits (levels 3-5, no geometry, no [asy], 0.6B pass rate under 50%) into splits/:
test.jsonl (MATH test), reward.jsonl and train_pool.jsonl (MATH train). Stratified by subject.
The pass rate is the share of 0.6B's 16 samples that were correct (results/math_full/pass16_counts.json,
written by pass_counts.py). Also teacher_pool.jsonl: now the same rows as train_pool, since every one of
them already passes the pass-rate filter.

    python make_splits.py [--no-include-precalc] [--seed 0] [--test-per-subject 200] [--reward-per-subject 60]
"""
import argparse
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from math_utils import MATH_SUBJECTS, load_math

ap = argparse.ArgumentParser()
ap.add_argument("--include-precalc", action=argparse.BooleanOptionalAction, default=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--test-per-subject", type=int, default=200)
ap.add_argument("--reward-per-subject", type=int, default=60)
ap.add_argument("--max-passrate", type=float, default=0.5, help="keep problems with 0.6B pass rate below this")
ap.add_argument("--out-dir", default="splits")
args = ap.parse_args()

# Baseline correctness by id, and the old Mac baseline problems (no ids, so match by question text).
base = {m: {r["id"]: r["correct"] for r in map(json.loads, gzip.open(f"results/math_full/Qwen3-{m}.jsonl.gz", "rt"))}
        for m in ["0.6B", "1.7B"]}
rate = {m: {i: c / 16 for i, c in counts.items()}
        for m, counts in json.load(open("results/math_full/pass16_counts.json")).items()}
mac = {r["question"].strip() for r in map(json.loads, open("results/baseline_Qwen3-0.6B.jsonl"))
       if r["set"].startswith("math_L")}

def norm(question):
    """Ignore spacing, $, braces and punctuation: MATH repeats some problems with only those changed."""
    return re.sub(r"[^a-z0-9\\^_+\-=<>/*]", "", question.lower())


# Filter, counting drops in order. load_math already skips solutions without a \boxed answer.
rows = load_math()
n_raw = sum(pq.read_metadata(f"data/hendrycks_math/{s}/{sp}-00000-of-00001.parquet").num_rows
            for s in MATH_SUBJECTS for sp in ["train", "test"])
filters = [("no boxed answer", lambda r: True),
           ("level not 3-5", lambda r: r["level"] in ("Level 3", "Level 4", "Level 5")),
           ("geometry", lambda r: r["subject"] != "geometry"),
           ("[asy]", lambda r: "[asy]" not in r["question"]),
           ("precalc", lambda r: args.include_precalc or r["subject"] != "precalculus"),
           ("0.6B passrate", lambda r: rate["0.6B"][r["id"]] < args.max_passrate)]
dropped = {"no boxed answer": n_raw - len(rows)}
for name, keep in filters[1:]:
    dropped[name] = len(rows) - len(kept := [r for r in rows if keep(r)])
    rows = kept
unique = list({norm(r["question"]): r for r in rows}.values())
dropped["duplicate"] = len(rows) - len(unique)
rows = unique
for r in rows:
    r["correct_0.6b"], r["correct_1.7b"] = base["0.6B"].get(r["id"]), base["1.7B"].get(r["id"])
    r["passrate_0.6b"], r["passrate_1.7b"] = rate["0.6B"][r["id"]], rate["1.7B"][r["id"]]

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
# Teacher pool: every train_pool problem is one the 0.6B student mostly fails, so it is the whole train_pool.
teacher = out["train_pool"]
with open(f"{args.out_dir}/teacher_pool.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in teacher)
print(f"teacher_pool: {len(teacher)} rows " + str(dict(sorted(Counter(r["subject"] for r in teacher).items()))))

# Sanity checks.
print("\n1. Rows per subject x level")
for name, split_rows in out.items():
    c = Counter((r["subject"], r["level"]) for r in split_rows)
    print(f"{name} ({len(split_rows)} rows)")
    for s in sorted({s for s, _ in c}):
        print(f"  {s:26s} L3 {c[s, 'Level 3']:5d}  L4 {c[s, 'Level 4']:5d}  L5 {c[s, 'Level 5']:5d}")

print("\n2. Overlap checks")
for key, value in [("id", lambda r: r["id"]), ("question", lambda r: norm(r["question"]))]:
    seen = Counter(value(r) for split_rows in out.values() for r in split_rows)
    assert all(n == 1 for n in seen.values()), f"{key} appears more than once"
assert not any(r["question"].strip() in mac for r in out["reward"]), "Mac-baseline problem in reward"
print(f"  OK: no shared id or question across files; none of {len(mac)} Mac-baseline problems in reward")

print("\n3. Mean pass rate over 16 samples (0.6B / 1.7B)")
for name, split_rows in out.items():
    print(name)
    by = defaultdict(list)
    for r in split_rows:
        by[r["subject"]].append(r)
    for s, rs in sorted(by.items()):
        m6, m17 = (sum(r[f"passrate_{m}"] for r in rs) / len(rs) for m in ["0.6b", "1.7b"])
        print(f"  {s:26s} n={len(rs):4d}  {m6:6.1%}  {m17:6.1%}")

print(f"\n4. Dropped by each filter (applied in order, from {n_raw} raw problems)")
for name, n in dropped.items():
    print(f"  {name:16s} {n:6d}")
