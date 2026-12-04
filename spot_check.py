"""Print --n random train_pool problems per subject (question and gold answer), to read by eye.

    python spot_check.py [--n 10] [--seed 0] [--file splits/train_pool.jsonl]
"""
import argparse
import json
import random
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--file", default="splits/train_pool.jsonl")
args = ap.parse_args()

by_subject = defaultdict(list)
for r in map(json.loads, open(args.file)):
    by_subject[r["subject"]].append(r)

rng = random.Random(args.seed)
for subject, rows in sorted(by_subject.items()):
    print(f"\n{'=' * 30} {subject} ({len(rows)} problems) {'=' * 30}")
    for r in rng.sample(rows, min(args.n, len(rows))):
        print(f"\n[{r['id']}, {r['level']}]\n{r['question']}\n  GOLD: {r['gold']}")
