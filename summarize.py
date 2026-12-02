"""Print pass@k, truncation and length per split, level and subject from a results folder (all shards merged).

    python summarize.py results/math_full/<jobid>

pass@k uses the unbiased estimator over the n samples per problem (n=1 gives plain accuracy).
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

out_dir = Path(sys.argv[1])
models = sorted({p.name.split("_shard")[0] for p in out_dir.glob("*_shard*.jsonl")})
for model in models:
    probs = {}  # id -> {split, level, subject, correct: [...], truncated, n_tokens}
    for p in out_dir.glob(f"{model}_shard*.jsonl"):
        for line in p.open():
            r = json.loads(line)
            d = probs.setdefault(r["id"], {**{k: r[k] for k in ("split", "level", "subject")},
                                           "correct": 0, "n": 0, "truncated": 0, "tokens": 0})
            d["correct"] += r["correct"]
            d["n"] += 1
            d["truncated"] += r["truncated"]
            d["tokens"] += r["n_tokens"]
    n = max(d["n"] for d in probs.values())
    ks = [k for k in (1, 4, 16) if k <= n]
    pass_at = lambda d, k: 1 - comb(d["n"] - d["correct"], k) / comb(d["n"], k)
    print(f"\n{model}: {len(probs)} problems x {n} samples")
    for field in ["split", "level", "subject", None]:
        groups = defaultdict(list)
        for d in probs.values():
            groups[d[field] if field else "ALL"].append(d)
        print(f"{field or '':<26}{'problems':>9}" + "".join(f"{'pass@' + str(k):>9}" for k in ks)
              + f"{'truncated':>11}{'mean_tok':>10}")
        for key, g in sorted(groups.items()):
            print(f"{key:<26}{len(g):>9}" + "".join(f"{sum(pass_at(d, k) for d in g) / len(g):>9.1%}" for k in ks)
                  + f"{sum(d['truncated'] for d in g):>11}"
                  + f"{sum(d['tokens'] for d in g) / sum(d['n'] for d in g):>10.0f}")
