"""Print accuracy per split, level and subject from results/math_full/*.jsonl (all shards merged)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "results/math_full")
models = sorted({p.name.split("_shard")[0] for p in out_dir.glob("*_shard*.jsonl")})
for model in models:
    rows = [json.loads(line) for p in out_dir.glob(f"{model}_shard*.jsonl") for line in p.open()]
    print(f"\n{model}: {len(rows)} problems")
    for field in ["split", "level", "subject"]:
        groups = defaultdict(list)
        for r in rows:
            groups[r[field]].append(r)
        print(f"{field:<26}{'n':>6}{'accuracy':>10}{'truncated':>11}{'mean_tok':>10}")
        for key, g in sorted(groups.items()):
            print(f"{key:<26}{len(g):>6}{sum(r['correct'] for r in g) / len(g):>10.1%}"
                  f"{sum(r['truncated'] for r in g):>11}{sum(r['n_tokens'] for r in g) / len(g):>10.0f}")
    print(f"{'ALL':<26}{len(rows):>6}{sum(r['correct'] for r in rows) / len(rows):>10.1%}"
          f"{sum(r['truncated'] for r in rows):>11}")
