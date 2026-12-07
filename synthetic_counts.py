"""Save per-problem results of the synthetic pass@16 run (job 575749), so the raw responses aren't needed.

    python synthetic_counts.py

Writes synthetic/pass16_counts.json (correct out of 16 per problem, both models) and synthetic/hard.jsonl
(the problems Qwen3-0.6B solves less than half the time).
"""
import json
from collections import Counter
from pathlib import Path

JOB = Path("results/math_full/575749")

kept = [r for r in map(json.loads, open("synthetic/claude-sonnet-5-5.jsonl")) if not r["reject"]]
out = {}
for model in ["0.6B", "1.7B"]:
    n, correct = Counter(), Counter()
    for path in JOB.glob(f"Qwen3-{model}_shard*.jsonl"):
        for line in path.open():
            r = json.loads(line)
            n[r["id"]] += 1
            correct[r["id"]] += r["correct"]
    assert set(n) == {r["id"] for r in kept} and set(n.values()) == {16}, f"{model}: incomplete run"
    out[model] = dict(sorted(correct.items()))
Path("synthetic/pass16_counts.json").write_text(json.dumps(out))

hard = [r for r in kept if out["0.6B"][r["id"]] < 8]
Path("synthetic/hard.jsonl").write_text("".join(json.dumps(r) + "\n" for r in hard))
print(f"{len(kept)} problems, {len(hard)} under 50% for 0.6B")
