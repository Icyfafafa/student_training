"""Save per-problem correct counts (out of 16) from the pass@16 runs, so make_splits.py doesn't need the raw
~1 GB of responses.

    python pass_counts.py
"""
import json
from collections import Counter
from pathlib import Path

JOBS = {"0.6B": "results/math_full/569213", "1.7B": "results/math_full/569214"}

out = {}
for model, folder in JOBS.items():
    n, correct = Counter(), Counter()
    for path in Path(folder).glob("*.jsonl"):
        for line in path.open():
            r = json.loads(line)
            n[r["id"]] += 1
            correct[r["id"]] += r["correct"]
    assert n and set(n.values()) == {16}, f"{folder}: expected 16 samples for every problem"
    out[model] = dict(sorted(correct.items()))
    print(f"{model}: {len(n)} problems")
Path("results/math_full/pass16_counts.json").write_text(json.dumps(out))
