"""Compare controller runs: python compare.py [run folders]  (default: results/controller/final-*)

Prints, per run, the untrained accuracy and the end accuracy (mean of each subject's last 5 rounds, to average
out the ~3-point noise of one measurement), which formats Thompson picked, and saves the accuracy curve to
results/controller/compare.png if matplotlib is installed."""
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

LAST = 5
runs = [Path(p) for p in (sys.argv[1:] or sorted(glob.glob("results/controller/final-*")))]
curves, picks = {}, {}
subjects = None
print(f"{'run':24s} {'rounds':>6s} {'base':>6s} {'end':>6s} {'gain':>6s}  {'mean over run':>13s}")
for run in runs:
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    base = json.loads((run / "base.json").read_text())
    subjects = subjects or sorted(base)
    by_subject = defaultdict(list)
    current, curve = dict(base), []  # latest accuracy per subject, mean of those after each round
    for row in log:
        by_subject[row["subject"]].append(row["accuracy"])
        current[row["subject"]] = row["accuracy"]
        curve.append(sum(current.values()) / len(current))
    end = {s: sum(by_subject[s][-LAST:]) / len(by_subject[s][-LAST:]) for s in subjects}
    b, e = sum(base.values()) / len(base), sum(end.values()) / len(end)
    name = run.name.removeprefix("final-")
    print(f"{name:24s} {len(log):6d} {b:6.1%} {e:6.1%} {e - b:+6.1%}  {sum(curve) / len(curve):13.1%}")
    curves[name] = curve
    picks[name] = (log, base, end)

print(f"\nEnd accuracy per subject (mean of last {LAST} rounds); base in the first column")
print(f"{'subject':26s} {'base':>6s} " + " ".join(f"{n[:12]:>12s}" for n in picks))
for s in subjects:
    first = next(iter(picks.values()))[1][s]
    print(f"{s:26s} {first:6.1%} " + " ".join(f"{end[s]:12.1%}" for _, _, end in picks.values()))

for name, (log, _, _) in picks.items():
    if any(row["policy"] == "thompson" for row in log):
        print(f"\nFormats picked by {name} (all rounds | last 10 rounds per subject)")
        for s in subjects:
            rows = [row["format"] for row in log if row["subject"] == s]
            print(f"{s:26s} {dict(Counter(rows).most_common())} | {dict(Counter(rows[-10:]).most_common())}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("\n(no matplotlib: `uv pip install matplotlib` for the plot)")
fig, ax = plt.subplots(figsize=(8, 4.5))
for name, curve in curves.items():
    ax.plot(range(1, len(curve) + 1), curve, label=name, lw=2 if name == "thompson" else 1.2)
ax.set_xlabel("round (subjects take turns, 6 rounds = one pass over all subjects)")
ax.set_ylabel("Reward-set accuracy (mean over subjects)")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("results/controller/compare.png", dpi=200)
print("\nsaved results/controller/compare.png")
