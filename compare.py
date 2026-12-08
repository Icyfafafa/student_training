"""Compare controller runs: python compare.py [run folders]  (default: results/controller/final-*)

Prints, per run, the untrained accuracy and the end accuracy (mean of each subject's last 5 rounds, to average
out the ~3-point noise of one measurement), which formats Thompson picked, the test-set results in
results/test/*/evaluation.json, and saves the accuracy curve to results/controller/compare.png if matplotlib
is installed."""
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

tests = {Path(p).parent.name: json.loads(Path(p).read_text()) for p in sorted(glob.glob("results/test/*/evaluation.json"))}
if tests:  # written by student/offline_vllm.py on the test split
    print(f"\nTest set ({next(iter(tests.values()))['questions']} problems; acc = share of all samples correct)")
    print(f"{'model':16s} {'status':>9s} {'acc':>6s} {'any of 4':>8s} {'tokens':>7s} {'trunc':>6s}")
    for k, r in tests.items():
        print(f"{k:16s} {r['status']:>9s} {r['mean_sample_accuracy']:6.1%} {r['any_correct_rate']:8.1%} "
              f"{r['mean_generated_tokens']:7.0f} {r['truncation_rate']:6.1%}")
    print(f"\n{'subject':26s}" + "".join(f"{k[:11]:>12s}" for k in tests))
    for s in sorted(next(iter(tests.values()))["by_subject"]):
        print(f"{s:26s}" + "".join(f"{r['by_subject'][s]['mean_sample_accuracy']:12.1%}" for r in tests.values()))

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
