"""How many rounds does the controller need? Runs it against the fake student many times, no GPU, no files.

For each gap (how far the planted best format is ahead) and training noise, prints the share of subjects whose
best format the controller names correctly after a given number of rounds per subject (x6 for total rounds).

    python simulate.py [--trials 100] [--gaps 0.01 0.02 0.03 0.05] [--train-noise 0 0.02 0.04]
"""
import argparse
import random
from collections import defaultdict

from controller import thompson
from controller_student import FORMATS, fake_gains, make_fake, read_jsonl

CHECKPOINTS = [3, 6, 9, 12, 18, 24, 30, 45, 60]  # rounds per subject


def trial(reward_rows, gap, train_noise, sigma, seed):
    """One controller run; returns {rounds per subject: subjects named correctly}."""
    accuracy = make_fake(gap, train_noise, seed=seed)
    rng = random.Random(seed)
    correct = defaultdict(int)
    for subject, rows in reward_rows.items():
        gains = fake_gains(subject, gap, seed)
        base = accuracy([], rows)
        rewards = {fmt: [] for fmt in FORMATS}
        for k in range(1, CHECKPOINTS[-1] + 1):
            fmt = thompson(rewards, sigma, rng)
            rewards[fmt].append(accuracy([{"subject": subject, "format": fmt}], rows) - base)
            if k in CHECKPOINTS:
                pick = max(FORMATS, key=lambda f: sum(rewards[f]) / (len(rewards[f]) + 1))
                correct[k] += pick == max(gains, key=gains.get)
    return correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05])
    ap.add_argument("--train-noise", type=float, nargs="+", default=[0.0, 0.02, 0.04])
    ap.add_argument("--sigma", type=float, default=0.05, help="controller's assumed reward noise")
    args = ap.parse_args()

    reward_rows = defaultdict(list)
    for r in read_jsonl("splits/reward.jsonl"):
        reward_rows[r["subject"]].append(r)

    print("share of subjects with the right best format, by rounds per subject (total rounds = x6)")
    print(f"{'gap':>5s} {'noise':>5s} " + " ".join(f"{k:>5d}" for k in CHECKPOINTS))
    for gap in args.gaps:
        for noise in args.train_noise:
            totals = defaultdict(int)
            for seed in range(args.trials):
                for k, c in trial(reward_rows, gap, noise, args.sigma, seed).items():
                    totals[k] += c
            n = args.trials * len(reward_rows)
            print(f"{gap:5.2f} {noise:5.2f} " + " ".join(f"{totals[k] / n:5.0%}" for k in CHECKPOINTS), flush=True)


if __name__ == "__main__":
    main()
