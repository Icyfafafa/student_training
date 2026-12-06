"""Learn which teaching format helps the student most in each subject (Thompson-sampling bandit).

Each round picks a subject (round robin), then a format by Thompson sampling. The student trains on --n
train_ready problems of that subject written in that format; the reward is its accuracy gain on that subject's
reward problems (splits/reward.jsonl). The k-th round of a subject uses the same problems whatever the format,
so formats are compared on equal problems. Rounds are logged to results/controller/<run>/log.jsonl, and a rerun
with the same --run resumes from the log.

    python controller.py --backend fake --rounds 180      # test the loop, no GPU
    python controller.py --backend lora --run pilot        # once student.lora_accuracy exists
    python simulate.py                                     # how many rounds the fake student needs
"""
import argparse
import json
import math
import random
from collections import defaultdict

from student import FORMATS, ROOT, fake_gains, load_examples, lora_accuracy, make_fake, read_jsonl


def thompson(rewards, sigma, rng):
    """Draw from each format's posterior mean (normal prior at 0 worth one round) and return the best format."""
    draw = lambda r: rng.gauss(sum(r) / (len(r) + 1), sigma / math.sqrt(len(r) + 1))
    return max(FORMATS, key=lambda fmt: draw(rewards[fmt]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["fake", "lora"], default="fake")
    ap.add_argument("--run", default="fake")
    ap.add_argument("--rounds", type=int, default=180, help="total rounds, including ones already logged")
    ap.add_argument("--n", type=int, default=100, help="training problems per round")
    ap.add_argument("--sigma", type=float, default=0.05, help="assumed noise of one reward")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gap", type=float, default=0.03, help="fake: how far the planted best format is ahead")
    ap.add_argument("--train-noise", type=float, default=0.02, help="fake: sd of run-to-run training noise")
    args = ap.parse_args()
    if args.backend == "fake":
        accuracy = make_fake(args.gap, args.train_noise, seed=args.seed)
    else:
        accuracy = lora_accuracy

    examples = load_examples()
    reward_rows = defaultdict(list)
    for r in read_jsonl("splits/reward.jsonl"):
        reward_rows[r["subject"]].append(r)
    subjects = sorted(reward_rows)

    out = ROOT / "results" / "controller" / args.run
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "log.jsonl"
    log = [json.loads(line) for line in log_path.open()] if log_path.exists() else []
    rewards = {s: {fmt: [] for fmt in FORMATS} for s in subjects}
    for row in log:
        rewards[row["subject"]][row["format"]].append(row["reward"])
    base_path = out / "base.json"  # untrained accuracy per subject, measured once
    base = json.loads(base_path.read_text()) if base_path.exists() else {}
    rng = random.Random(f"{args.seed}/{len(log)}")

    with log_path.open("a") as f:
        for t in range(len(log), args.rounds):
            subject = subjects[t % len(subjects)]
            if subject not in base:
                base[subject] = accuracy([], reward_rows[subject])
                base_path.write_text(json.dumps(base, indent=1))
            fmt = thompson(rewards[subject], args.sigma, rng)
            k = t // len(subjects)  # how many rounds this subject had before
            ids = sorted(i for i in examples[fmt] if examples[fmt][i]["subject"] == subject)
            ids = random.Random(f"{args.seed}/{subject}/{k}").sample(ids, min(args.n, len(ids)))
            acc = accuracy([examples[fmt][i] for i in ids], reward_rows[subject])
            reward = acc - base[subject]
            rewards[subject][fmt].append(reward)
            f.write(json.dumps({"round": t, "subject": subject, "format": fmt, "accuracy": acc,
                                "base": base[subject], "reward": reward, "ids": ids}) + "\n")
            f.flush()
            print(f"[{t}] {subject:26s} {fmt:10s} acc={acc:.3f} reward={reward:+.3f}", flush=True)

    print(f"\n{'subject':26s} " + " ".join(f"{fmt:>17s}" for fmt in FORMATS) + "  best")
    policy = {}
    for s in subjects:
        means = {fmt: sum(r) / len(r) if r else float("nan") for fmt, r in rewards[s].items()}
        policy[s] = max(FORMATS, key=lambda fmt: sum(rewards[s][fmt]) / (len(rewards[s][fmt]) + 1))  # posterior mean
        cells = " ".join(f"{means[fmt]:+.3f} (n={len(rewards[s][fmt]):3d})" for fmt in FORMATS)
        gains = fake_gains(s, args.gap, args.seed)
        true_best = f"  true best: {max(gains, key=gains.get)}" if args.backend == "fake" else ""
        print(f"{s:26s} {cells}  {policy[s]}{true_best}")
    (out / "policy.json").write_text(json.dumps(policy, indent=1))


if __name__ == "__main__":
    main()
