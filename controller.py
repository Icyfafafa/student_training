"""Learn which teaching format helps the student most in each subject (Thompson-sampling bandit).

Each round picks a subject (round robin), then a format by Thompson sampling. The student trains on --n
train_ready problems of that subject written in that format; the reward is its accuracy gain on that subject's
reward problems (splits/reward.jsonl). The k-th round of a subject uses the same problems whatever the format,
so formats are compared on equal problems. Rounds are logged to results/controller/<run>/log.jsonl, and a rerun
with the same --run resumes from the log. The reward is the accuracy change since the subject's previous round
(the first time: since the untrained student), because the LoRA student keeps training across rounds.

--policy picks the format each round. Baselines use the same loop, problems and training, so only the choice differs:
  thompson         the controller (default)
  fixed:<format>   always mathOnly, principle or mistake, e.g. fixed:principle
  random           a uniformly random format each round
  official         MATH's own solutions to the same problems
  none             no training: the reward is just the noise of re-measuring the untrained student

    python controller.py --backend fake --rounds 180                   # test the loop, no GPU
    python controller.py --backend fake --policy fixed:mistake         # a baseline
    python controller.py --backend lora --student-config config.json --run pilot
    python simulate.py                                                 # how many rounds the fake student needs
"""
import argparse
import json
import math
import random
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

from controller_student import FORMATS, ROOT, fake_gains, load_examples, make_fake, read_jsonl
from student.checkpoint_eval import output_lock, save_answers
from student.controller_run import ControllerRun
from student.train import write_json


def thompson(rewards, sigma, rng):
    """Draw from each format's posterior mean (normal prior at 0 worth one round) and return the best format."""
    draw = lambda r: rng.gauss(sum(r) / (len(r) + 1), sigma / math.sqrt(len(r) + 1))
    return max(FORMATS, key=lambda fmt: draw(rewards[fmt]))


def make_policy(name, sigma):
    """policy(rewards for this subject, rng) -> the format to train on this round ("none" = no training)."""
    if name == "thompson":
        return lambda rewards, rng: thompson(rewards, sigma, rng)
    if name == "random":
        return lambda rewards, rng: rng.choice(FORMATS)
    if name in ["official", "none"]:
        return lambda rewards, rng: name
    if name.startswith("fixed:") and name[6:] in FORMATS:
        return lambda rewards, rng: name[6:]
    raise SystemExit(f"unknown --policy {name}; use thompson, random, official, none or fixed:<{'|'.join(FORMATS)}>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["fake", "lora"], default="fake")
    ap.add_argument("--student-config", type=Path, help="JSON configuration for the real Student")
    ap.add_argument("--policy", default="thompson", help="thompson, fixed:<format>, random, official or none")
    ap.add_argument("--run", help="run folder name (default: <backend>_<policy>)")
    ap.add_argument("--rounds", type=int, default=180, help="total rounds, including ones already logged")
    ap.add_argument("--n", type=int, default=100, help="training problems per round")
    ap.add_argument("--sigma", type=float, default=0.05, help="assumed noise of one reward")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gap", type=float, default=0.03, help="fake: how far the planted best format is ahead")
    ap.add_argument("--train-noise", type=float, default=0.02, help="fake: sd of run-to-run training noise")
    args = ap.parse_args()
    policy_fn = make_policy(args.policy, args.sigma)
    args.run = args.run or f"{args.backend}_{args.policy.replace(':', '_')}"
    real = args.backend == "lora"
    if real and args.student_config is None:
        ap.error("--backend lora requires --student-config")
    if real and (Path(args.run).name != args.run or args.run in (".", "..")):
        ap.error("--run must be a directory name")
    out = ROOT / "results" / "controller" / args.run
    out.mkdir(parents=True, exist_ok=True)
    with output_lock(out) if real else nullcontext():
        return run(args, policy_fn, out)


def run(args, policy_fn, out):
    examples = load_examples()
    reward_rows = defaultdict(list)
    for r in read_jsonl("splits/reward.jsonl"):
        reward_rows[r["subject"]].append(r)
    subjects = sorted(reward_rows)

    log_path = out / "log.jsonl"
    log = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()] if log_path.exists() else []
    if any(row["policy"] != args.policy for row in log):
        raise SystemExit(f"{log_path} was made with another --policy; pick a different --run")
    rewards = {s: defaultdict(list, {fmt: [] for fmt in FORMATS}) for s in subjects}
    last = {}  # each subject's accuracy after its latest round (the student keeps training across rounds)
    for row in log:
        rewards[row["subject"]][row["format"]].append(row["reward"])
        last[row["subject"]] = row["accuracy"]
    base_path = out / "base.json"  # untrained accuracy per subject, measured once
    base = json.loads(base_path.read_text()) if base_path.exists() else {}
    rng = random.Random(f"{args.seed}/{len(log)}")
    student = None
    if args.backend == "lora":
        student = ControllerRun(args.student_config, out, {
            "policy": args.policy, "n": args.n, "seed": args.seed, "sigma": args.sigma,
        }, log)
        if log:
            version, integers, gaussian = log[-1]["policy_rng_state"]
            rng.setstate((version, tuple(integers), gaussian))
    else:
        if (out / "student-config.json").exists():
            raise ValueError("Choose a new run name for the fake Student")
        accuracy = make_fake(args.gap, args.train_noise, seed=args.seed)

    with (nullcontext() if student else log_path.open("a")) as f:
        for t in range(len(log), args.rounds):
            subject = subjects[t % len(subjects)]
            if student and student.should_stop(t):
                break
            reward_ids = student.reward_ids(reward_rows[subject]) if student else None
            if subject not in base:
                if student:
                    baseline = student.baseline(subject, reward_ids)
                    if baseline is None:
                        break
                    base[subject] = baseline["accuracy"]
                    write_json(base_path, base)
                else:
                    base[subject] = accuracy([], reward_rows[subject])
                    base_path.write_text(json.dumps(base, indent=1))
            fmt = policy_fn(rewards[subject], rng)
            k = t // len(subjects)  # how many rounds this subject had before
            ids = []
            if fmt != "none":
                ids = sorted(i for i in examples[fmt] if examples[fmt][i]["subject"] == subject)
                ids = random.Random(f"{args.seed}/{subject}/{k}").sample(ids, min(args.n, len(ids)))
            if student:
                measurement = student.round(t, subject, fmt, ids, reward_ids)
                if measurement is None:
                    break
                acc = measurement["accuracy"]
            else:
                acc = accuracy([examples[fmt][i] for i in ids], reward_rows[subject])
            # Gain from this round only: compare with this subject's previous measurement (the untrained base
            # the first time). Comparing with the base would credit this round with all earlier training.
            reward = acc - last.get(subject, base[subject])
            last[subject] = acc
            rewards[subject][fmt].append(reward)
            row = {"round": t, "policy": args.policy, "subject": subject, "format": fmt, "accuracy": acc,
                   "base": base[subject], "reward": reward, "ids": ids}
            if student:
                log.append({**row, "student": measurement["student"], "policy_rng_state": rng.getstate()})
                save_answers(log_path, log)
            else:
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(f"[{t}] {subject:26s} {fmt:10s} acc={acc:.3f} reward={reward:+.3f}", flush=True)

    columns = FORMATS + sorted({fmt for s in subjects for fmt in rewards[s]} - set(FORMATS))
    print(f"\n{'subject':26s} " + " ".join(f"{fmt:>17s}" for fmt in columns) + "  best")
    policy = {}
    for s in subjects:
        means = {fmt: sum(r) / len(r) if r else float("nan") for fmt, r in rewards[s].items()}
        policy[s] = max(FORMATS, key=lambda fmt: sum(rewards[s][fmt]) / (len(rewards[s][fmt]) + 1))  # posterior mean
        cells = " ".join(f"{means.get(fmt, float('nan')):+.3f} (n={len(rewards[s][fmt]):3d})" for fmt in columns)
        true_best = ""
        if args.backend == "fake":
            gains = fake_gains(s, args.gap, args.seed)
            true_best = f"  true best: {max(gains, key=gains.get)}"
        print(f"{s:26s} {cells}  {policy[s] if args.policy == 'thompson' else '-'}{true_best}")
    if args.policy == "thompson":  # baselines don't learn a policy
        (out / "policy.json").write_text(json.dumps(policy, indent=1))


if __name__ == "__main__":
    main()
