"""The controller's view of the student: training examples in, accuracy on reward problems out.

    accuracy(examples, eval_rows) -> fraction of eval_rows the student gets right after training on examples
    ([] = the untrained student).

Two versions of it:
  make_fake(...)  a fake student with a planted best format per subject plus noise, to test the controller
                  without GPUs.
  lora_accuracy   the real thing: train a fresh LoRA on the examples, then grade the student on eval_rows.
"""
import json
import random
from pathlib import Path

FORMATS = ["mathOnly", "principle", "mistake"]
ROOT = Path(__file__).parent


def read_jsonl(path):
    return [json.loads(line) for line in (ROOT / path).open()]


def load_examples():
    """{format: {problem id: example}} for the train_ready problems (all three formats usable), plus "official":
    MATH's own solutions to the same problems (a baseline)."""
    ready = {r["id"]: r for r in read_jsonl("splits/train_ready.jsonl")}
    examples = {fmt: {r["id"]: {k: r[k] for k in ["id", "subject", "level", "format", "question", "solution"]}
                      for r in read_jsonl(f"teacher_outputs/{fmt}.jsonl") if r["id"] in ready}
                for fmt in FORMATS}
    examples["official"] = {r["id"]: {**{k: ready[r["id"]][k] for k in ["id", "subject", "level", "question"]},
                                      "format": "official", "solution": r["official_solution"]}
                            for r in read_jsonl("teacher_outputs/solutions.jsonl") if r["id"] in ready}
    return examples


# ---- fake backend ----
def fake_gains(subject, gap, seed=0):
    """Hidden true accuracy gain per format: two formats get 0-4 points, the planted best one `gap` more than
    the better of those."""
    rng = random.Random(f"{seed}/{subject}")
    best = rng.choice(FORMATS)
    gains = {fmt: rng.uniform(0, 0.04) for fmt in FORMATS if fmt != best}
    gains[best] = max(gains.values()) + gap
    return gains


def make_fake(gap=0.03, train_noise=0.02, samples=4, seed=0):
    """Fake accuracy(): the true gain, plus train_noise (sd, one draw per training run, like changing the LoRA
    seed), plus the sampling noise of grading `samples` answers to each eval problem. Seeded, so reproducible."""
    rng = random.Random(seed)

    def accuracy(examples, eval_rows):
        gain = 0.0
        if examples:
            # "official" (MATH's solutions) has no planted gain: only training noise.
            gain = fake_gains(examples[0]["subject"], gap, seed).get(examples[0]["format"], 0.0) + rng.gauss(0, train_noise)
        hits = [rng.random() < min(1.0, max(0.0, r["passrate_0.6b"] + gain)) for r in eval_rows for _ in range(samples)]
        return sum(hits) / len(hits)
    return accuracy


# ---- LoRA backend ----
def lora_accuracy(examples, eval_rows):
    """Train a fresh LoRA on examples (dicts with question and solution; [] means no training), sample the
    student on every eval_rows question and return the fraction correct, graded with math_utils.is_correct."""
    raise NotImplementedError("plug in the LoRA training and eval here")

