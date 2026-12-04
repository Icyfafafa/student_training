"""MATH loading and grading helpers shared by baseline.py and make_splits.py."""
import re

import pyarrow.parquet as pq
from math_verify import parse, verify

MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus"]


def last_boxed(text):
    """Contents of the last \\boxed{...}, handling nested braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + 7, 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def is_correct(gold, response):
    answer = last_boxed(response)
    if answer is None:
        return False
    plain = lambda x: re.sub(r"\\text\{([^{}]*)\}", r"\1", x).replace(" ", "")
    if plain(answer) == plain(gold):
        return True
    try:
        return bool(verify(parse(f"$\\boxed{{{gold}}}$"), parse(f"$\\boxed{{{answer}}}$")))
    except Exception:
        return answer.strip() == gold.strip()


def load_math():
    rows = []
    for split in ["train", "test"]:
        for subject in MATH_SUBJECTS:
            path = f"data/hendrycks_math/{subject}/{split}-00000-of-00001.parquet"
            for i, r in enumerate(pq.read_table(path).to_pylist()):
                gold = last_boxed(r["solution"])
                if gold:
                    rows.append({"id": f"{split}/{subject}/{i}", "split": split, "subject": subject,
                                 "level": r["level"], "question": r["problem"], "gold": gold})
    return rows
