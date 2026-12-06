"""Split train_pool into problems whose three teacher outputs are all usable, and problems to rerun.

    python split_correct.py

A row is kept if it has a <solution> and its final answer matches the key. Everything else (and extra copies of a
problem) moves from teacher_outputs/<format>.jsonl to teacher_outputs/rejected/<format>.jsonl, so running
`teacher.py --n 2100` again requests exactly the missing problems. Run this again afterwards.

Writes splits/train_ready.jsonl (all three formats kept) and splits/train_rerun.jsonl (the rest of train_pool).
"""
import json
import re
from pathlib import Path

from math_utils import is_correct, last_boxed

FORMATS = ["mathOnly", "principle", "mistake"]


def tidy(answer):
    """Drop formatting the shared grader trips on: row spacing, trailing period, "M =", multiple-choice letter."""
    answer = re.sub(r"\\\\\s*\[[^\]]*\]", r"\\\\", answer).strip().rstrip(" .")
    answer = re.sub(r"^(\\,|\s)*(\\(mathbf|mathrm|vec|boldsymbol)\s*(\{\w\}|\w)|[A-Za-z])\s*=", "", answer)
    return re.sub(r"^\\text(bf)?\{\s*\([A-E]\)\s*\}(\\ )?", "", answer.strip()).strip()


def usable(row):
    if not row["solution"] or not last_boxed(row["solution"]):
        return False
    if row["correct"]:
        return True
    gold = row["gold"].strip().rstrip(" .")
    return is_correct(gold, "\\boxed{" + tidy(last_boxed(row["solution"])) + "}")


def main():
    Path("teacher_outputs/rejected").mkdir(exist_ok=True)
    kept_ids = []
    for fmt in FORMATS:
        path = Path(f"teacher_outputs/{fmt}.jsonl")
        kept, rejected, regraded = {}, [], 0
        for line in path.open():
            row = json.loads(line)
            if row["id"] not in kept and usable(row):
                if not row["correct"]:
                    row.update(correct=True, regraded=True)
                    regraded += 1
                kept[row["id"]] = row
            else:
                rejected.append(row)
        with open(f"teacher_outputs/rejected/{fmt}.jsonl", "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rejected)
        path.write_text("".join(json.dumps(r) + "\n" for r in kept.values()))
        kept_ids.append(set(kept))
        print(f"{fmt}: kept {len(kept)} ({regraded} newly regraded), moved {len(rejected)} to rejected/")

    ready = set.intersection(*kept_ids)
    pool = Path("splits/train_pool.jsonl").read_text().splitlines(keepends=True)
    for name, wanted in [("train_ready", True), ("train_rerun", False)]:
        lines = [line for line in pool if (json.loads(line)["id"] in ready) == wanted]
        Path(f"splits/{name}.jsonl").write_text("".join(lines))
        print(f"splits/{name}.jsonl: {len(lines)} problems")


if __name__ == "__main__":
    main()
