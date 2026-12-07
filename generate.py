"""Write new MATH-style problems with Claude, through the Claude Code CLI (uses your subscription, not an API key).

Each train_pool problem seeds one new problem. A second call solves the new problem without seeing the proposed
answer; it is kept only if the two answers match and it is not a copy of an existing problem.

    python generate.py --n 5 --dry-run
    python generate.py --n 20 --model claude-haiku-5-5
    python generate.py --n 2100 --variants 10 --resume-at 03:30   # as many as possible over two usage windows

Appends to synthetic/<model>.jsonl (kept and rejected rows, see "reject"). Work already there is skipped, so
rerunning resumes. Test and reward problems are never used as seeds. The same --seed picks the same seeds.
--variants K writes up to K problems per seed (all seeds get one before any gets two). With --resume-at, hitting the
usage limit waits until that time and carries on; the next limit stops the run.
"""
import argparse
import json
import os
import random
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

from math_utils import is_correct

ROOT = Path(__file__).parent

WRITE = """Here is a competition math problem (subject: {subject}, {level} of 5).

{question}

Write one new problem for the same subject and difficulty. It should practise a related idea, but ask a different
question: changing only the numbers or the story is not enough. It must be self-contained (no figures), have exactly
one correct answer that can be written as a short LaTeX expression, and not be solvable by guessing.
Use $...$ for math in the question. Reply with:
- question: the new problem only
- solution: your worked solution, checked carefully
- answer: the final answer alone, as LaTeX without $ signs, words or working"""

SOLVE = """Solve this problem carefully.

{question}

Give the final answer as a short LaTeX expression without $ signs or \\boxed. If the problem is ambiguous,
inconsistent or missing information, set well_posed to false."""


LIMIT = re.compile(r"(hit|reached) your .{0,30}limit|usage limit|session limit|weekly limit", re.IGNORECASE)


class UsageLimit(Exception):
    pass


def norm(question):
    """Same rule as make_splits.py: ignore spacing, $, braces and punctuation."""
    return re.sub(r"[^a-z0-9\\^_+\-=<>/*]", "", question.lower())


def ask(model, effort, prompt, fields):
    """One CLI call returning (structured reply, list-price cost, a rough measure of subscription use)."""
    schema = {"type": "object", "properties": {k: {"type": t} for k, t in fields.items()}, "required": list(fields)}
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--safe-mode", "--tools", "",
           "--no-session-persistence", "--system-prompt", "You are a careful competition mathematician.",
           "--output-format", "json", "--json-schema", json.dumps(schema)]
    run = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=900, env=env,
                         cwd=tempfile.gettempdir())
    try:
        out = json.loads(run.stdout)
    except ValueError:
        out = {}
    if "structured_output" in out and not out.get("is_error"):
        return out["structured_output"], out["total_cost_usd"]
    error = str(out.get("result") or run.stderr or run.stdout)[-400:]
    if LIMIT.search(error) or out.get("api_error_status") == 429:
        raise UsageLimit(error)
    raise RuntimeError(error or json.dumps(out)[-400:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="number of seed problems")
    ap.add_argument("--model", default="claude-sonnet-5-5", help="writes the problems")
    ap.add_argument("--verifier", default="claude-sonnet-5-5", help="solves them blind")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--subject")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variants", type=int, default=1, help="problems per seed")
    ap.add_argument("--resume-at", help="HH:MM to wait for after the first usage limit")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    splits = {name: [json.loads(line) for line in (ROOT / "splits" / f"{name}.jsonl").open()]
              for name in ["train_pool", "reward", "test"]}
    seeds = [r for r in splits["train_pool"] if not args.subject or r["subject"] == args.subject]
    random.Random(args.seed).shuffle(seeds)

    out_path = ROOT / "synthetic" / f"{args.model}.jsonl"
    seen = {norm(r["question"]) for rows in splits.values() for r in rows}

    resume_at = None
    if args.resume_at:  # the next time the clock shows HH:MM
        hour, minute = map(int, args.resume_at.split(":"))
        resume_at = datetime.now().replace(hour=hour, minute=minute, second=0, microsecond=0)
        if resume_at <= datetime.now():
            resume_at += timedelta(days=1)

    if run_once(args, seeds, out_path, seen) != "done" and resume_at:  # "errors" may be an unrecognised limit
        print(f"{datetime.now():%H:%M} waiting until {resume_at:%a %H:%M}", flush=True)
        while datetime.now() < resume_at:  # wall clock, so it stays right if the Mac sleeps
            time.sleep(60)
        print(f"{datetime.now():%H:%M} resuming", flush=True)
        run_once(args, seeds, out_path, seen)
    print(f"{datetime.now():%H:%M} finished", flush=True)


def run_once(args, seeds, out_path, seen):
    """Generate until the work runs out ("done"), the usage limit ("limit") or repeated errors ("errors")."""
    old = [json.loads(line) for line in out_path.open()] if out_path.exists() else []
    done = {(r["seed_id"], r.get("variant", 0)) for r in old}
    earlier = {}
    for r in old:
        earlier.setdefault(r["seed_id"], []).append(r["question"])
    seen |= {norm(r["question"]) for r in old}
    todo = [(r, v) for v in range(args.variants) for r in seeds[:args.n] if (r["id"], v) not in done]
    print(f"{len(todo)} problems to try, up to {2 * len(todo)} CLI calls", flush=True)
    if args.dry_run or not todo:
        if todo:
            print("--- first request ---\n" + WRITE.format(**todo[0][0]))
        return "done"

    def make(r, v):
        prompt = WRITE.format(**r)
        if earlier.get(r["id"]):
            prompt += "\n\nThese were already written from it. Make yours clearly different:\n\n" + \
                      "\n\n".join(earlier[r["id"]])
        new, cost1 = ask(args.model, args.effort, prompt,
                         {"question": "string", "solution": "string", "answer": "string"})
        check, cost2 = ask(args.verifier, args.effort, SOLVE.format(**new),
                           {"answer": "string", "well_posed": "boolean"})
        gold = new["answer"].strip().strip("$").strip()
        return {"id": f"synth/{args.model}/{r['id']}" + (f"/{v}" if v else ""), "seed_id": r["id"], "variant": v,
                "subject": r["subject"], "level": r["level"], "question": new["question"],
                "solution": new["solution"], "gold": gold, "verifier_answer": check["answer"],
                "well_posed": check["well_posed"], "model": args.model, "verifier": args.verifier,
                "effort": args.effort, "cost_usd_equivalent": cost1 + cost2}

    out_path.parent.mkdir(exist_ok=True)
    kept = failed = in_a_row = 0
    status = "done"
    with out_path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(make, r, v): r for r, v in todo}
        for i, future in enumerate(as_completed(futures), 1):
            if future.cancelled():
                continue
            try:
                row = future.result()
            except Exception as e:  # not saved, so rerunning retries it
                failed += 1
                in_a_row += 1
                print(f"[{i}/{len(todo)}] {futures[future]['id']} FAILED: {e}", flush=True)
                if isinstance(e, UsageLimit):
                    status = "limit"
                elif in_a_row >= 20 and status == "done":
                    status = "errors"
                if status != "done":
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
                time.sleep(15)  # give a passing server problem time to clear
                continue
            in_a_row = 0
            answer = "\\boxed{" + row["verifier_answer"].strip().strip("$") + "}"
            if not row["well_posed"]:
                row["reject"] = "ill_posed"
            elif not is_correct(row["gold"], answer):
                row["reject"] = "answers_differ"
            elif norm(row["question"]) in seen:
                row["reject"] = "duplicate"
            else:
                row["reject"] = None
            seen.add(norm(row["question"]))
            earlier.setdefault(row["seed_id"], []).append(row["question"])
            kept += not row["reject"]
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {row['seed_id']} {row['reject'] or 'kept'}", flush=True)
    print(f"{datetime.now():%H:%M} stopped ({status}): kept {kept}, failed {failed} -> {out_path}", flush=True)
    return status


if __name__ == "__main__":
    main()
