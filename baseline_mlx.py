"""Quick zero-shot baseline of the Qwen3 models on GSM8K, MATH and DAPO-Math-17k.

Samples come from TRAIN splits only, so the test splits stay untouched for final evaluation.

    .venv/bin/python baseline.py --model models/Qwen3-0.6B
    .venv/bin/python baseline.py --model models/Qwen3-1.7B
"""
import argparse
import ast
import json
import random
import re
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from math_verify import parse, verify
from mlx_lm import batch_generate, load

SEED = 0
INSTRUCTION = "Solve the problem step by step. Put your final answer in \\boxed{}."
MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus"]


def read(repo, filename):
    path = hf_hub_download(repo, filename, repo_type="dataset",
                           local_dir=Path("data") / repo.split("/")[1])
    return pq.read_table(path).to_pylist()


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


def build_samples(n_gsm, n_per_level, n_dapo):
    rng = random.Random(SEED)
    out = []

    gsm = read("openai/gsm8k", "main/train-00000-of-00001.parquet")
    for r in rng.sample(gsm, n_gsm):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"set": "gsm8k", "question": r["question"], "gold": gold})

    math = []
    for subject in MATH_SUBJECTS:
        for r in read("EleutherAI/hendrycks_math", f"{subject}/train-00000-of-00001.parquet"):
            math.append({**r, "subject": subject})
    for level in range(1, 6):
        pool = [r for r in math if r["level"] == f"Level {level}" and last_boxed(r["solution"])]
        for r in rng.sample(pool, n_per_level):
            out.append({"set": f"math_L{level}", "question": r["problem"],
                        "gold": last_boxed(r["solution"]), "subject": r["subject"]})

    # DAPO stores each problem 100+ times: deduplicate, and drop problems whose labels disagree.
    path = hf_hub_download("BytedTsinghua-SIA/DAPO-Math-17k", "data/dapo-math-17k.parquet",
                           repo_type="dataset", local_dir="data/DAPO-Math-17k")
    labels = {}
    for r in pq.read_table(path, columns=["prompt", "reward_model"]).to_pylist():
        prompt, reward = (ast.literal_eval(v) if isinstance(v, str) else v
                          for v in (r["prompt"], r["reward_model"]))
        labels.setdefault(prompt[0]["content"], set()).add(str(reward["ground_truth"]))
    clean = []
    for content, golds in sorted(labels.items()):
        if len(golds) != 1 or re.search(r"[一-鿿]", content):  # English only
            continue
        question = content.split("\n\n", 1)[1].split("Remember to put your answer")[0].strip()
        clean.append({"set": "dapo", "question": question, "gold": next(iter(golds))})
    print(f"DAPO: {len(labels)} unique, {len(clean)} English with consistent labels")
    out += rng.sample(clean, n_dapo)
    return out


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-gsm", type=int, default=100)
    ap.add_argument("--n-per-level", type=int, default=20)
    ap.add_argument("--n-dapo", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=16, help="sequences generated at once")
    ap.add_argument("--chunk-size", type=int, default=50, help="problems between progress saves")
    ap.add_argument("--thinking", action="store_true", help="enable Qwen3 thinking mode")
    args = ap.parse_args()

    samples = build_samples(args.n_gsm, args.n_per_level, args.n_dapo)
    model, tok = load(args.model)
    name = Path(args.model).name + ("_thinking" if args.thinking else "")
    Path("results").mkdir(exist_ok=True)
    out_path = Path("results") / f"baseline_{name}.jsonl"

    start = time.time()
    with out_path.open("w") as f:
        for i in range(0, len(samples), args.chunk_size):
            batch = samples[i:i + args.chunk_size]
            prompts = [tok.apply_chat_template(
                [{"role": "user", "content": f"{s['question']}\n\n{INSTRUCTION}"}],
                add_generation_prompt=True, enable_thinking=args.thinking) for s in batch]
            # Greedy decoding (the mlx_lm default).
            result = batch_generate(model, tok, prompts, max_tokens=args.max_tokens,
                                    completion_batch_size=args.batch_size)
            texts = result.texts
            for s, text in zip(batch, texts):
                n_tokens = len(tok.encode(text))
                row = {**s, "response": text, "correct": is_correct(s["gold"], text),
                       "truncated": n_tokens >= args.max_tokens - 2}
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{name}: {i + len(batch)}/{len(samples)} ({time.time() - start:.0f}s, "
                  f"{result.stats.generation_tps:.0f} tok/s, "
                  f"peak {result.stats.peak_memory:.1f} GB)", flush=True)

    rows = [json.loads(line) for line in out_path.open()]
    print(f"\n{name}\n{'set':<10}{'n':>5}{'accuracy':>10}{'truncated':>11}")
    for key in dict.fromkeys(r["set"] for r in rows):
        group = [r for r in rows if r["set"] == key]
        print(f"{key:<10}{len(group):>5}{sum(r['correct'] for r in group) / len(group):>10.0%}"
              f"{sum(r['truncated'] for r in group):>11}")


if __name__ == "__main__":
    main()
