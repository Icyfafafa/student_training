"""Zero-shot baseline of Qwen3 (thinking off) on the full MATH dataset (train + test) with vLLM.

One process uses one GPU. To use N GPUs, run N processes with --shard i --num-shards N
(run_baseline.sbatch does this for you):

    CUDA_VISIBLE_DEVICES=0 python baseline.py --model models/Qwen3-0.6B --shard 0 --num-shards 1
"""
import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from math_verify import parse, verify
from vllm import LLM, SamplingParams

INSTRUCTION = "Solve the problem step by step. Put your final answer in \\boxed{}."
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--chunk-size", type=int, default=1000, help="problems between progress saves")
    ap.add_argument("--n-samples", type=int, default=1, help="responses per problem (16 for pass@16)")
    ap.add_argument("--limit", type=int, help="only use N random problems (for a quick test)")
    # Qwen's recommended non-thinking settings. Raise --presence-penalty (0-2) if outputs repeat.
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--out-dir", default="results/math_full")
    args = ap.parse_args()

    samples = load_math()
    if args.limit:
        samples = random.Random(0).sample(samples, args.limit)
    samples = samples[args.shard::args.num_shards]
    name = Path(args.model).name
    out_path = Path(args.out_dir) / f"{name}_shard{args.shard}of{args.num_shards}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume: keep problems that already have all their samples, drop any half-written ones, redo the rest.
    mode = "w"
    if out_path.exists():
        lines = out_path.read_text().splitlines()
        ids = [json.loads(l)["id"] for l in lines]
        done = {i for i, c in Counter(ids).items() if c == args.n_samples}
        out_path.write_text("".join(l + "\n" for l, i in zip(lines, ids) if i in done))
        samples = [s for s in samples if s["id"] not in done]
        mode = "a"
        print(f"resuming: {len(done)} problems already done, {len(samples)} left", flush=True)

    # V100 has no bfloat16, so use float16. Some MATH prompts (asymptote code) reach 1.7k tokens, so leave
    # room for them on top of the full generation budget.
    # gpu_memory_utilization is lowered from 0.9: the top-k/top-p sampler needs memory vLLM doesn't reserve
    # and runs out on a full 32GB V100.
    llm = LLM(args.model, dtype="half", max_model_len=args.max_tokens + 2048, seed=0,
              gpu_memory_utilization=0.8)
    params = SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                            min_p=0.0, presence_penalty=args.presence_penalty,
                            max_tokens=args.max_tokens, n=args.n_samples)

    start = time.time()
    n_out = 0
    with out_path.open(mode) as f:
        for i in range(0, len(samples), args.chunk_size):
            batch = samples[i:i + args.chunk_size]
            messages = [[{"role": "user", "content": f"{s['question']}\n\n{INSTRUCTION}"}]
                        for s in batch]
            outputs = llm.chat(messages, params, chat_template_kwargs={"enable_thinking": False})
            for s, o in zip(batch, outputs):
                for j, out in enumerate(o.outputs):  # one row per sample; the full response is kept
                    row = {**s, "sample": j, "response": out.text, "correct": is_correct(s["gold"], out.text),
                           "truncated": out.finish_reason == "length", "n_tokens": len(out.token_ids)}
                    f.write(json.dumps(row) + "\n")
                    n_out += row["n_tokens"]
            f.flush()
            print(f"{name} shard {args.shard}: {i + len(batch)}/{len(samples)} "
                  f"({time.time() - start:.0f}s, {n_out / (time.time() - start):.0f} tok/s)", flush=True)


if __name__ == "__main__":
    main()
