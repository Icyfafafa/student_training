"""Measure how often Qwen3-0.6B solves the synthetic problems (Apple Silicon, MLX), 16 samples each.

Same prompt and sampling as baseline.py. --seeds also runs the seed problems, whose cluster pass rates are known,
to check that the Mac gives similar numbers.

    .venv/bin/python check_difficulty.py [--seeds]

Writes synthetic/qwen0.6b_samples.jsonl (one row per sample). Problems already there are skipped.
"""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

from math_utils import is_correct

INSTRUCTION = "Solve the problem step by step. Put your final answer in \\boxed{}."
N, MAX_TOKENS, CHUNK = 16, 4096, 1  # one problem at a time: 64 long answers at once ran a 16 GB Mac out of memory
ROOT = Path(__file__).parent


def read(path):
    return [json.loads(line) for line in path.open()]


def main():
    new = [r for p in sorted((ROOT / "synthetic").glob("claude-*.jsonl")) for r in read(p) if not r["reject"]]
    pool = {r["id"]: r for r in read(ROOT / "splits" / "train_pool.jsonl")}
    todo = new + ([pool[i] for i in dict.fromkeys(r["seed_id"] for r in new)] if "--seeds" in sys.argv else [])

    out_path = ROOT / "synthetic" / "qwen0.6b_samples.jsonl"
    done = {r["id"] for r in read(out_path)} if out_path.exists() else set()
    todo = [r for r in todo if r["id"] not in done]
    print(f"{len(todo)} problems x {N} samples", flush=True)

    mx.random.seed(0)
    model, tok = load(str(ROOT / "models" / "Qwen3-0.6B"))
    sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20)
    start = time.time()
    with out_path.open("a") as f:
        for i in range(0, len(todo), CHUNK):
            batch = [(r, j) for r in todo[i:i + CHUNK] for j in range(N)]
            prompts = [tok.apply_chat_template([{"role": "user", "content": f"{r['question']}\n\n{INSTRUCTION}"}],
                                               add_generation_prompt=True, enable_thinking=False) for r, _ in batch]
            texts = batch_generate(model, tok, prompts, max_tokens=MAX_TOKENS, sampler=sampler,
                                   completion_batch_size=len(batch)).texts
            for (r, j), text in zip(batch, texts):
                f.write(json.dumps({"id": r["id"], "sample": j, "response": text,
                                    "correct": is_correct(r["gold"], text),
                                    "truncated": len(tok.encode(text)) >= MAX_TOKENS - 2}) + "\n")
            f.flush()
            mx.clear_cache()
            print(f"{min(i + CHUNK, len(todo))}/{len(todo)} problems ({time.time() - start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
