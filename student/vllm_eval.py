"""Fast Reward evaluation with vLLM: one engine for the whole run, each round's adapter loaded with a LoRARequest.

Turn it on with "eval_backend": "vllm" in the Student config. Optional keys:
  "eval_samples"     answers per question (default 4); accuracy is the share of all answers that are correct
  "vllm_gpu_memory"  share of GPU memory vLLM may take (default 0.35; training uses the same GPU)
Prompt and sampling match student/evaluate.py: same chat template and instruction, thinking off, temperature 0.7,
top_p 0.8, top_k 20, up to 4096 new tokens. Grading is math_utils.is_correct.
"""
import json
import time
from pathlib import Path

from math_utils import is_correct, last_boxed
from student.checkpoint_eval import ROOT
from student.encode import encode_prompt, load_tokenizer
from student.evaluate import GENERATION
from student.model import save_adapter

MAX_LORA_RANKS = (8, 16, 32, 64, 128, 256)  # values vLLM accepts for max_lora_rank


class VLLMEvaluator:
    def __init__(self, model_dir, dtype, lora_rank, samples=4, gpu_memory=0.35):
        from vllm import LLM

        self.samples = samples
        self.tokenizer = load_tokenizer(model_dir, local_files_only=True)
        self.rows = {r["id"]: r for r in map(json.loads, (ROOT / "splits/reward.jsonl").open())}
        self.llm = LLM(str(model_dir), dtype=dtype, seed=0, max_model_len=6144, gpu_memory_utilization=gpu_memory,
                       enable_lora=True, max_loras=1,
                       max_lora_rank=next(r for r in MAX_LORA_RANKS if r >= lora_rank))
        self.loaded = 0  # every saved adapter gets a new LoRA id, so vLLM never reuses stale weights

    def evaluate(self, student, ids, output, *, seed, base_only=False):
        """Grade the reward questions `ids` on the live adapter (or the bare base model) and write
        output/answers.jsonl and output/evaluation.json. A finished evaluation is reused on resume."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.lora.request import LoRARequest

        output = Path(output)
        summary = output / "evaluation.json"
        if summary.is_file():
            return json.loads(summary.read_text())
        output.mkdir(parents=True, exist_ok=True)
        lora = None
        if not base_only:
            adapter = output / "adapter"
            if not adapter.exists():
                save_adapter(student, adapter)
            self.loaded += 1
            lora = LoRARequest(f"adapter-{self.loaded}", self.loaded, str(adapter.resolve()))

        rows = [self.rows[i] for i in ids]
        prompts = [TokensPrompt(prompt_token_ids=encode_prompt(self.tokenizer, r["question"],
                                                               add_instruction=True)["input_ids"]) for r in rows]
        params = SamplingParams(n=self.samples, temperature=GENERATION["temperature"], top_p=GENERATION["top_p"],
                                top_k=GENERATION["top_k"], min_p=0.0, max_tokens=GENERATION["max_new_tokens"],
                                seed=seed)
        start = time.time()
        outputs = self.llm.generate(prompts, params, lora_request=lora, use_tqdm=False)
        seconds = time.time() - start

        records = [{"id": r["id"], "sample": k, "gold": r["gold"], "answer": last_boxed(c.text),
                    "correct": is_correct(r["gold"], c.text), "generated_tokens": len(c.token_ids),
                    "truncated": c.finish_reason == "length", "response": c.text}
                   for r, out in zip(rows, outputs) for k, c in enumerate(out.outputs)]
        with (output / "answers.jsonl").open("w") as f:
            f.writelines(json.dumps(record) + "\n" for record in records)
        tokens = sum(r["generated_tokens"] for r in records)
        result = {"status": "completed", "backend": "vllm", "base_only": base_only, "questions": len(rows),
                  "samples": self.samples, "completed": len(rows), "planned": len(rows), "answers": len(records),
                  "correct": sum(r["correct"] for r in records),
                  "accuracy": sum(r["correct"] for r in records) / len(records),
                  "truncated": sum(r["truncated"] for r in records), "generated_tokens": tokens,
                  "generation_seconds": seconds, "tokens_per_second": tokens / seconds if seconds else None}
        summary.write_text(json.dumps(result, indent=1))
        return result
