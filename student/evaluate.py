"""Optional fixed development evaluation for the pilot suite."""

import json
import random
import re
import time
from pathlib import Path

from student.encode import encode_prompt
from student.model import set_mode
from student.train import log_event, write_json


GENERATION = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
              "min_p": None, "max_new_tokens": 4096, "num_return_sequences": 1, "repetition_penalty": 1.0}


def _read_questions(path):
    rows = []
    ids = set()
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip()
                                                 for k in ("id", "question", "gold")) or row["id"] in ids:
                raise ValueError(f"Invalid row or duplicate ID at {path}:{number}")
            ids.add(row["id"])
            rows.append({k: row[k] for k in ("id", "question", "gold")})
    return rows


def read_dev(path, split_dir, *, minimum=0):
    """Validate the full development file and preserve its order."""
    rows = _read_questions(Path(path))
    if len(rows) < minimum:
        raise ValueError(f"Development file must contain at least {minimum} distinct questions")

    # Same normalization as make_splits.norm, without importing its file-writing entry point.
    def normalize(question):
        return re.sub(r"[^a-z0-9\\^_+\-=<>/*]", "", question.lower())

    normalized = {normalize(row["question"]) for row in rows}
    ids = {row["id"] for row in rows}
    if len(normalized) != len(rows) or "" in normalized:
        raise ValueError("Development file contains duplicate or empty normalized questions")
    for name in ("train_pool", "train_ready", "reward", "test"):
        for row in _read_questions(Path(split_dir) / f"{name}.jsonl"):
            if row["id"] in ids or normalize(row["question"]) in normalized:
                raise ValueError(f"Development data overlap with {name}: {row['id']}")
    return rows


def prepare_dev(path, split_dir, seed):
    """Validate supplied development data and select the same 32 questions for every evaluation."""
    path = Path(path)
    if not path.is_file():
        return [], f"No validated development file supplied ({path}); reward and test are not used"
    try:
        rows = read_dev(path, split_dir, minimum=32)
        from math_utils import is_correct  # noqa: F401 - verify dependencies before any evaluation
    except (OSError, ValueError, ImportError) as exc:
        return [], f"Development evaluation skipped: {exc}"
    return random.Random(seed).sample(sorted(rows, key=lambda r: r["id"]), 32), None


def generation_config(model, tokenizer):
    from transformers import GenerationConfig

    return GenerationConfig(**GENERATION, pad_token_id=tokenizer.pad_token_id,
                            bos_token_id=model.generation_config.bos_token_id,
                            eos_token_id=model.generation_config.eos_token_id or tokenizer.eos_token_id,
                            use_cache=model.config.use_cache)


def evaluate(student, tokenizer, rows, output, *, seed, stop_requested):
    import torch

    from math_utils import is_correct, last_boxed

    set_mode(student, training=False)
    model = student.model
    device = next(model.parameters()).device
    torch.cuda.synchronize(device)
    clock = time.perf_counter()
    config = generation_config(model, tokenizer)
    write_json(output / "generation.json", {"generation_config": config.to_dict(), "prompt": "B",
                                            "enable_thinking": False, "question_seed_start": seed,
                                            "grading": "math_utils.is_correct and last_boxed"})
    correct = done = 0
    with (output / "answers.jsonl").open("x", encoding="utf-8") as answers, torch.inference_mode():
        for i, row in enumerate(rows):
            if stop_requested():
                break
            torch.manual_seed(seed + i)
            prompt = encode_prompt(tokenizer, row["question"], add_instruction=True)
            inputs = {key: torch.tensor([value], device=device) for key, value in prompt.items()}
            generated = model.generate(**inputs, generation_config=config)[0, len(prompt["input_ids"]):].tolist()
            response = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            good = is_correct(row["gold"], response)
            log_event(answers, {**row, "response": response, "generated_token_ids": generated, "answer": last_boxed(response),
                                "correct": good, "generated_tokens": len(generated), "seed": seed + i,
                                "hit_token_limit": len(generated) == GENERATION["max_new_tokens"]})
            correct += good
            done += 1
    torch.cuda.synchronize(device)
    result = {"status": "completed" if done == len(rows) else "partial", "completed": done,
              "planned": len(rows), "correct": correct, "seconds": time.perf_counter() - clock}
    write_json(output / "evaluation.json", result)
    return result
