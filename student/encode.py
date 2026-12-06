"""Encode Module 1 messages for the pinned Qwen3-0.6B student."""

import hashlib
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TypedDict


MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DEFAULT_MAX_LENGTH = 3072
INSTRUCTION = r"Solve the problem step by step. Put your final answer in \boxed{}."
_IGNORE = -100
_ORIGINAL_TEMPLATE_HASH = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
_TRAINING_TEMPLATE_HASH = "1907918feb7afcf18fac8db1a419985b4773ac434e353cfae91b1949dcbf592b"
_TOKENIZER_HASHES = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}


class EncodedSample(TypedDict):
    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]


class EncodedBatch(TypedDict):
    input_ids: list[list[int]]
    labels: list[list[int]]
    attention_mask: list[list[int]]


def load_tokenizer(tokenizer_dir: str | Path | None = None, *, local_files_only: bool = False):
    """Load the pinned tokenizer from Hugging Face or a verified local copy."""
    from transformers import AutoTokenizer

    if tokenizer_dir is None:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, use_fast=True, local_files_only=local_files_only,
        )
    else:
        path = Path(tokenizer_dir)
        for name, expected in _TOKENIZER_HASHES.items():
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"{path / name} does not match {MODEL}@{REVISION}")
        tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    template = tokenizer.chat_template
    if not isinstance(template, str) or hashlib.sha256(template.encode()).hexdigest() != _ORIGINAL_TEMPLATE_HASH:
        raise ValueError(f"Unexpected tokenizer chat template for {MODEL}@{REVISION}")
    if not tokenizer.is_fast or tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("Expected a fast tokenizer with EOS and padding tokens")
    return tokenizer


@lru_cache(maxsize=1)
def _training_template() -> str:
    path = Path(__file__).with_name("templates") / "qwen3_training.jinja"
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != _TRAINING_TEMPLATE_HASH:
        raise ValueError(f"Official training template has an unexpected SHA-256: {path}")
    return content.decode("utf-8")


def build_prompt(question: str, *, add_instruction: bool = False) -> str:
    """Use the original question, optionally appending the baseline instruction."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Expected a non-empty question")
    return f"{question}\n\n{INSTRUCTION}" if add_instruction else question


def _decode(tokenizer, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _labels(tokenizer, ids, attention, mask, solution, question_id) -> list[int]:
    if not ids or len(ids) != len(mask) or len(ids) != len(attention) or any(bit != 1 for bit in attention):
        raise ValueError(f"{question_id}: inconsistent unpadded encoding lengths or attention mask")
    if any(bit not in (0, 1) for bit in mask):
        raise ValueError(f"{question_id}: assistant mask must be binary")
    active = [i for i, bit in enumerate(mask) if bit]
    if not active:
        raise ValueError(f"{question_id}: official assistant mask is empty")

    eos = len(ids) - 1
    if eos > 0 and ids[eos - 1] == tokenizer.eos_token_id and _decode(tokenizer, ids[eos:]) == "\n":
        eos -= 1
    start = active[0]
    if ids[eos] != tokenizer.eos_token_id or eos not in active or active != list(range(start, active[-1] + 1)):
        raise ValueError(f"{question_id}: expected a contiguous assistant mask through the assistant EOS")
    # Exact decoding also detects accidental supervision of the user, header or thinking block.
    if start == 0 or _decode(tokenizer, ids[start:eos + 1]) != solution + tokenizer.eos_token:
        raise ValueError(f"{question_id}: assistant mask does not select exactly the complete solution and EOS")
    return [_IGNORE] * start + ids[start:eos + 1] + [_IGNORE] * (len(ids) - eos - 1)


def encode_samples(
    tokenizer,
    samples: Iterable[dict],
    *,
    add_instruction: bool = False,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> list[EncodedSample]:
    """Encode Module 1 samples in order without padding, truncation or metadata."""
    if type(max_length) is not int or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    conversations, sample_ids = [], []
    for sample in samples:
        question_id = sample["id"]
        messages = sample["messages"]
        if [message.get("role") for message in messages] != ["user", "assistant"]:
            raise ValueError(f"{question_id}: expected one user message followed by one assistant message")
        solution = messages[1].get("content")
        if not isinstance(solution, str) or not solution.strip():
            raise ValueError(f"{question_id}: expected a non-empty solution")
        conversations.append([
            {"role": "user", "content": build_prompt(messages[0].get("content"), add_instruction=add_instruction)},
            {"role": "assistant", "content": solution},
        ])
        sample_ids.append(question_id)
    if not conversations:
        return []

    encoded = tokenizer.apply_chat_template(
        conversations, chat_template=_training_template(), tokenize=True, return_dict=True,
        return_assistant_tokens_mask=True, enable_thinking=False, add_generation_prompt=False,
        padding=False, truncation=False, tokenizer_kwargs={"verbose": False},
    )
    if "assistant_masks" not in encoded:
        raise ValueError("Tokenizer did not return an official assistant mask")

    result = []
    for question_id, messages, ids, attention, mask in zip(
        sample_ids, conversations, encoded["input_ids"], encoded["attention_mask"], encoded["assistant_masks"],
        strict=True,
    ):
        if len(ids) > max_length:
            raise ValueError(f"{question_id}: encoded length {len(ids)} exceeds max_length {max_length}")
        result.append({
            "input_ids": ids,
            "labels": _labels(tokenizer, ids, attention, mask, messages[1]["content"], question_id),
            "attention_mask": attention,
        })
    return result


def encode_sample(tokenizer, sample: dict, *, add_instruction: bool = False,
                  max_length: int = DEFAULT_MAX_LENGTH) -> EncodedSample:
    """Encode one Module 1 sample using the same contract as encode_samples."""
    return encode_samples(tokenizer, [sample], add_instruction=add_instruction, max_length=max_length)[0]


def pad_batch(tokenizer, samples: Sequence[EncodedSample]) -> EncodedBatch:
    """Right-pad unpadded training features to this batch's longest sequence."""
    if not samples:
        raise ValueError("Cannot pad an empty batch")
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer must define pad_token_id")
    longest = max(len(row["input_ids"]) for row in samples)
    batch: EncodedBatch = {"input_ids": [], "labels": [], "attention_mask": []}
    for row in samples:
        n = len(row["input_ids"])
        if not n or n != len(row["labels"]) or row["attention_mask"] != [1] * n:
            raise ValueError("Expected aligned, unpadded training features")
        count = longest - n
        batch["input_ids"].append(row["input_ids"] + [tokenizer.pad_token_id] * count)
        batch["labels"].append(row["labels"] + [_IGNORE] * count)
        batch["attention_mask"].append(row["attention_mask"] + [0] * count)
    return batch


def encode_prompt(tokenizer, question: str, *, add_instruction: bool = False) -> dict[str, list[int]]:
    """Build generation inputs from the user question with the original tokenizer template."""
    messages = [{"role": "user", "content": build_prompt(question, add_instruction=add_instruction)}]
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=True, enable_thinking=False, add_generation_prompt=True,
        padding=False, truncation=False,
    )
    return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}


def token_counts(features: EncodedSample | EncodedBatch) -> dict[str, int]:
    """Count tokens for an encoded example or collated batch (one supervised EOS per row)."""
    labels, attention = features["labels"], features["attention_mask"]
    if labels and isinstance(labels[0], list):
        rows = zip(labels, attention, strict=True)
    else:
        rows = [(labels, attention)]
    sequence = supervised = padding = examples = 0
    for row_labels, row_attention in rows:
        row_supervised = 0
        for label, visible in zip(row_labels, row_attention, strict=True):
            if visible == 0:
                if label != _IGNORE:
                    raise ValueError("Padding must have label -100")
                padding += 1
            elif visible == 1:
                sequence += 1
                row_supervised += label != _IGNORE
            else:
                raise ValueError("Attention mask must be binary")
        if not row_supervised:
            raise ValueError("Expected a supervised assistant EOS in each encoded row")
        supervised += row_supervised
        examples += 1
    return {"sequence_tokens": sequence, "solution_tokens": supervised - examples,
            "supervised_tokens": supervised, "padding_tokens": padding, "positions": sequence + padding}
