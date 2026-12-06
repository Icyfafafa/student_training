"""Run the Qwen3 tokenizer investigation and print the observations as JSON."""

import argparse
import ast
import hashlib
import importlib.metadata
import json
import math
import sys
from collections import Counter
from itertools import islice
from pathlib import Path
from statistics import mean, median

from transformers import AutoTokenizer
from transformers.utils.chat_template_utils import render_jinja_template


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from student.data import load_samples


STRATEGIES = ("mathOnly", "principle", "mistake", "human")
PREFERRED_ID = "train/counting_and_probability/446"
THRESHOLDS = (512, 1024, 2048, 4096)


def render(tokenizer, messages, generation=False, thinking=False):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generation, enable_thinking=thinking
    )


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def token_rows(tokenizer, ids, positions, labels=None, attention=None):
    rows = []
    for i in positions:
        row = [i, tokenizer.convert_ids_to_tokens(ids[i]), ids[i]]
        if labels is not None:
            row.extend((labels[i], attention[i]))
        rows.append(row)
    return rows


def analyze_boundaries(tokenizer, messages, text, ids, offsets):
    prefix = render(tokenizer, messages[:1], generation=True)
    empty = render(tokenizer, [messages[0], {"role": "assistant", "content": ""}])
    if not empty.startswith(prefix):
        raise ValueError("The empty assistant turn does not match the generation prefix")
    suffix = empty[len(prefix):]
    if not text.startswith(prefix) or not text.endswith(suffix):
        raise ValueError("The rendered conversation has an unexpected assistant boundary")
    start, end = len(prefix), len(text) - len(suffix)
    overlaps = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
    if not overlaps:
        raise ValueError("The assistant text did not contain any tokens")
    crossing = [i for i in overlaps if offsets[i][0] < start or offsets[i][1] > end]
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    prefix_matches = ids[:len(prefix_ids)] == prefix_ids
    answer = messages[-1]["content"]
    return {
        "start": overlaps[0],
        "stop": overlaps[-1] + 1,
        "crossing": crossing,
        "prefix_matches": prefix_matches,
        "prefix_boundary_matches": prefix_matches and len(prefix_ids) == overlaps[0],
        "prefix_tokens": len(prefix_ids),
        "original_preserved": text[start:end] == answer,
        "decoded_body_matches": decode(tokenizer, ids[overlaps[0]:overlaps[-1] + 1]) == answer,
        "text_offsets": [start, end],
    }


def summarize(lengths):
    ordered = sorted(lengths)

    def percentile(p):
        rank = (len(ordered) - 1) * p
        a, b = math.floor(rank), math.ceil(rank)
        return ordered[a] + (ordered[b] - ordered[a]) * (rank - a)

    return [len(ordered), sum(ordered), ordered[0], mean(ordered), median(ordered),
            *(percentile(p) for p in (0.9, 0.95, 0.99)), ordered[-1]]


def make_labels(tokenizer, ids, boundary):
    start, stop = boundary["start"], boundary["stop"]
    if boundary["crossing"] or not boundary["decoded_body_matches"]:
        raise ValueError("The demo solution does not align exactly to token boundaries")
    if ids[stop] != tokenizer.eos_token_id:
        raise ValueError("The expected assistant EOS is missing")
    # Candidate: predict the assistant body and its EOS, using the header as context.
    return [-100] * start + ids[start:stop + 1] + [-100] * (len(ids) - stop - 1)


def baseline_instruction():
    tree = ast.parse((ROOT / "baseline.py").read_text(encoding="utf-8"))
    return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "INSTRUCTION" for target in node.targets))


def investigate(tokenizer):
    data = {strategy: load_samples(strategy) for strategy in STRATEGIES}
    shared_ids = [row["id"] for row in data["principle"]]
    assert shared_ids and all([row["id"] for row in rows] == shared_ids for rows in data.values())
    idx = shared_ids.index(PREFERRED_ID) if PREFERRED_ID in shared_ids else 0
    selected = {strategy: rows[idx]["messages"] for strategy, rows in data.items()}
    assert len({m[0]["content"] for m in selected.values()}) == 1
    messages = selected["principle"]
    result = {"id": shared_ids[idx], "messages": messages, "variants": {}, "counts": {}, "stats": {}}
    for name, turns in (("complete", messages), ("user_only", messages[:1])):
        result["variants"][name] = {
            f"{int(gen)}{int(think)}": render(tokenizer, turns, gen, think)
            for gen in (False, True) for think in (False, True)
        }

    # Compare direct templated tokenization to one pass over the exact rendered string.
    text = result["variants"]["complete"]["00"]
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, enable_thinking=False
    ) == ids
    mask_result = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
        add_generation_prompt=False, enable_thinking=False,
    )
    assert mask_result["input_ids"] == ids
    native_mask = mask_result["assistant_masks"]
    result["native_mask"] = {"length": len(native_mask), "counts": dict(Counter(native_mask))}
    assert len(native_mask) == len(ids)

    first = last = None
    for strategy, rows in data.items():
        rendered = [render(tokenizer, row["messages"]) for row in rows]
        encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True,
                            padding=False, truncation=False, verbose=False)
        isolated = tokenizer([row["messages"][1]["content"] for row in rows], add_special_tokens=False,
                             padding=False, truncation=False, verbose=False)["input_ids"]
        full_lengths = list(map(len, encoded["input_ids"]))
        boundary_counts = Counter()
        for i, row in enumerate(rows):
            item_ids = encoded["input_ids"][i]
            boundary = analyze_boundaries(tokenizer, row["messages"], rendered[i], item_ids,
                                          encoded["offset_mapping"][i])
            for metric in ("prefix_matches", "prefix_boundary_matches", "original_preserved", "decoded_body_matches"):
                boundary_counts[metric] += bool(boundary[metric])
            boundary_counts["crossing_rows"] += bool(boundary["crossing"])
            answer_ids = item_ids[boundary["start"]:boundary["stop"]]
            boundary_counts["isolated_body_ids_match"] += isolated[i] == answer_ids
            if i == idx:
                question_tokens = len(tokenizer.encode(row["messages"][0]["content"], add_special_tokens=False))
                answer_count = boundary["stop"] - boundary["start"]
                result["counts"][strategy] = [question_tokens, len(isolated[i]), len(item_ids), answer_count,
                                               len(item_ids) - question_tokens - len(isolated[i]), len(item_ids) - answer_count]
                if strategy == "principle":
                    first = (row["id"], item_ids, boundary)
            elif strategy == "principle" and (last is None or row["id"] == "train/counting_and_probability/354"):
                if len(item_ids) != len(ids) and boundary["decoded_body_matches"] and not boundary["crossing"]:
                    last = (row["id"], item_ids, boundary)

        result["stats"][strategy] = {
            "solution": summarize(list(map(len, isolated))), "full": summarize(full_lengths),
            "exceeds": {n: sum(length > n for length in full_lengths) for n in THRESHOLDS},
            "boundaries": dict(boundary_counts),
        }

    assert first is not None and last is not None
    _, full_ids, boundary = first
    start, stop = boundary["start"], boundary["stop"]
    labels = make_labels(tokenizer, full_ids, boundary)
    attention = [1] * len(full_ids)
    assert decode(tokenizer, full_ids[start:stop]) == messages[-1]["content"]
    result["sequence"] = {
        "lengths": [len(full_ids), len(labels), len(attention)], "boundary": boundary,
        "decoded": decode(tokenizer, full_ids),
        "decoded_equal": decode(tokenizer, full_ids) == text,
        "raw_question_prefix_matches": full_ids[:result["counts"]["principle"][0]] == tokenizer.encode(
            messages[0]["content"], add_special_tokens=False),
        "supervised_decoded": decode(tokenizer, [label for label in labels if label != -100]),
        "first": token_rows(tokenizer, full_ids, range(min(30, len(full_ids)))),
        "last": token_rows(tokenizer, full_ids, range(max(0, len(full_ids) - 20), len(full_ids))),
        "user_boundary": token_rows(tokenizer, full_ids, range(max(0, start - 13), min(len(full_ids), start + 5)), labels, attention),
        "answer_end": token_rows(tokenizer, full_ids, range(stop - 7, len(full_ids)), labels, attention),
    }

    assert tokenizer.padding_side == "right"
    batch = tokenizer.pad([{"input_ids": item[1]} for item in (first, last)], padding=True,
                          return_attention_mask=True)
    result["padding"] = []
    for i, (question_id, item_ids, item_boundary) in enumerate((first, last)):
        ids_pad, attn = batch["input_ids"][i], batch["attention_mask"][i]
        pad_count = len(ids_pad) - len(item_ids)
        labels_pad = make_labels(tokenizer, item_ids, item_boundary) + [-100] * pad_count
        assert ids_pad[:len(item_ids)] == item_ids
        assert ids_pad[len(item_ids):] == [tokenizer.pad_token_id] * pad_count
        assert attn == [1] * len(item_ids) + [0] * pad_count
        assert all(label == -100 for label, mask in zip(labels_pad, attn) if not mask)
        result["padding"].append({"id": question_id, "original": len(item_ids), "padded": len(ids_pad),
                                  "pad_count": pad_count,
                                  "tail": token_rows(tokenizer, ids_pad, range(len(item_ids) - 3,
                                            min(len(ids_pad), len(item_ids) + 3)), labels_pad, attn)})

    instruction = baseline_instruction()
    baseline = [{"role": "user", "content": f"{messages[0]['content']}\n\n{instruction}"}]
    result["baseline"] = render(tokenizer, baseline, generation=True, thinking=False)
    return result


def native_mask(tokenizer, messages, template, padding=False):
    return tokenizer.apply_chat_template(
        messages, chat_template=template, tokenize=True, return_dict=True,
        return_assistant_tokens_mask=True, enable_thinking=False,
        add_generation_prompt=False, padding=padding, truncation=False,
    )


def check_mask_support(tokenizer, messages):
    minimal = (
        "{{ '<|im_start|>user\\n' + messages[0].content + eos_token + '\\n<|im_start|>assistant\\n' }}"
        "{% generation %}{{ messages[1].content + eos_token }}{% endgeneration %}"
    )
    checks = {}
    for name, turns, template in (
        ("original", messages, tokenizer.chat_template),
        ("minimal", [{"role": "user", "content": "Ping"}, {"role": "assistant", "content": "Pong"}], minimal),
    ):
        _, spans = render_jinja_template(
            conversations=[turns], chat_template=template, return_assistant_tokens_mask=True,
            enable_thinking=False, add_generation_prompt=False, **tokenizer.special_tokens_map,
        )
        encoded = native_mask(tokenizer, turns, template)
        mask = encoded["assistant_masks"]
        supervised = decode(tokenizer, [i for i, use in zip(encoded["input_ids"], mask, strict=True) if use])
        checks[name] = {"spans": spans[0], "length": len(mask), "ones": sum(mask), "supervised": supervised}
    assert checks["original"]["spans"] == [] and checks["original"]["ones"] == 0
    assert checks["minimal"]["spans"] and checks["minimal"]["supervised"] == "Pong" + tokenizer.eos_token
    return checks


def compare_templates(tokenizer, rows, config, templates, details=False):
    instruction = baseline_instruction()
    messages = [row["messages"] for row in rows]
    if config == "B":
        messages = [[{**m[0], "content": f"{m[0]['content']}\n\n{instruction}"}, m[1]] for m in messages]
    original_text = [render(tokenizer, m) for m in messages]
    original = tokenizer(original_text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    original_prefixes = [render(tokenizer, m[:1], generation=True) for m in messages]
    oracle = [analyze_boundaries(tokenizer, m, text, ids, offsets) for m, text, ids, offsets in zip(
        messages, original_text, original["input_ids"], original["offset_mapping"], strict=True)]
    custom = [make_labels(tokenizer, ids, b) for ids, b in zip(original["input_ids"], oracle, strict=True)]
    results = {}
    for name, template in templates.items():
        encoded = native_mask(tokenizer, messages, template)
        rendered = tokenizer.apply_chat_template(messages, chat_template=template, tokenize=False,
                                                 add_generation_prompt=False, enable_thinking=False)
        inference = tokenizer.apply_chat_template([m[:1] for m in messages], chat_template=template, tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        counts = Counter()
        examples = []
        for i, (ids, mask) in enumerate(zip(encoded["input_ids"], encoded["assistant_masks"], strict=True)):
            assert len(ids) == len(mask) == len(encoded["attention_mask"][i])
            raw_labels = [t if use else -100 for t, use in zip(ids, mask, strict=True)]
            normalized = raw_labels.copy()
            trailing_newline = ids[-2] == tokenizer.eos_token_id and decode(tokenizer, ids[-1:]) == "\n"
            if trailing_newline:
                normalized[-1] = -100
            flags = {
                "render_equal": rendered[i] == original_text[i],
                "ids_equal": ids == original["input_ids"][i],
                "inference_equal": inference[i] == original_prefixes[i],
                "raw_labels_equal": raw_labels == custom[i],
                "normalized_equal": normalized == custom[i],
                "only_trailing_newline": trailing_newline and bool(mask[-1]) and normalized == custom[i],
            }
            counts.update(key for key, value in flags.items() if value)
            if details or not all(flags[k] for k in ("ids_equal", "normalized_equal", "only_trailing_newline")):
                start, stop = oracle[i]["start"], oracle[i]["stop"]
                raw_positions = [j for j, bit in enumerate(mask) if bit]
                diff = [j for j, (a, b) in enumerate(zip(raw_labels, custom[i])) if a != b]
                decoded = decode(tokenizer, [t for t in normalized if t != -100])
                examples.append({"id": rows[i]["id"], "tokens": len(ids), "body": [start, stop],
                                 "raw_mask_span": [min(raw_positions), max(raw_positions)] if raw_positions else [],
                                 "raw_mask_count": len(raw_positions), "diff": diff,
                                 "diff_token_ids": [ids[j] for j in diff],
                                 "body_and_eos_decode_equal": decoded == messages[i][1]["content"] + tokenizer.eos_token,
                                 "supervised_suffix": decoded[-45:], "inference_tokens": len(tokenizer.encode(
                                     inference[i], add_special_tokens=False)), **flags})
        results[name] = {"compared": len(rows), "counts": dict(counts), "examples": examples}
        if details:
            padded = native_mask(tokenizer, messages, template, padding=True)
            pad_counts = []
            for i, (ids, mask, attention) in enumerate(zip(padded["input_ids"], padded["assistant_masks"],
                                                           padded["attention_mask"], strict=True)):
                original_len = len(encoded["input_ids"][i])
                assert ids[:original_len] == encoded["input_ids"][i] and mask[:original_len] == encoded["assistant_masks"][i]
                assert all(attention[:original_len]) and not any(attention[original_len:])
                assert not any(mask[original_len:]) and all(t == tokenizer.pad_token_id for t in ids[original_len:])
                pad_counts.append(len(ids) - original_len)
            results[name]["padding"] = pad_counts
    return results


def verify_official_templates(tokenizer, tokenizer_dir, template_dir):
    names = ("qwen3", "qwen3_v2")
    templates = {name: (template_dir / f"{name}_training.jinja").read_text(encoding="utf-8") for name in names}
    official_config = (template_dir / "official_tokenizer_config.json").read_bytes()
    assert official_config == (tokenizer_dir / "tokenizer_config.json").read_bytes()
    assert json.loads(official_config)["chat_template"] == tokenizer.chat_template
    originals = {name: (template_dir / f"{name}.jinja").read_text(encoding="utf-8") for name in names}
    rows = {strategy: load_samples(strategy) for strategy in STRATEGIES}
    ids = [r["id"] for r in rows["principle"]]
    assert all([r["id"] for r in group] == ids for group in rows.values())
    first = next(r for r in rows["principle"] if r["id"] == PREFERRED_ID)
    pilot = [first, next(r for r in rows["principle"] if r["id"] == "train/counting_and_probability/354")]
    result = {"template_sha256": {n: hashlib.sha256(t.encode()).hexdigest() for n, t in templates.items()},
              "original_template_matches": {n: [tokenizer.chat_template == t, tokenizer.chat_template.strip() == t.strip()]
                                            for n, t in originals.items()},
              "official_config_equal": True,
              "has_generation_markers": {n: ["{% generation %}" in t or "{%- generation %}" in t,
                                              "{% endgeneration %}" in t or "{%- endgeneration %}" in t]
                                         for n, t in {"original": tokenizer.chat_template, **templates}.items()},
              "mask_support": check_mask_support(tokenizer, first["messages"]),
              "pilot": {c: compare_templates(tokenizer, pilot, c, templates, details=True) for c in ("A", "B")},
              "all": {}}
    for group in result["pilot"].values():
        for check in group.values():
            assert all(check["counts"].get(key) == len(pilot) for key in
                       ("render_equal", "ids_equal", "normalized_equal", "inference_equal")), check
    for config in ("A", "B"):
        result["all"][config] = {}
        for strategy, group in rows.items():
            counts = {n: Counter() for n in names}
            exceptions = {n: [] for n in names}
            batches = iter(group)
            while batch := list(islice(batches, 64)):
                for n, check in compare_templates(tokenizer, batch, config, templates).items():
                    counts[n].update(check["counts"])
                    exceptions[n].extend(check["examples"])
            result["all"][config][strategy] = {n: {"compared": len(group), **counts[n], "examples": exceptions[n]}
                                                for n in names}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_dir", type=Path, help="local tokenizer-only Qwen3 snapshot")
    parser.add_argument("--official-template-dir", type=Path, help="run the official mask verification instead")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True, use_fast=True)
    assert tokenizer.is_fast
    result = (verify_official_templates(tokenizer, args.tokenizer_dir, args.official_template_dir)
              if args.official_template_dir else investigate(tokenizer))
    result["env"] = {name: importlib.metadata.version(name) for name in ("transformers", "tokenizers", "jinja2", "huggingface-hub")}
    result["python"] = sys.version.split()[0]
    result["tokenizer"] = {"class": type(tokenizer).__name__, "bos": tokenizer.bos_token, "pad": tokenizer.pad_token,
                           "eos": tokenizer.eos_token, "max_length": tokenizer.model_max_length,
                           "padding_side": tokenizer.padding_side,
                           "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()}
    result["tokens"] = {}
    for token in (tokenizer.pad_token, tokenizer.eos_token, "<|im_start|>", "<think>", "</think>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        result["tokens"][token] = [token_id, tokenizer.added_tokens_decoder[token_id].special]
    result["config"] = {}
    for name in ("config.json", "generation_config.json"):
        config = json.loads((args.tokenizer_dir / name).read_text(encoding="utf-8"))
        result["config"][name] = {k: config[k] for k in ("model_type", "architectures", "torch_dtype", "dtype",
                                  "max_position_embeddings", "bos_token_id", "eos_token_id", "pad_token_id") if k in config}
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
