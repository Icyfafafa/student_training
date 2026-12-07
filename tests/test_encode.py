import ast
import copy
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from student.data import load_samples
from student.encode import (
    build_prompt, encode_prompt, encode_sample, encode_samples, load_tokenizer, pad_batch, token_counts,
)


ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ("mathOnly", "principle", "mistake", "human")
QUESTION_ID = "train/counting_and_probability/446"
SECOND_ID = "train/counting_and_probability/354"


def baseline_instruction():
    tree = ast.parse((ROOT / "baseline.py").read_text(encoding="utf-8"))
    return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "INSTRUCTION" for t in node.targets))


def original_render(tokenizer, messages, *, generation=False):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, enable_thinking=False, add_generation_prompt=generation,
    )


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


class EncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = os.environ.get("STUDENT_TOKENIZER_DIR")
        if not directory:
            raise unittest.SkipTest("Set STUDENT_TOKENIZER_DIR to the pinned local tokenizer snapshot")
        cls.tokenizer = load_tokenizer(directory, local_files_only=True)
        cls.samples = {name: load_samples(name) for name in STRATEGIES}
        cls.instruction = baseline_instruction()
        by_id = {r["id"]: r for r in cls.samples["principle"]}
        cls.example = by_id[QUESTION_ID]
        cls.second = by_id[SECOND_ID]

    def test_full_train_ready_matches_independent_offset_oracle_for_a_and_b(self):
        # The original Qwen template plus character offsets is independent of TRL's mask.
        tok = self.tokenizer
        ids = [r["id"] for r in self.samples["principle"]]
        self.assertTrue(ids)
        for strategy, samples in self.samples.items():
            self.assertEqual([s["id"] for s in samples], ids)
            for add_instruction in (False, True):
                for i in range(0, len(samples), 64):
                    batch = samples[i:i + 64]
                    before = copy.deepcopy(batch)
                    encoded = encode_samples(tok, batch, add_instruction=add_instruction)
                    self.assertEqual(batch, before)
                    texts, prefixes, answer_ends = [], [], []
                    for sample in batch:
                        user, assistant = sample["messages"]
                        if add_instruction:
                            user = {**user, "content": f"{user['content']}\n\n{self.instruction}"}
                        prefix = original_render(tok, [user], generation=True)
                        empty = original_render(tok, [user, {"role": "assistant", "content": ""}])
                        self.assertTrue(empty.startswith(prefix))
                        original = original_render(tok, [user, assistant])
                        self.assertEqual(original, prefix + assistant["content"] + empty[len(prefix):])
                        texts.append(original)
                        prefixes.append(len(prefix))
                        answer_ends.append(len(prefix) + len(assistant["content"]))
                    original = tok(texts, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
                    for sample, row, expected_ids, offsets, start, stop in zip(
                        batch, encoded, original["input_ids"], original["offset_mapping"], prefixes, answer_ends,
                        strict=True,
                    ):
                        context = f"{strategy}, instruction={add_instruction}, {sample['id']}"
                        self.assertEqual(row["input_ids"], expected_ids, context)
                        touched = [j for j, (a, b) in enumerate(offsets) if a < stop and b > start]
                        self.assertTrue(touched, context)
                        self.assertTrue(all(start <= offsets[j][0] < offsets[j][1] <= stop for j in touched), context)
                        eos = touched[-1] + 1
                        self.assertEqual(expected_ids[eos], tok.eos_token_id, context)
                        expected_labels = [-100] * len(expected_ids)
                        for j in [*touched, eos]:
                            expected_labels[j] = expected_ids[j]
                        self.assertEqual(row["labels"], expected_labels, context)
                        self.assertEqual(row["attention_mask"], [1] * len(expected_ids), context)
                        supervised = [t for t in row["labels"] if t != -100]
                        self.assertEqual(decode(tok, supervised), sample["messages"][1]["content"] + tok.eos_token,
                                         context)

    def test_single_and_generation_prompts_match_original_and_baseline(self):
        tok = self.tokenizer
        question, answer = [m["content"] for m in self.example["messages"]]
        self.assertEqual(build_prompt(question), question)
        self.assertEqual(build_prompt(question, add_instruction=True), f"{question}\n\n{self.instruction}")
        for add_instruction in (False, True):
            result = encode_prompt(tok, question, add_instruction=add_instruction)
            text = f"{question}\n\n{self.instruction}" if add_instruction else question
            expected = original_render(tok, [{"role": "user", "content": text}], generation=True)
            self.assertEqual(decode(tok, result["input_ids"]), expected)
            self.assertEqual(result["attention_mask"], [1] * len(result["input_ids"]))
            self.assertNotIn(answer, expected)
            training = encode_sample(tok, self.example, add_instruction=add_instruction)
            prefix = result["input_ids"]
            self.assertEqual(training["input_ids"][:len(prefix)], prefix)
            self.assertEqual(training["labels"][:len(prefix)], [-100] * len(prefix))
        self.assertEqual(set(result), {"input_ids", "attention_mask"})

    def test_dynamic_right_padding_and_counts(self):
        tok = self.tokenizer
        rows = encode_samples(tok, [self.example, self.second])
        lengths = [len(row["input_ids"]) for row in rows]
        self.assertNotEqual(*lengths)
        batch = pad_batch(tok, rows)
        for i, n in enumerate(lengths):
            extra = max(lengths) - n
            self.assertEqual(batch["input_ids"][i], rows[i]["input_ids"] + [tok.pad_token_id] * extra)
            self.assertEqual(batch["attention_mask"][i], [1] * n + [0] * extra)
            self.assertEqual(batch["labels"][i], rows[i]["labels"] + [-100] * extra)
        counts = token_counts(batch)
        self.assertEqual(counts["sequence_tokens"], sum(lengths))
        self.assertEqual(counts["padding_tokens"], max(lengths) - min(lengths))
        self.assertEqual(counts["positions"], 2 * max(lengths))
        self.assertEqual(counts["supervised_tokens"] - counts["solution_tokens"], 2)
        self.assertEqual(token_counts(rows[0])["padding_tokens"], 0)

    def test_over_length_names_id_actual_length_and_limit(self):
        tok = self.tokenizer
        n = len(encode_sample(tok, self.example)["input_ids"])
        self.assertEqual(len(encode_sample(tok, self.example, max_length=n)["input_ids"]), n)
        with self.assertRaisesRegex(ValueError, rf"{QUESTION_ID}.*{n} exceeds max_length {n - 1}"):
            encode_sample(tok, self.example, max_length=n - 1)

    def test_bad_mask_is_rejected_and_eos_without_newline_is_kept(self):
        tok = self.tokenizer
        real = encode_sample(tok, self.example)
        ids = real["input_ids"][:-1]
        self.assertEqual(ids[-1], tok.eos_token_id)
        mask = [int(t != -100) for t in real["labels"][:-1]]
        for candidate, message in (
            ([0] * len(ids), "mask is empty"),
            (mask[:-1], "inconsistent unpadded encoding lengths"),
            ([1] * len(ids), "does not select exactly"),
            (mask[:-1] + [0], "through the assistant EOS"),
        ):
            with self.subTest(message=message), patch.object(tok, "apply_chat_template", return_value={
                "input_ids": [ids], "attention_mask": [[1] * len(ids)], "assistant_masks": [candidate],
            }):
                with self.assertRaisesRegex(ValueError, message):
                    encode_sample(tok, self.example)
        with patch.object(tok, "apply_chat_template", return_value={
            "input_ids": [ids], "attention_mask": [[1] * len(ids)], "assistant_masks": [mask],
        }):
            actual = encode_sample(tok, self.example)
        self.assertEqual(actual["labels"], real["labels"][:-1])
        self.assertEqual(actual["labels"][-1], tok.eos_token_id)
