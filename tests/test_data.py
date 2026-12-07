import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from student import data


ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ("mathOnly", "principle", "mistake", "human")
REAL_ID = "train/counting_and_probability/446"


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ready = read_jsonl(ROOT / "splits/train_ready.jsonl")
        cls.samples = {strategy: data.load_samples(strategy) for strategy in STRATEGIES}

    def test_all_strategies_follow_split_order(self):
        expected_ids = [row["id"] for row in self.ready]
        for strategy, rows in self.samples.items():
            with self.subTest(strategy=strategy):
                self.assertEqual([row["id"] for row in rows], expected_ids)

    def test_same_real_question_uses_the_original_solution_from_each_source(self):
        question = next(row["question"] for row in self.ready if row["id"] == REAL_ID)
        expected_solutions = []
        for strategy, rows in self.samples.items():
            filename, field = ("solutions.jsonl", "official_solution") if strategy == "human" else (
                f"{strategy}.jsonl", "solution"
            )
            original = next(
                row for row in read_jsonl(ROOT / "teacher_outputs" / filename) if row["id"] == REAL_ID
            )
            expected_solutions.append(original[field])
            with self.subTest(strategy=strategy):
                self.assertEqual(next(row for row in rows if row["id"] == REAL_ID), {
                    "id": REAL_ID,
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": original[field]},
                    ],
                })
        self.assertEqual(len(set(expected_solutions)), len(STRATEGIES))

    def test_requested_ids_follow_caller_order_in_an_existing_split(self):
        ids = [self.ready[-1]["id"], self.ready[0]["id"]]
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                rows = data.load_samples(strategy, split="train_pool", question_ids=ids)
                self.assertEqual([row["id"] for row in rows], ids)


class DataValidationTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.enterContext(patch.object(data, "_ROOT", self.root))
        (self.root / "splits").mkdir()
        (self.root / "teacher_outputs").mkdir()
        self.question = {
            "id": "train/algebra/1", "question": "A question\n", "subject": "algebra",
            "level": "Level 4", "gold": "4",
        }
        self.answer = {**self.question, "format": "mathOnly", "correct": True, "solution": " A solution.\n"}
        self.write_jsonl("splits/train_ready.jsonl", self.question)
        self.write_jsonl("teacher_outputs/mathOnly.jsonl", self.answer)

    def write_jsonl(self, path, *rows):
        (self.root / path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_invalid_strategy_and_split_name(self):
        with self.assertRaisesRegex(ValueError, "Unknown strategy.*workedSolution"):
            data.load_samples("workedSolution")
        with self.assertRaisesRegex(ValueError, "Invalid split"):
            data.load_samples("mathOnly", split="../train_ready")

    def test_duplicate_id_in_each_input_file(self):
        for path, row in (("splits/train_ready.jsonl", self.question),
                          ("teacher_outputs/mathOnly.jsonl", self.answer)):
            with self.subTest(path=path):
                self.write_jsonl(path, row, row)
                with self.assertRaisesRegex(ValueError, "duplicate ID.*first seen"):
                    data.load_samples("mathOnly")
                self.write_jsonl(path, row)

    def test_duplicate_and_unknown_requested_ids(self):
        question_id = self.question["id"]
        with self.assertRaisesRegex(ValueError, "question_ids contains duplicate ID"):
            data.load_samples("mathOnly", question_ids=[question_id, question_id])
        with self.assertRaisesRegex(ValueError, "ID 'absent' is missing"):
            data.load_samples("mathOnly", question_ids=["absent"])

    def test_missing_source_record_and_missing_id_field(self):
        self.write_jsonl("teacher_outputs/mathOnly.jsonl")
        with self.assertRaisesRegex(ValueError, "missing solution for ID 'train/algebra/1'"):
            data.load_samples("mathOnly")
        self.write_jsonl("teacher_outputs/mathOnly.jsonl", {"solution": "No ID"})
        with self.assertRaisesRegex(ValueError, "'id' must be a non-empty string"):
            data.load_samples("mathOnly")

    def test_whitespace_solution_and_non_boolean_correct_are_invalid(self):
        for patch_fields, message in [
            ({"solution": " \n"}, "'solution' must be a non-empty string"),
            ({"correct": 1}, "correct=true"),
            ({"correct": False}, "correct=true"),
        ]:
            with self.subTest(patch_fields=patch_fields):
                self.write_jsonl("teacher_outputs/mathOnly.jsonl", {**self.answer, **patch_fields})
                with self.assertRaisesRegex(ValueError, message):
                    data.load_samples("mathOnly")
        self.write_jsonl("teacher_outputs/solutions.jsonl", {"id": self.question["id"], "official_solution": ""})
        with self.assertRaisesRegex(ValueError, "'official_solution' must be a non-empty string"):
            data.load_samples("human")

    def test_teacher_metadata_and_format_must_match(self):
        for field, value in (("question", "Different question"), ("subject", "geometry"),
                             ("level", "Level 3"), ("gold", "9"), ("format", "principle")):
            with self.subTest(field=field):
                self.write_jsonl("teacher_outputs/mathOnly.jsonl", {**self.answer, field: value})
                with self.assertRaisesRegex(ValueError, field):
                    data.load_samples("mathOnly")

    def test_invalid_json_reports_file_and_line(self):
        (self.root / "splits/train_ready.jsonl").write_text("{invalid\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"train_ready\.jsonl:1: invalid JSON"):
            data.load_samples("mathOnly")

    def test_preserves_text_and_accepts_regraded_rows(self):
        self.write_jsonl("teacher_outputs/mathOnly.jsonl", {**self.answer, "regraded": True})
        sample, = data.load_samples("mathOnly")
        self.assertEqual(sample["messages"], [
            {"role": "user", "content": self.question["question"]},
            {"role": "assistant", "content": self.answer["solution"]},
        ])
