import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

from controller_student import FORMATS, load_examples, read_jsonl
from student.fixed_run import ROOT, formal_config, next_round, round_plan, run
from tools.formal_training.launch import POLICIES, training_command


class FormalTrainingTests(unittest.TestCase):
    def test_shared_schedule_matches_existing_selection_and_all_fixed_policies(self):
        _, contract = formal_config(ROOT / "student/controller-final.json")
        examples = load_examples()
        subjects = sorted({row["subject"] for row in read_jsonl("splits/reward.jsonl")})
        plans = [round_plan(examples[fmt], subjects, contract) for fmt in FORMATS]
        self.assertEqual(plans[0], plans[1])
        self.assertEqual(plans[0], plans[2])
        self.assertEqual(len(plans[0]), 180)
        for turn, row in enumerate(plans[0]):
            subject = subjects[turn % len(subjects)]
            ids = sorted(qid for qid, example in examples["mathOnly"].items() if example["subject"] == subject)
            legacy = random.Random(f"0/{subject}/{turn // len(subjects)}").sample(ids, 25)
            self.assertEqual(row["question_ids"], legacy)

    def test_fixed_plan_resolves_inputs_without_gpu(self):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            status = run(ROOT / "student/controller-final.json", "principle", None, 180, 25, float("inf"),
                         plan_only=True)
        self.assertEqual(status, 0)
        self.assertEqual(sum(len(row["question_ids"]) for row in json.loads(stdout.getvalue())["round_plan"]), 4500)

    def test_round_checkpoint_resume(self):
        def state(round_id, used, done, *, finished=False, total=None):
            progress = SimpleNamespace(questions=round_id * 25 + used if total is None else total)
            round_state = SimpleNamespace(id=str(round_id), stop_reason="done" if done else None,
                                          progress=SimpleNamespace(questions=used))
            return SimpleNamespace(round=round_state, progress=progress, finished=finished)

        self.assertEqual(next_round(None, 180, 25), 0)
        self.assertEqual(next_round(state(3, 25, True), 180, 25), 4)
        self.assertEqual(next_round(state(3, 9, False), 180, 25), 3)
        self.assertEqual(next_round(state(179, 25, True, finished=True), 180, 25), 180)
        with self.assertRaisesRegex(ValueError, "question counts"):
            next_round(state(3, 9, True), 180, 25)

    def test_launcher_dispatches_independent_training_and_pins_parameters(self):
        template = json.loads((ROOT / "student/controller-final.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for task in POLICIES:
                argv = training_command(sys.executable, ROOT, work / "model", work, task, task, "float16")
                self.assertEqual(argv[argv.index("--n") + 1], "25")
                self.assertEqual(argv[argv.index("--rounds") + 1], "180")
                self.assertIn("controller.py" if task == "Controller" else "student.fixed_run", argv)
                generated = json.loads((work / "configs" / f"{task}.json").read_text(encoding="utf-8"))
                self.assertEqual(generated, {**template, "model_dir": str(work / "model"), "dtype": "float16"})
