import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_model
from student.model import LoRAConfig, create_student
from student.rounds import (
    Budget, CheckpointPolicy, TrainingSample, finish_training, prepare_round, restore_round, train_round,
)
from student.train import create_optimizer, seed_run


def example(index, supervised=2, strategy="principle"):
    ids = [1, 6 + index, *[10 + index] * (supervised - 1), 2]
    return TrainingSample(str(index), strategy, {
        "input_ids": ids, "labels": [-100, -100, *ids[2:]], "attention_mask": [1] * len(ids),
    })


class TrainingRoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_model.TinyModelTests.setUpClass()
        cls.addClassCleanup(test_model.TinyModelTests.doClassCleanups)
        cls.base = test_model.TinyModelTests.base
        cls.torch = test_model.TinyModelTests.torch
        cls.tokenizer = SimpleNamespace(pad_token_id=0)

    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def fresh(self, dropout=0):
        seed_run(42)
        student = create_student(self.base, LoRAConfig(dropout=dropout), seed=42)
        return student, create_optimizer(student, lr=3e-4)

    def events(self, output):
        return [json.loads(line) for line in (output / "steps.jsonl").read_text(encoding="utf-8").splitlines()]

    def assert_adapters_equal(self, left, right, *, exact=False):
        a, b = test_model.adapter_weights(left), test_model.adapter_weights(right)
        self.assertEqual(a.keys(), b.keys())
        for name in a:
            tolerance = {"rtol": 0, "atol": 0} if exact else {"rtol": 2e-5, "atol": 1e-7}
            self.torch.testing.assert_close(a[name], b[name], **tolerance)

    def test_effective_batch_token_weighting_and_incomplete_final_batch(self):
        samples = [example(0, 2), example(1, 5), example(2, 3)]
        student, opt = self.fresh()
        large, large_opt = self.fresh()
        a = train_round(student, opt, self.tokenizer, samples, self.directory / "accumulated", round_id="r",
                        micro_batch_size=1, accumulation=2)
        b = train_round(large, large_opt, self.tokenizer, samples, self.directory / "large", round_id="r",
                        micro_batch_size=2, accumulation=1)
        self.assert_adapters_equal(student, large)
        self.assertAlmostEqual(a.metrics["round"]["mean_loss"], b.metrics["round"]["mean_loss"], places=5)
        self.assertEqual((a.state.progress.steps, a.state.progress.questions, a.state.progress.supervised_tokens),
                         (2, 3, 10))
        self.assertEqual(b.state.progress.padding_tokens, 3)
        steps = [e for e in self.events(self.directory / "accumulated") if e["event"] == "step"]
        self.assertEqual([e["question_ids"] for e in steps], [["0", "1"], ["2"]])
        self.assertEqual([e["supervised_tokens"] for e in steps], [7, 3])
        self.assertEqual(steps[0]["learning_rates"], [3e-4])

    def test_strict_budgets_stop_before_an_indivisible_example(self):
        samples = [example(0, 2), example(1, 4), example(2, 3)]
        cases = [(Budget(steps=1), 2, "round_steps_limit"),
                 (Budget(questions=1), 1, "round_questions_limit"),
                 (Budget(sequence_tokens=9), 1, "round_sequence_tokens_limit"),
                 (Budget(supervised_tokens=5), 1, "round_supervised_tokens_limit"),
                 (Budget(sequence_tokens=3), 0, "round_sequence_tokens_limit"),
                 (Budget(questions=2, supervised_tokens=5), 1, "round_supervised_tokens_limit")]
        for i, (budget, expected, reason) in enumerate(cases):
            with self.subTest(budget=budget):
                model, opt = self.fresh()
                output = self.directory / str(i)
                result = train_round(model, opt, self.tokenizer, samples, output, round_id="r", budget=budget,
                                     micro_batch_size=2)
                self.assertEqual(result.state.progress.questions, expected)
                self.assertEqual(result.metrics["stop_reason"], reason)
                self.assertEqual(len(result.checkpoints), bool(expected))
                self.assertTrue(all(item["remaining"] is None or item["remaining"] >= 0
                                    for item in result.metrics["budgets"]["round"].values()))

    def test_crossed_thresholds_round_end_and_training_end_share_one_checkpoint(self):
        model, opt = self.fresh()
        result = train_round(model, opt, self.tokenizer, [example(0, 2), example(1, 5)], self.directory,
                             round_id="r", micro_batch_size=2, final_round=True,
                             checkpoints=CheckpointPolicy(steps=(1,), questions=(1, 2),
                                                          sequence_tokens=(5, 9), supervised_tokens=(6,)))
        self.assertEqual(len(result.checkpoints), 1)
        payload = json.loads((result.checkpoints[0] / "checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual([(t["metric"], t["target"], t["actual"], t["overshoot"]) for t in payload["triggers"]
                          if t["type"] == "threshold"],
                         [("steps", 1, 1, 0), ("questions", 1, 2, 1), ("questions", 2, 2, 0),
                          ("sequence_tokens", 5, 11, 6), ("sequence_tokens", 9, 11, 2), ("supervised_tokens", 6, 7, 1)])
        self.assertEqual([t["type"] for t in payload["triggers"][-2:]], ["round_end", "training_end"])
        self.assertTrue(result.state.finished)
        self.assertEqual(len(list(self.directory.glob("step-*"))), 1)

    def test_continuous_different_strategies_and_global_budget(self):
        model, opt = self.fresh()
        first = train_round(model, opt, self.tokenizer, [example(0)], self.directory,
                            round_id="first", total_budget=Budget(questions=2))
        restored, restored_opt, state = restore_round(first.checkpoints[0], self.base)
        before = list(opt.state.values())
        for original, saved in zip(before, restored_opt.state.values(), strict=True):
            for key in ("step", "exp_avg", "exp_avg_sq"):
                self.torch.testing.assert_close(original[key], saved[key], rtol=0, atol=0)
        second = train_round(restored, restored_opt, self.tokenizer, [example(0, strategy="mistake"), example(1)],
                             self.directory, round_id="second", state=state)
        self.assertEqual((second.state.round.progress.questions, second.state.round.progress.steps), (1, 1))
        self.assertEqual((second.state.progress.questions, second.state.progress.steps), (2, 2))
        self.assertEqual(second.metrics["stop_reason"], "global_questions_limit")
        self.assertTrue(all(value["step"].item() == 2 for value in restored_opt.state.values()))
        self.assertTrue(second.state.finished)
        steps = [e for e in self.events(self.directory) if e["event"] == "step"]
        self.assertEqual([(e["round_id"], e["step"], e["round_step"], e["strategies"]) for e in steps],
                         [("first", 1, 1, ["principle"]), ("second", 2, 1, ["mistake"])])

    def test_resume_checks_data_and_rolls_back_replayed_step_logs(self):
        samples = [example(i) for i in range(3)]
        policy = CheckpointPolicy(steps=(1,))
        control, control_opt = self.fresh(dropout=0.1)
        train_round(control, control_opt, self.tokenizer, samples, self.directory / "control",
                    round_id="active", checkpoints=policy)
        output = self.directory / "resumed"
        model, opt = self.fresh(dropout=0.1)
        partial = train_round(model, opt, self.tokenizer, samples, output, round_id="active", checkpoints=policy,
                              stop_requested=lambda: (output / "step-00000001").exists())
        self.assertEqual(partial.metrics["stop_reason"], "interrupted")
        with self.assertRaisesRegex(ValueError, "Base configuration"):
            restore_round(partial.checkpoints[0], replace(self.base, gradient_checkpointing=True))
        with (output / "steps.jsonl").open("ab") as file:
            file.write(b'{"event":"step","step":2}\n{"event":')
        resumed, resumed_opt, state = restore_round(partial.checkpoints[0], self.base)
        with self.assertRaisesRegex(ValueError, "original ordered samples"):
            train_round(resumed, resumed_opt, self.tokenizer, list(reversed(samples)), output,
                        round_id="active", state=state, checkpoints=policy)
        with self.assertRaisesRegex(ValueError, "active round"):
            train_round(resumed, resumed_opt, self.tokenizer, samples, output,
                        round_id="next", state=state, checkpoints=policy)
        corrupt_progress = replace(state.round.progress, supervised_tokens=1)
        corrupt_state = replace(state, round=replace(state.round, progress=corrupt_progress))
        with self.assertRaisesRegex(ValueError, "data prefix"):
            train_round(resumed, resumed_opt, self.tokenizer, samples, output,
                        round_id="active", state=corrupt_state, checkpoints=policy)
        result = train_round(resumed, resumed_opt, self.tokenizer, samples, output,
                             round_id="active", state=state, checkpoints=policy)
        self.assert_adapters_equal(resumed, control, exact=True)
        events = self.events(output)
        self.assertEqual([row["step"] for row in events if row["event"] == "step"], [1, 2, 3])
        self.assertEqual([row["discarded_uncommitted_events"] for row in events if row["event"] == "rollback"], [2])
        final = finish_training(resumed, resumed_opt, result.state, output)
        self.assertEqual(final.checkpoints, result.checkpoints)
        self.assertTrue(restore_round(final.checkpoints[0], self.base)[2].finished)
        with self.assertRaisesRegex(ValueError, "finalized"):
            train_round(resumed, resumed_opt, self.tokenizer, samples, output, round_id="next", state=result.state)

    def test_zero_update_final_round_reuses_the_last_real_checkpoint(self):
        model, opt = self.fresh()
        first = train_round(model, opt, self.tokenizer, [example(0)], self.directory, round_id="first")
        weights = first.checkpoints[0] / "adapter/adapter_model.safetensors"
        original = weights.read_bytes()
        last = train_round(model, opt, self.tokenizer, [example(1)], self.directory, round_id="final",
                           state=first.state, budget=Budget(questions=0), final_round=True)
        self.assertEqual(last.state.round.progress.steps, 0)
        self.assertEqual(last.checkpoints, first.checkpoints)
        self.assertEqual(weights.read_bytes(), original)
        self.assertTrue(restore_round(last.checkpoints[0], self.base)[2].finished)

    def test_mixed_assignments_preserve_order_with_reused_question_id(self):
        def load(strategy, question_ids):
            return [{"id": item} for item in question_ids]

        with (
            patch("student.rounds.load_samples", side_effect=load) as loader,
            patch("student.rounds.encode_samples", return_value=[example(0).features] * 3) as encode,
        ):
            values = prepare_round(self.tokenizer, assignments=[("b", "mathOnly"), ("b", "mistake"), ("a", "mathOnly")],
                                   add_instruction=True)
        self.assertEqual([(row.question_id, row.strategy) for row in values],
                         [("b", "mathOnly"), ("b", "mistake"), ("a", "mathOnly")])
        self.assertEqual(loader.call_args_list[0].kwargs["question_ids"], ["b", "a"])
        self.assertTrue(encode.call_args.kwargs["add_instruction"])
