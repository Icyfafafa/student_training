import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_model
from student.model import LoRAConfig, create_student
from student.rounds import TrainingSample, restore_round, train_round
from student.train import (
    PilotStepError, TrainConfig, _update_checkpoint, create_optimizer, restore_training, seed_run, train,
)


def sample(index, strategy="principle"):
    targets = [8 + index] * (1 + index % 2) + [2]
    ids = [1, 3, *targets]
    return TrainingSample(str(index), strategy, {
        "input_ids": ids, "labels": [-100, -100, *targets], "attention_mask": [1] * len(ids),
    })


class AmpTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = test_model.TinyModelTests
        fixture.setUpClass()
        cls.addClassCleanup(fixture.doClassCleanups)
        cls.torch = fixture.torch
        cls.base = fixture.base
        cls.tokenizer = SimpleNamespace(pad_token_id=0)

    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def fresh(self, dtype="float16", *, lr=3e-4, **options):
        if not self.torch.cuda.is_available():
            self.skipTest("CUDA is required")
        if dtype == "bfloat16" and not self.torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest("Native BF16 is required")
        seed_run(42)
        model = create_student(replace(self.base, dtype=dtype, device="cuda:0"), LoRAConfig(), seed=42)
        return model, create_optimizer(model, lr=lr, **options)

    def checkpoint(self, checkpoint):
        return self.torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=False)

    def assert_adapters_equal(self, left, right):
        expected = test_model.adapter_weights(left)
        actual = test_model.adapter_weights(right)
        self.assertTrue(expected)
        for name, value in expected.items():
            self.assertEqual(actual[name].dtype, self.torch.float32)
            self.torch.testing.assert_close(actual[name], value, atol=0, rtol=0)

    def assert_optimizer_equal(self, left, right):
        a, b = left.state_dict(), right.state_dict()
        self.assertEqual(a["param_groups"], b["param_groups"])
        self.assertEqual(a["state"].keys(), b["state"].keys())
        for index, slot in a["state"].items():
            for key, value in slot.items():
                self.torch.testing.assert_close(value, b["state"][index][key], atol=0, rtol=0)
        self.assertEqual(_update_checkpoint(left), _update_checkpoint(right))

    def test_fp16_round_restore_matches_uninterrupted_and_clips_unscaled_gradients(self):
        options = {"gradient_clip_norm": 0.001, "scheduler_step_size": 1, "scheduler_gamma": 0.5}
        clipped = []
        clip_grad_norm = self.torch.nn.utils.clip_grad_norm_

        def observe(parameters, threshold, **kwargs):
            norm = clip_grad_norm(parameters, threshold, **kwargs).item()
            after = self.torch.stack([p.grad.float().norm() for p in parameters]).norm().item()
            clipped.append((norm, after))
            return norm

        def first(model, optimizer, name):
            return train_round(model, optimizer, self.tokenizer, [sample(0), sample(1)], self.directory / name,
                               round_id="principle", accumulation=2)

        def second(model, optimizer, state, name):
            return train_round(model, optimizer, self.tokenizer, [sample(2, "mistake"), sample(3, "mistake")],
                               self.directory / name, round_id="mistake", state=state, accumulation=2, final_round=True)

        control, control_opt = self.fresh(**options)
        with patch.object(self.torch.nn.utils, "clip_grad_norm_", side_effect=observe):
            first_result = first(control, control_opt, "control")
        self.assertEqual(len(clipped), 1)
        events = (self.directory / "control/steps.jsonl").read_text(encoding="utf-8").splitlines()
        step = next(event for event in map(json.loads, events) if event["event"] == "step")
        self.assertEqual(step["supervised_tokens"], 5)
        self.assertAlmostEqual(clipped[0][0], step["gradient_norm"], places=6)
        self.assertLessEqual(clipped[0][1], options["gradient_clip_norm"] * 1.001)
        second(control, control_opt, first_result.state, "control")

        original, original_opt = self.fresh(**options)
        first_result = first(original, original_opt, "resumed")
        restored, restored_opt, state = restore_round(first_result.checkpoints[0], original.base)
        self.assert_optimizer_equal(original_opt, restored_opt)
        self.assertEqual(_update_checkpoint(restored_opt)["updates"]["scaler"]["_growth_tracker"], 1)
        result = second(restored, restored_opt, state, "resumed")
        self.assertEqual((result.state.progress.steps, result.state.progress.questions), (2, 4))
        self.assertEqual(_update_checkpoint(restored_opt)["updates"]["scaler"]["_growth_tracker"], 2)
        self.assertAlmostEqual(restored_opt.param_groups[0]["lr"], 3e-4 * 0.5**2)
        self.assert_optimizer_equal(control_opt, restored_opt)
        self.assert_adapters_equal(control, restored)

    def test_nonfinite_fp16_gradients_leave_weights_optimizer_and_scheduler_untouched(self):
        student, opt = self.fresh(scheduler_step_size=1)
        before = _update_checkpoint(opt)["updates"]
        weights = test_model.adapter_weights(student)
        param = next(p for p in student.model.parameters() if p.requires_grad)
        hook = param.register_hook(lambda grad: self.torch.full_like(grad, float("inf")))
        self.addCleanup(hook.remove)
        with self.assertRaisesRegex(PilotStepError, "Non-finite gradient"):
            train_round(student, opt, self.tokenizer, [sample(0), sample(1)], self.directory,
                        round_id="overflow", accumulation=2)
        self.assertFalse(opt.state)
        self.assertFalse(list(self.directory.glob("step-*")))
        after = _update_checkpoint(opt)["updates"]
        self.assertEqual(before["scheduler"], after["scheduler"])
        self.assertLess(after["scaler"]["scale"], before["scaler"]["scale"])
        for name, value in test_model.adapter_weights(student).items():
            self.torch.testing.assert_close(value, weights[name], atol=0, rtol=0)

    def test_fp16_pilot_resume_restores_scaler_and_scheduler(self):
        config = TrainConfig(steps=2, accumulation=2, checkpoints=(1,))
        cases = [sample(i) for i in range(4)]
        rows = [(item.question_id, item.features) for item in cases]
        model, opt = self.fresh(lr=config.lr, scheduler_step_size=1, scheduler_gamma=0.5)
        output = self.directory / "pilot"
        train(model, opt, self.tokenizer, rows, config, output, signature="fp16",
              stop_requested=lambda: (output / "step-0001").exists())
        path = output / "step-0001"
        restored, restored_opt, progress = restore_training(path, model.base, config, "fp16")
        self.assert_optimizer_equal(opt, restored_opt)
        result = train(restored, restored_opt, self.tokenizer, rows, config, output, signature="fp16", progress=progress)
        self.assertEqual((result["step"], result["data_position"]), (2, 4))
        self.assertEqual(self.checkpoint(output / "step-0002")["updates"]["scaler"]["_growth_tracker"], 2)

    def test_bf16_default_has_no_scaler_scheduler_or_new_checkpoint_fields(self):
        student, opt = self.fresh(dtype="bfloat16")
        report = train_round(student, opt, self.tokenizer, [sample(0)], self.directory, round_id="bf16")
        self.assertEqual(_update_checkpoint(opt), {})
        self.assertNotIn("updates", self.checkpoint(report.checkpoints[0]))
        self.assertNotIn("updates", report.state.identity)
        self.assertEqual(opt.param_groups[0]["lr"], 3e-4)
        self.assertEqual(report.state.progress.updated_steps, 1)


if __name__ == "__main__":
    unittest.main()
