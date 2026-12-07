import random
import tempfile
import unittest
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from unittest.mock import patch

from student.controller_backend import StudentBackend
from student.evaluate import _read_questions
from student.model import LoRAConfig
from student.rounds import Budget
from student.train import _update_checkpoint
import test_model
from test_model import adapter_weights
from test_rounds import example


class ControllerBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_model.TinyModelTests.setUpClass()
        cls.addClassCleanup(test_model.TinyModelTests.doClassCleanups)

    def test_real_lora_two_rounds_with_reward_and_disk_restore(self):
        import numpy as np
        import torch

        base = test_model.TinyModelTests.base
        tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2)
        with tempfile.TemporaryDirectory() as tmp, \
                patch("student.controller_backend.load_tokenizer", return_value=tokenizer), \
                patch("student.controller_backend.prepare_round") as prepare, \
                patch("student.controller_backend.check_grader"), \
                patch("student.live_eval.generate_batch") as generate:
            root = Path(tmp)
            lora = LoRAConfig(dropout=0.1)
            optimizer = {"lr": 2e-4, "scheduler_step_size": 1, "scheduler_gamma": 0.5}
            runtime = {"fixture": "tiny CPU Qwen3"}
            backend = StudentBackend.start(base, lora, root / "training", runtime,
                                           seed=42, optimizer_options=optimizer)
            prepare.return_value = [example(0)]
            first = backend.train("round-0", [("train-id", "principle")], budget=Budget(steps=1))
            prepare.assert_called_once_with(tokenizer, assignments=[("train-id", "principle")])

            def draw(model, tokenizer, config, batch):
                self.assertFalse(model.training)
                self.assertTrue(config.use_cache)
                random.random()
                np.random.random()
                torch.rand(1)
                return [{**row, "dev_index": index, "batch_start_index": batch[0][0],
                         "seed": 42 + batch[0][0], "correct": True, "generated_tokens": 2,
                         "truncated": False, "generation_seconds": 1.0,
                         "peak_allocated_bytes": 0, "peak_reserved_bytes": 0} for index, row in batch]

            generate.side_effect = draw
            split = Path(__file__).resolve().parents[1] / "splits"
            reward_ids = [row["id"] for row in _read_questions(split / "reward.jsonl")[:5]]
            dev_id = _read_questions(split / "dev.jsonl")[0]["id"]
            with self.assertRaisesRegex(ValueError, "outside splits/reward"):
                backend.reward("round-0", [dev_id], root / "reward", seed=18, batch_size=4)
            calls = iter([False, True])
            rng = torch.get_rng_state().clone()
            python_rng = random.getstate()
            numpy_rng = np.random.get_state()
            self.assertEqual(backend.reward(
                "round-0", reward_ids, root / "reward", seed=18, batch_size=4,
                stop_requested=lambda: next(calls),
            )["completed"], 4)
            self.assertEqual(backend.reward(
                "round-0", reward_ids, root / "reward", seed=18, batch_size=4,
            )["accuracy"], 1.0)
            self.assertEqual([len(call.args[-1]) for call in generate.call_args_list], [4, 1])
            self.assertEqual([call.args[-1][0][0] + 42 for call in generate.call_args_list], [18, 22])
            self.assertTrue(backend.student.model.training)
            self.assertFalse(backend.student.model.config.use_cache)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertEqual(random.getstate(), python_rng)
            np.testing.assert_equal(np.random.get_state(), numpy_rng)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                backend.reward("round-0", reward_ids, root / "reward", seed=18, batch_size=2)

            prepare.return_value = [example(1, strategy="mistake")]
            continued = backend.train("round-1", [("second-id", "mistake")], budget=Budget(questions=1))
            expected = adapter_weights(backend.student)
            # Replay from a copy of the first durable boundary.
            replay = root / "replay"
            copytree(first.checkpoints[0], replay / first.checkpoints[0].name)
            (replay / "rounds.json").write_bytes((backend.output / "rounds.json").read_bytes())
            resumed = StudentBackend.restore(replay / first.checkpoints[0].name, base, replay, runtime)
            self.assertEqual(resumed.optimizer.param_groups[0]["lr"], 1e-4)
            second = resumed.train("round-1", [("second-id", "mistake")], budget=Budget(questions=1))
            self.assertEqual(second.state.progress.questions, 2)
            self.assertEqual(second.state.progress.sequence_tokens, continued.state.progress.sequence_tokens)
            self.assertEqual(_update_checkpoint(resumed.optimizer), _update_checkpoint(backend.optimizer))
            for name, weight in adapter_weights(resumed.student).items():
                torch.testing.assert_close(weight, expected[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
