import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from student.checkpoint_eval import (
    MATRIX, ROOT, completion, evaluate_state, evaluation_rows, frozen_json, generate_batch, left_pad, run_states,
    state_paths,
)
from student.evaluate import _read_questions


class CheckpointEvalTests(unittest.TestCase):
    def test_matrix_and_selectors(self):
        pilot = Path("pilot-3880")
        self.assertEqual(len(state_paths(pilot, MATRIX)), 14)
        self.assertEqual(state_paths(pilot, ["base", "E02:50", "E02:50"]), {
            "base": None, "E02-step-0050": pilot / "E02/step-0050/adapter",
        })
        with self.assertRaises(ValueError):
            state_paths(pilot, ["E11:50"])

    def test_frozen_full_dev_and_benchmark(self):
        dev = ROOT / "splits/dev.jsonl"
        full = evaluation_rows(dev, False)
        self.assertEqual([row for _, row in full], _read_questions(dev))
        self.assertEqual(len(full), 64)
        benchmark = evaluation_rows(dev, True)
        self.assertEqual(benchmark, evaluation_rows(dev, True))
        self.assertEqual(len(set(index for index, _ in benchmark)), 8)
        self.assertTrue(all(full[index] == (index, row) for index, row in benchmark))

    def test_left_padding_and_completion(self):
        self.assertEqual(left_pad([
            {"input_ids": [3], "attention_mask": [1]},
            {"input_ids": [4, 5], "attention_mask": [1, 1]},
        ], 0), {"input_ids": [[0, 3], [4, 5]], "attention_mask": [[0, 1], [1, 1]]})
        self.assertEqual(completion([7, 2, 0, 0], [1, 2], 4), ([7, 2], False))
        self.assertEqual(completion([7, 7, 7, 1], [1, 2], 4), ([7, 7, 7, 1], False))
        self.assertEqual(completion([7, 7, 7, 7], [1, 2], 4), ([7, 7, 7, 7], True))
        with self.assertRaises(ValueError):
            completion([7], [1, 2], 4)

    def test_resume_skips_saved_batches_and_counts_batch_timing_once(self):
        indexed = [(index, {"id": str(index)}) for index in range(5)]
        called = []

        def generate(block):
            called.append([index for index, _ in block])
            return [{**row, "correct": True, "truncated": False, "generation_seconds": 2.0,
                     "generated_tokens": 3, "peak_allocated_bytes": 4, "peak_reserved_bytes": 5}
                    for _, row in block]

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            evaluate_state(directory, indexed, 2, generate, lambda: bool(called))
            partial = (directory / "answers.jsonl").read_bytes()
            self.assertEqual(called, [[0, 1]])
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                def interrupted(block):
                    yield from generate(block)[:1]
                    raise RuntimeError("interrupted")

                evaluate_state(directory, indexed, 2, interrupted, lambda: False)
            self.assertEqual((directory / "answers.jsonl").read_bytes(), partial)
            called.clear()
            evaluate_state(directory, indexed, 2, generate, lambda: False)
            self.assertEqual(called, [[2, 3], [4]])
            self.assertTrue((directory / "answers.jsonl").read_bytes().startswith(partial))
            summary = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual((summary["completed"], summary["generation_seconds"], summary["generated_tokens"]),
                             (5, 6.0, 15))
            evaluate_state(directory, indexed, 2, None, lambda: False)

    def test_resume_refuses_configuration_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "plan.json"
            frozen_json(path, {"batch_size": 1})
            frozen_json(path, {"batch_size": 1})
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                frozen_json(path, {"batch_size": 2})

    def test_benchmark_records_oom_and_keeps_batch_size_for_other_states(self):
        class FakeOOM(RuntimeError):
            pass

        cuda = Mock(OutOfMemoryError=FakeOOM)
        cuda.max_memory_allocated.return_value = 10
        cuda.max_memory_reserved.return_value = 20
        indexed = [(index, {"id": str(index)}) for index in range(4)]
        states = {"base": None, "E07-step-0100": Path("adapter")}
        config = Mock(use_cache=True)
        config.to_dict.return_value = {"use_cache": True}
        student = SimpleNamespace(model=SimpleNamespace(training=False))
        calls = []

        def generate(model, tokenizer, config, block):
            calls.append(len(block))
            if len(calls) == 1:
                raise FakeOOM("requested batch exceeded memory")
            return [{**row, "correct": True, "truncated": False, "generation_seconds": 2,
                     "generated_tokens": 3, "peak_allocated_bytes": 10, "peak_reserved_bytes": 20,
                     "decode_steps": 4, "input_seconds": 0.1, "postprocess_seconds": 0.1}
                    for _, row in block]

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}),
            patch("student.checkpoint_eval.Stop", return_value=lambda: False),
            patch("student.checkpoint_eval.load_tokenizer"),
            patch("student.checkpoint_eval.load_base_model", return_value=student),
            patch("student.checkpoint_eval.load_adapter", return_value=student),
            patch("student.checkpoint_eval.generation_config", return_value=config),
            patch("student.checkpoint_eval.generate_batch", side_effect=generate),
        ):
            output = Path(temp)
            args = SimpleNamespace(output=output, batch_size=2, benchmark=True, device="cuda:0", stop_at=float("inf"))
            status = run_states(args, indexed, states, dict.fromkeys(states), {}, SimpleNamespace(local_dir=output),
                                args.device, time.perf_counter())
            attempts = json.loads((output / "attempt.json").read_text(encoding="utf-8"))
            results = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual((status, attempts["batch_size"], calls), (1, 2, [2, 2, 2]))
        self.assertEqual(attempts["states"]["base"]["status"], "oom")
        self.assertEqual(attempts["states"]["base"]["progress"]["completed"], 0)
        self.assertEqual(attempts["states"]["E07-step-0100"]["status"], "completed")
        self.assertEqual(results["E07-step-0100"]["decode_slots"], 16)

    def test_batched_generation_records_unpadded_results(self):
        import torch

        class FakeModel:
            def parameters(self):
                return iter([torch.tensor(0)])

            def generate(self, input_ids, attention_mask, generation_config):
                self.inputs = input_ids.tolist(), attention_mask.tolist()
                self.seed = torch.initial_seed()
                return torch.cat([input_ids, torch.tensor([[8, 2, 0], [9, 9, 9]])], dim=1)

        model = FakeModel()
        tokenizer = SimpleNamespace(decode=lambda tokens, **kwargs: str(tokens))
        config = SimpleNamespace(pad_token_id=0, eos_token_id=2, max_new_tokens=3)
        rows = [(12, {"id": "a", "question": "one", "gold": "[8, 2]"}),
                (14, {"id": "b", "question": "two", "gold": "0"})]
        prompts = [{"input_ids": [3], "attention_mask": [1]}, {"input_ids": [4, 5], "attention_mask": [1, 1]}]
        grader = SimpleNamespace(is_correct=lambda gold, response: gold == response, last_boxed=lambda _: None)
        with (
            patch.dict(sys.modules, {"math_utils": grader}),
            patch("student.checkpoint_eval.encode_prompt", side_effect=prompts),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_allocated", return_value=3),
            patch("torch.cuda.max_memory_reserved", return_value=5),
        ):
            answers = list(generate_batch(model, tokenizer, config, rows))
        self.assertEqual(model.inputs, ([[0, 3], [4, 5]], [[0, 1], [1, 1]]))
        self.assertEqual(model.seed, 54)
        self.assertEqual([(row["generated_tokens"], row["correct"], row["truncated"]) for row in answers],
                         [(2, True, False), (3, False, True)])
        self.assertTrue(all(row["timing_scope"] == "batch" for row in answers))
        self.assertEqual(answers[0]["generation_seconds"], answers[1]["generation_seconds"])
