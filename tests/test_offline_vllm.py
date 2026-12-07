import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

from student.offline_vllm import (
    batch_history, cohort_rows, export_results, inspect_adapter, run_batches,
)
from student.encode import MODEL
from student.vllm_eval import VLLMEvaluator, engine_options, generate_records, sampling_options


class OfflineVLLMTests(unittest.TestCase):
    def test_frozen_cohorts_and_subjects(self):
        dev30, _ = cohort_rows("dev30")
        dev64, _ = cohort_rows("dev64")
        test, _ = cohort_rows("test")
        self.assertEqual([len(dev30), len(dev64), len(test)], [30, 64, 1193])
        self.assertEqual({row["subject"] for _, row in test}, {
            "algebra", "counting_and_probability", "intermediate_algebra", "number_theory",
            "prealgebra", "precalculus",
        })
        self.assertTrue(set(i for i, _ in dev30) <= set(i for i, _ in dev64))

    def test_standard_adapter_and_rank_bucketing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step-00000025" / "adapter"
            path.mkdir(parents=True)
            config = {"peft_type": "LORA", "r": 16, "base_model_name_or_path": MODEL}
            (path / "adapter_config.json").write_text(json.dumps(config))
            (path / "adapter_model.safetensors").write_bytes(b"fixture")
            resolved, identity = inspect_adapter(path.parent, False)
            self.assertEqual(resolved, path)
            self.assertEqual(identity["rank"], 16)
            self.assertIsNone(identity["verified_revision"])
            self.assertEqual(engine_options("float16", identity["rank"], .75)["max_lora_rank"], 16)
            self.assertEqual(engine_options("bfloat16", 4, .25), {
                "dtype": "bfloat16", "seed": 0, "max_model_len": 6144, "gpu_memory_utilization": .25,
                "enable_lora": True, "max_loras": 1, "max_lora_rank": 8,
            })

    def test_resume_with_short_tail_and_subject_metrics_and_zip(self):
        indexed = [(i, {"id": str(i), "subject": str(i % 2), "gold": "1"}) for i in range(3)]
        plan = {"cohort": "dev30", "seed": 10, "batch_size": 2, "question_ids": ["0", "1", "2"],
                "split_indices": [0, 1, 2], "sampling": {"n": 3}}
        calls = []

        def generate(rows, seeds):
            calls.append(seeds)
            return [{"id": row["id"], "sample": k, "correct": row["id"] != "1" and k < 2,
                     "generated_tokens": 10, "truncated": k == 2} for row in rows for k in range(3)], 1.5

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "plan.json").write_text(json.dumps(plan))
            stop = iter([False, True])
            partial = run_batches(directory, plan, indexed, generate, lambda: next(stop))
            self.assertEqual(len(partial), 2)
            self.assertEqual(partial[0]["timing_scope"], "batch")
            records = run_batches(directory, plan, indexed, generate, lambda: False)
            self.assertEqual(calls, [[10, 11], [12]])
            self.assertEqual(records[-1]["timing_scope"], "question")
            archive = directory / "export.zip"
            report = export_results(directory, plan, records, archive)
            self.assertEqual(report["mean_sample_accuracy"], 4 / 9)
            self.assertEqual(report["by_subject"]["0"]["mean_sample_accuracy"], 4 / 6)
            self.assertEqual(report["generation_seconds"], 3.0)
            with ZipFile(archive) as output:
                self.assertIn("batches/batch-00000002.json", output.namelist())
            with self.assertRaisesRegex(ValueError, "sample identities"):
                batch_history(directory, {**plan, "seed": 0})

    def test_reward_interface_reuses_existing_results_and_keeps_shared_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "evaluation.json").write_text('{"accuracy": 0.5}')
            evaluator = object.__new__(VLLMEvaluator)
            self.assertEqual(evaluator.evaluate(None, ["irrelevant"], output, seed=42), {"accuracy": 0.5})
            output = output / "fresh"
            evaluator.samples, evaluator.rows = 4, {"q": {"id": "q", "gold": "1", "question": "test"}}
            evaluator.llm, evaluator.tokenizer = object(), object()
            records = [{"id": "q", "sample": i, "correct": i == 0, "truncated": False, "generated_tokens": 1}
                       for i in range(4)]
            with patch("student.vllm_eval.generate_records", return_value=(records, 2.0)) as generate:
                result = evaluator.evaluate(None, ["q"], output, seed=42, base_only=True)
            generate.assert_called_once_with(evaluator.llm, evaluator.tokenizer, [evaluator.rows["q"]],
                                             samples=4, seed=42, lora=None)
            self.assertEqual((result["accuracy"], result["tokens_per_second"]), (.25, 2.0))
            self.assertEqual(sampling_options(4), {"n": 4, "temperature": .7, "top_p": .8, "top_k": 20,
                                                   "min_p": 0.0, "max_tokens": 4096})

    def test_shared_generation_offsets_and_grade(self):
        def completion(i):
            return SimpleNamespace(index=i, text=str(i), token_ids=[i], finish_reason="stop")

        engine = Mock()
        engine.generate.return_value = [SimpleNamespace(
            finished=True, prompt_token_ids=[4], outputs=[completion(1), completion(0)])]
        imports = {"math_utils": SimpleNamespace(is_correct=lambda gold, response: gold == response, last_boxed=str),
                   "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
                   "vllm.inputs": SimpleNamespace(TokensPrompt=SimpleNamespace)}
        with (patch.dict("sys.modules", imports),
              patch("student.vllm_eval.encode_prompt", return_value={"input_ids": [4]})):
            rows, _ = generate_records(engine, None, [{"id": "q", "question": "test", "gold": "0"}],
                                       samples=2, seed=[421], strict=True)
        self.assertEqual([row["correct"] for row in rows], [True, False])
        self.assertEqual(engine.generate.call_args.args[1][0].seed, 421)
