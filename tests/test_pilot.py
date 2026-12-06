import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from student.data import load_samples
from student.evaluate import prepare_dev
from student.model import LoRAConfig, create_student
from student.pilot import MIB, RUNS, STRATEGIES, estimate, load_ordered_samples, run_suite
from student.train import TrainConfig, adamw, fingerprint, restore_training, seed_run, train
import test_model


class PilotTests(unittest.TestCase):
    def test_matrix_and_time_estimate(self):
        self.assertEqual(list(RUNS)[4:], [f"E{i:02}" for i in range(1, 11)])
        self.assertEqual([RUNS[f"E{i:02}"].strategy for i in (1, 2, 3)], ["mathOnly", "principle", "mistake"])
        self.assertEqual([RUNS[f"E{i:02}"].stage for i in range(1, 11)], [1] * 3 + [2] * 4 + [3] * 3)
        self.assertTrue(all(run.steps == 100 for run in RUNS.values() if run.stage))
        self.assertTrue(RUNS["E10"].instruction)
        self.assertGreater(estimate("E08", {"E02": {"status": "completed", "training": {"train_seconds": 500}}}), 500)

    def test_missing_and_overlapping_development_sets_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = root / "dev.jsonl"
            self.assertIn("No validated", prepare_dev(dev, root, 42)[1])
            rows = [{"id": f"dev{i}", "question": f"Question {i}", "gold": "1"} for i in range(32)]
            dev.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            leaked = {"id": "train", "question": "QUESTION 0 !", "gold": "1"}
            (root / "train_pool.jsonl").write_text(json.dumps(leaked), encoding="utf-8")
            selected, reason = prepare_dev(dev, root, 42)
            self.assertEqual(selected, [])
            self.assertIn("overlap with train_pool", reason)

    def test_actual_samples_follow_the_recorded_order(self):
        ids = [row["id"] for row in reversed(load_samples("principle")[:100])]
        for strategy in STRATEGIES:
            self.assertEqual([row["id"] for row in load_ordered_samples(strategy, ids)], ids)
        with patch("student.pilot.load_samples", return_value=[{"id": "second"}, {"id": "first"}]):
            with self.assertRaisesRegex(ValueError, "different question IDs or order"):
                load_ordered_samples("principle", ["first", "second"])

    def test_storage_budget_stops_before_next_experiment(self):
        for disk_free, growth in ((20, 0), (1024, 80)):
            with self.subTest(disk_free=disk_free, quota_growth=growth), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                (output / "config.json").write_text(json.dumps({
                    "hidden_size": 1024, "head_dim": 128, "num_attention_heads": 16,
                    "num_key_value_heads": 8, "intermediate_size": 3072, "num_hidden_layers": 28,
                }), encoding="utf-8")
                (output / "plan.json").write_text(json.dumps({"dev": [], "evaluation_skip_reason": "No dev"}),
                                                  encoding="utf-8")
                for name in ("integration", "prepare", *list(RUNS)[:4]):
                    directory = output / name
                    directory.mkdir()
                    (directory / "status.json").write_text('{"status": "completed"}', encoding="utf-8")
                args = SimpleNamespace(deadline=float("inf"), reserve=300, output=output, slurm_log=None,
                                       home_free_kib=100 * 1024, dev_file=None, model_dir=output,
                                       device="cuda:0", dtype="bfloat16", seed=42, max_length=3072, resume=False)
                with (
                    patch("student.pilot.shutil.disk_usage", side_effect=[
                        SimpleNamespace(free=1024 * MIB), SimpleNamespace(free=disk_free * MIB)]),
                    patch("student.pilot.output_usage", side_effect=[0, 0, growth * MIB]),
                    patch("student.pilot.launch", return_value={"status": "completed"}) as launch,
                ):
                    self.assertEqual(run_suite(args), 0)
                self.assertEqual([call.args[1] for call in launch.call_args_list], ["E01"])
                results = json.loads((output / "summary.json").read_text(encoding="utf-8"))["runs"]
                self.assertEqual(results["E01"]["status"], "completed")
                self.assertEqual(results["E02"]["status"], "skipped")
                self.assertEqual(results["E02"]["available_bytes"], 20 * MIB)
                self.assertIn("Insufficient storage before E02", results["E10"]["reason"])

    def test_exact_cpu_resume_at_optimizer_step(self):
        fixture = test_model.TinyModelTests
        fixture.setUpClass()
        self.addCleanup(fixture.doClassCleanups)
        base = fixture.base
        root = fixture.root
        tok = SimpleNamespace(pad_token_id=0)
        rows = [(str(i), {"input_ids": [1, 7, 5, token, 2], "labels": [-100, -100, -100, token, 2],
                          "attention_mask": [1] * 5}) for i, token in enumerate((8, 9, 10))]
        config = TrainConfig(steps=3, checkpoints=(1, 3))
        signature = fingerprint(rows, config, {"seed": 42})

        def fresh():
            seed_run(42)
            model = create_student(base, LoRAConfig(dropout=0.1), seed=42)
            return model, adamw(model, config)

        full, full_optimizer = fresh()
        uninterrupted = train(full, full_optimizer, tok, rows, config, root / "full", signature=signature)
        paused, paused_optimizer = fresh()
        partial = train(paused, paused_optimizer, tok, rows, config, root / "resume", signature=signature,
                        stop_requested=lambda: (root / "resume/step-0001/training.pt").is_file())
        self.assertEqual((partial["status"], partial["step"]), ("partial", 1))
        path = root / "resume" / partial["checkpoint"]
        with self.assertRaisesRegex(ValueError, "does not match"):
            restore_training(path, base, config, "incorrect-signature")
        restored, optimizer, progress = restore_training(path, base, config, signature)
        resumed = train(restored, optimizer, tok, rows, config, root / "resume", signature=signature, progress=progress)
        self.assertEqual(resumed["status"], "completed")
        for key in ("step", "data_position", "sequence_tokens", "supervised_tokens", "updated_steps"):
            self.assertEqual(resumed[key], uninterrupted[key])
        expected, actual = test_model.adapter_weights(full), test_model.adapter_weights(restored)
        for name in expected:
            fixture.torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
        def step_losses(folder):
            with (root / folder / "steps.jsonl").open(encoding="utf-8") as stream:
                events = map(json.loads, stream)
                return [(row["step"], row["loss"]) for row in events if row["event"] == "step"]

        self.assertEqual(step_losses("full"), step_losses("resume"))
