import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import controller
from student.rounds import Progress


class ControllerRunTests(unittest.TestCase):
    def test_real_path_replays_reward_without_repeating_a_committed_update(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        output = root / "history"
        output.mkdir()
        config = Path(__file__).resolve().parents[1] / "student/controller-smoke.json"
        args = SimpleNamespace(backend="lora", policy="fixed:principle", n=1, seed=0, sigma=0.05,
                               rounds=1, student_config=config)
        examples = {"principle": {"q1": {"subject": "a"}, "q2": {"subject": "b"}}}
        rewards = [{"id": "r1", "subject": "a"}, {"id": "r2", "subject": "b"}]

        class Backend:
            state = None
            calls = []
            interrupt_reward = True

            def train(self, turn, assignments, **config):
                self.calls.append(("train", turn, assignments))
                steps = 1 if self.state is None else self.state.progress.steps + 1
                progress = Progress(steps=steps, questions=steps)
                self.state = SimpleNamespace(progress=progress, finished=False, round=SimpleNamespace(
                    id=turn, stop_reason="data_exhausted", progress=Progress(steps=1, questions=1)))
                path = output / "training" / f"step-{steps:08d}" / "checkpoint.json"
                path.parent.mkdir(parents=True)
                path.write_text("{}", encoding="utf-8")
                return SimpleNamespace(metrics={"status": "completed"})

            def reward(self, turn, ids, out, *, base_only, **kwargs):
                self.calls.append(("reward", turn, ids, base_only))
                if self.interrupt_reward and not base_only:
                    self.interrupt_reward = False
                    return {"status": "partial"}
                return {"status": "completed", "accuracy": 0.25 if base_only else 0.75}

        backend = Backend()
        policy = controller.make_policy(args.policy, args.sigma)
        with (patch.object(controller, "load_examples", return_value=examples),
              patch.object(controller, "read_jsonl", return_value=rewards),
              patch("student.controller_run.local_base", return_value=(None, {})),
              patch("student.controller_run.StudentBackend.start", return_value=backend) as start,
              patch("student.controller_run.StudentBackend.restore", return_value=backend) as restore):
            controller.run(args, policy, output)
            self.assertFalse((output / "log.jsonl").exists())
            args.rounds = 2
            controller.run(args, policy, output)
        start.assert_called_once()
        restore.assert_called_once()
        log = [json.loads(line) for line in (output / "log.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["reward"] for row in log], [0.5, 0.5])
        self.assertEqual([row["student"]["global"]["steps"] for row in log], [1, 2])
        self.assertEqual([row for row in backend.calls if row[0] == "train"],
                         [("train", "0", [("q1", "principle")]), ("train", "1", [("q2", "principle")])])
        self.assertEqual([row for row in backend.calls if row[0] == "reward" and row[-1]],
                         [("reward", "a", ["r1"], True), ("reward", "b", ["r2"], True)])
