"""Stateful LoRA backend for controller-owned assignments and reward policy."""

import hashlib
import sys
from contextlib import nullcontext
from pathlib import Path

from student.checkpoint_eval import (
    BASE_FILES, ROOT, WEIGHTS_HASH, check_grader, cuda_profile, frozen_json, output_lock, package_versions, sha256,
)
from student.encode import MODEL, REVISION, load_tokenizer
from student.evaluate import _read_questions
from student.live_eval import evaluate_live, transformers_batch
from student.model import BaseModelConfig, _trainable, create_student, set_mode
from student.rounds import CheckpointPolicy, finish_training, prepare_round, restore_round, train_round
from student.train import create_optimizer, seed_run


def local_base(model_dir, dtype, device):
    hashes = {name: sha256(model_dir / name) for name in BASE_FILES}
    if hashes["model.safetensors"] != WEIGHTS_HASH:
        raise ValueError(f"Base weights do not match {MODEL}@{REVISION}")
    _, runtime = cuda_profile(device, dtype)
    return BaseModelConfig(local_dir=model_dir, dtype=dtype, device=device, local_files_only=True), {
        **runtime, "python": sys.version.split()[0], "model_sha256": hashes,
    }


class StudentBackend:
    """Own one model, optimizer and training history. Use one writer per history."""

    def __init__(self, student, optimizer, tokenizer, output, runtime, *, state=None,
                 evaluation_backend="transformers", generate=transformers_batch):
        if (evaluation_backend == "transformers") != (generate is transformers_batch):
            raise ValueError("An alternate backend requires its own named generation implementation")
        self.student = student
        self.optimizer = optimizer
        self.tokenizer = tokenizer
        self.output = Path(output).resolve()
        self.runtime = runtime
        self.state = state
        self._consistent = True
        self.evaluation_backend = evaluation_backend
        self.generate = generate

    def _require_consistent(self):
        if not self._consistent:
            raise RuntimeError("Training failed mid-round. Restore the latest durable checkpoint.")

    @classmethod
    def start(cls, base, lora, output, runtime, *, seed, optimizer_options, **evaluation):
        tokenizer = load_tokenizer(base.local_dir, local_files_only=True)
        seed_run(seed)
        student = create_student(base, lora, seed=seed)
        return cls(student, create_optimizer(student, **optimizer_options), tokenizer, output, runtime, **evaluation)

    @classmethod
    def restore(cls, checkpoint, base, output, runtime, **evaluation):
        tokenizer = load_tokenizer(base.local_dir, local_files_only=True)
        student, optimizer, state = restore_round(checkpoint, base)
        return cls(student, optimizer, tokenizer, output, runtime, state=state, **evaluation)

    def train(self, round_id, assignments, *, budget, total_budget=None, checkpoints=CheckpointPolicy(),
              micro_batch_size=1, accumulation=1, final_round=False, stop_requested=lambda: False,
              **prompt_options):
        """Use ordered (train_ready ID, teacher format) pairs and explicit hard budgets."""
        self._require_consistent()
        assignments = [(question, "human" if strategy == "official" else strategy)
                       for question, strategy in assignments]
        samples = prepare_round(self.tokenizer, assignments=assignments, **prompt_options)
        with output_lock(self.output.parent / ".student-locks" / self.output.name):
            frozen_json(self.output.with_name(f"{self.output.name}.runtime.json"), {
                "runtime": self.runtime, "versions": package_versions(), "base_dtype": self.student.base.dtype,
                "adapter_dtype": self.student.lora.adapter_dtype,
            })
            self._consistent = False
            result = train_round(
                self.student, self.optimizer, self.tokenizer, samples, self.output, round_id=round_id,
                state=self.state, budget=budget, total_budget=total_budget, checkpoints=checkpoints,
                micro_batch_size=micro_batch_size, accumulation=accumulation, final_round=final_round,
                stop_requested=stop_requested,
            )
            self.state = result.state
            self._consistent = True
        return result

    def reward(self, round_id, question_ids, output, *, seed, batch_size, base_only=False,
               stop_requested=lambda: False):
        """Grade ordered Reward IDs on the live adapter or on the frozen, adapter-disabled base."""
        self._require_consistent()
        if isinstance(question_ids, str):
            raise ValueError("Pass an ordered sequence of Reward question IDs")
        ids = list(question_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Select distinct Reward question IDs")
        if not isinstance(round_id, str) or not round_id.strip():
            raise ValueError("A nonempty round ID is required")
        index = {row["id"]: (i, row) for i, row in enumerate(_read_questions(ROOT / "splits/reward.jsonl"))}
        if missing := set(ids) - index.keys():
            raise ValueError(f"IDs outside splits/reward.jsonl: {sorted(missing)}")
        digest = hashlib.sha256()
        if not base_only:
            for name, parameter in self.student.model.named_parameters():
                if _trainable(self.student, name):
                    digest.update(name.encode() + b"\0")
                    digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
        identity = {
            "round_id": round_id, "run_id": self.state.run_id if self.state and not base_only else None,
            "steps": self.state.progress.steps if self.state and not base_only else 0,
            "adapter_sha256": None if base_only else digest.hexdigest(), "model": self.student.base.model_id,
            "revision": self.student.base.revision, "seed": self.student.initialization_seed,
        }
        check_grader()
        output = Path(output)
        if output.resolve().is_relative_to(self.output.resolve()):
            raise ValueError("Keep Reward output outside the training history")
        model = self.student.model
        training = model.training
        try:
            with model.disable_adapter() if base_only else nullcontext():
                return evaluate_live(self.student, self.tokenizer, [index[key] for key in ids], output,
                                     seed=seed, batch_size=batch_size, split="reward", identity=identity,
                                     runtime=self.runtime, generate=self.generate, backend=self.evaluation_backend,
                                     stop_requested=stop_requested)
        finally:
            if base_only:
                set_mode(self.student, training=training)

    def finish(self):
        self._require_consistent()
        if self.state is None:
            raise ValueError("Train a round before finalizing")
        with output_lock(self.output.parent / ".student-locks" / self.output.name):
            result = finish_training(self.student, self.optimizer, self.state, self.output)
        self.state = result.state
        return result
