# Student Training and Controller integration

This module loads a pinned Qwen3-0.6B base, trains a persistent FP32 LoRA adapter, and evaluates that adapter with Transformers and Math-Verify. Run the commands from the repository root.

| Location | Responsibility |
| --- | --- |
| `student/data.py`, `student/encode.py`, `student/templates/` | Load ordered teacher assignments, build training inputs, and mask prompt and padding tokens. |
| `student/model.py`, `student/train.py`, `student/rounds.py` | Load the base and adapter, run token-weighted AdamW updates, enforce budgets, and persist training state. |
| `student/controller_backend.py`, `student/controller_run.py` | Expose the Student API and adapt it to the existing Controller round loop. |
| `student/evaluate.py`, `student/checkpoint_eval.py`, `student/live_eval.py`, `student/notebook.py` | Share generation and grading, evaluate live Reward questions and standalone Development adapters, and expose a standalone training CLI. |
| `controller.py`, `controller_student.py`, `simulate.py` | Existing Controller policy and synthetic simulation. The synthetic helpers have their own module so the `student` package imports consistently. |

## Environment

Use Python 3.12 and a CUDA-capable PyTorch wheel that supports your GPU and installed NVIDIA driver. The reference Linux stack uses PyTorch 2.6.0 with CUDA 12.4. For a fresh Linux environment with a compatible driver:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu124 'torch==2.6.0+cu124'
python -m pip install -r student/requirements.txt
python -m pip check
```

Use the existing CUDA PyTorch in Kaggle or Colab and install the other dependencies only as needed. Pick `float16` for T4 and V100. V100 requires a wheel with Volta `sm_70` support. Use `bfloat16` on an Ampere-or-newer device with native BF16, such as an allocated ECI A100 MIG slice. Use the first visible GPU as `cuda:0` after scheduler or notebook masking. A MIG slice has its own memory limit. LoRA and AdamW state use FP32 in either precision. FP16 includes GradScaler.

Download the model and tokenizer once to a local or shared directory. Keep caches and model files outside version control. The example downloads only the files used by the module.

```bash
export MODEL_DIR="$PWD/models/qwen3-0.6b"
python -B - <<'PY'
import os
from huggingface_hub import snapshot_download
from student.checkpoint_eval import BASE_FILES
from student.encode import MODEL, REVISION

snapshot_download(MODEL, revision=REVISION, local_dir=os.environ["MODEL_DIR"], allow_patterns=list(BASE_FILES))
PY
```

`Qwen/Qwen3-0.6B` and its tokenizer use revision `c1899de289a04d12100db370d81485cdf75e47ca`. The loader checks tokenizer identity, and the Controller and evaluation entry points verify the model snapshot. On a compute node without network access, use a readable copy of this snapshot.

## Inputs and configuration

The upstream data stays in place. `splits/train_ready.jsonl` supplies the ordered question IDs and problem statements. `teacher_outputs/{mathOnly,principle,mistake}.jsonl` supply solutions, format labels and correctness metadata. The optional `official` action uses `teacher_outputs/solutions.jsonl`. Training uses `train_ready`. Reward resolves IDs in `splits/reward.jsonl`. Development evaluates the frozen `splits/dev.jsonl`. The Controller uses the existing subject and training question selection when running the real backend.

`student/controller-smoke.json` is an executable integration example, with model path relative to the config file. Its LoRA, LR and budget values apply to the smoke run. Set the precision, `lora`, `optimizer`, `training_prompt`, `max_length`, `micro_batch_size`, `accumulation`, `round_budget`, and optional `total_budget` and `checkpoint_steps` in a separate config for the study. The Controller's `--rounds` sets the total rounds, `--n` controls its requested training questions per round, and `--seed` seeds the policy. The JSON `seed` seeds Student initialization and training. `reward_seed` and `reward_batch_size` configure generation. Omit `reward_limit` to evaluate all Reward questions for the selected subject. Set it explicitly for a smoke cohort.

## Run the Controller

The first command exercises the unchanged synthetic policy. The second is an opt-in real CUDA smoke using one training question and one Reward question, a baseline measurement, a post-training measurement, and a full training checkpoint.

```bash
python -B controller.py --backend fake --policy fixed:principle --rounds 2 --n 1 --run fake-smoke
python -B controller.py --backend lora --student-config student/controller-smoke.json \
    --policy fixed:principle --rounds 1 --n 1 --run lora-smoke
```

Use `--policy fixed:mathOnly`, `fixed:principle`, or `fixed:mistake` for fixed-strategy training through the same backend. Choose a distinct run name for each independent run. Use `--policy thompson` for the upstream bandit policy. The existing Reward is the current Reward accuracy minus the frozen untrained-base accuracy for the subject. The backend measures that baseline with the live adapter disabled so it is still untrained even if the Controller visits a new subject after earlier updates.

## Backend API

```python
from pathlib import Path
from student.controller_backend import StudentBackend, local_base
from student.model import LoRAConfig
from student.rounds import Budget, CheckpointPolicy

def execute_round(config, run_root, round_id, assignments, reward_ids, checkpoint=None):
    base, runtime = local_base(Path(config["model_dir"]), config["dtype"], config["device"])
    if checkpoint is None:
        backend = StudentBackend.start(
            base, LoRAConfig(**config["lora"]), run_root / "training", runtime,
            seed=config["seed"], optimizer_options=config["optimizer"],
        )
    else:
        backend = StudentBackend.restore(checkpoint, base, run_root / "training", runtime)
    outcome = backend.train(
        str(round_id), assignments,
        budget=Budget(**config["round_budget"]), total_budget=Budget(**config.get("total_budget", {})),
        checkpoints=CheckpointPolicy(steps=tuple(config.get("checkpoint_steps", ()))),
        micro_batch_size=config["micro_batch_size"], accumulation=config["accumulation"],
        add_instruction=config["training_prompt"] == "B", max_length=config["max_length"],
    )
    measurement = None
    if outcome.metrics["status"] == "completed":
        measurement = backend.reward(
            str(round_id), reward_ids, run_root / "reward" / str(round_id),
            seed=config["reward_seed"], batch_size=config["reward_batch_size"],
        )
    return backend, outcome, measurement
```

`assignments` is an ordered sequence of `(question_id, strategy)` pairs. The API accepts `official` as the human-solution strategy. Keep the returned backend instance to call `train()` directly for subsequent rounds. The per-round and total budgets can cap optimizer steps, training questions, sequence tokens and supervised tokens. The next indivisible question must fit all caps. The result contains current state, checkpoint paths, and per-round and cumulative metrics. `reward()` returns counts, accuracy, and generation metrics, and writes per-question records. It preserves the training mode and RNG. Pass `base_only=True` for an untrained baseline. A distinct answer directory is required for each model state and set of measurement inputs.

## Outputs and recovery

Controller runs live under `results/controller/<run>/`. `base.json` records the baseline accuracies. `log.jsonl` records Controller actions, Reward, and training counters. Each real round persists its ordered request and Reward evaluation under `rounds/<round>/`. After an interruption, rerun the same command and run name with the same config and selection settings. You can raise `--rounds` to continue an existing run. Training resumes from the latest complete optimizer checkpoint and can finish a pending Reward measurement without repeating a committed update.

Under `training/`, `steps.jsonl` and `training_summary.json` report training questions, optimizer updates, sequence and supervised tokens, loss and memory. `step-*/adapter/` holds the three files needed for transfer to an evaluation machine. Keep the full trusted checkpoint including `training.pt`, training history and run metadata to resume training. The optimizer, scaler and RNG travel with the complete checkpoint.

For separate Development evaluation, export `ADAPTER_DIR` pointing to the transferred adapter and `STUDENT_DTYPE` matching the evaluation cohort. Use a new output directory for a new cohort.

```bash
python -B -m student.notebook evaluate-adapter --model-dir "$MODEL_DIR" \
    --adapter-dir "$ADAPTER_DIR" --dtype "$STUDENT_DTYPE" --batch-size 2 \
    --output results/student/dev-adapter
```

## Verification

The Controller CLI and stateful backend are implemented. CPU tests cover real tiny-model LoRA updates and restoration, budgets, Reward isolation and batching with test doubles, and resuming the Controller boundary without repeating a committed update. The synthetic Controller has been run on the upstream data. Real CUDA Controller training and Reward generation have yet to be run on this integration checkout. CUDA AMP and pinned model tests are separate opt-in checks.

```bash
export STUDENT_TOKENIZER_DIR="$MODEL_DIR"
CUDA_VISIBLE_DEVICES=-1 python -B -m unittest discover -s tests -v
```

The encoding tests require the pinned tokenizer files. The real evaluation path checks symbolic grading at startup. Use Linux or a configured Linux notebook for GPU integration and grading. Keep the default token cap when comparing evaluation cohorts and choose a batch that fits the available memory.
