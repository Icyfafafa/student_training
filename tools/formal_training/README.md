# Formal training on Kaggle or Colab

Use the source-controlled `formal_training.ipynb`. The formal Student settings remain in `student/controller-final.json`. `student/formal-training.json` records the shared schedule of 180 rounds with 25 questions per round and Controller selection seed 0. The launcher only overrides the mounted model path and the dtype. It keeps LR 2e-5, rank 4, alpha 8, Prompt B, and effective batch size 1.

| Notebook task | Execution |
| --- | --- |
| `MathOnly`, `Principle`, `Mistake` | Run standalone SFT with `student.fixed_run`. Each strategy uses the same deterministic Controller subject and question schedule, initializes its own adapter and saves every completed round. Evaluate its adapters separately. |
| `Controller` | Run `controller.py --backend lora --policy thompson`. It uses the upstream online vLLM Reward with four completions per question and keeps the existing subject-relative reward calculation. |

The runners share `StudentBackend`, LoRA, AdamW, GradScaler and round checkpoints. Fixed strategy does not require a running vLLM engine. The legacy Controller fixed policies remain available and continue to measure online Reward. The fixed runner uses only `train_ready` questions and teacher solutions for training. It reads only subject labels from the Reward split to match the Controller schedule.

## Deploy

1. Open `formal_training.ipynb`. Point `ZIP_PATH` at the full ZIP, or at the small overlay and set `BASE_REPO` to the existing unpacked `b09b39a` training package's `repo` directory. Give `WORK` a new path. The notebook assembles a hash-verified separate checkout and leaves the earlier checkout and outputs in place.
2. Set `MODEL_DIR` to the existing pinned Qwen3-0.6B snapshot and `PYTHON` to the configured Python 3.12 interpreter. Use the existing CUDA Torch, Transformers, PEFT and grader dependencies from `student/requirements.txt`. Select a vLLM-compatible interpreter only for the Controller. This notebook does not install dependencies.
3. Use `GPUS=[0]` on a single GPU or `GPUS=[0, 1]` on an allocated Kaggle dual-T4 runtime. Run the first two cells to check inputs and package versions. The training cell starts only when `RUN=True`. Each worker uses one visible GPU. T4 uses FP16. Native BF16 devices default to BF16, with the runtime and dtype recorded. Model fetching defaults to off.

Fixed results are under `repo/results/student/<run>` and Controller results are under `repo/results/controller/<run>`. Keep the same `WORK`, run name, runtime and config to resume. Wait for the old writer to stop. The fixed runner restores LoRA, optimizer, scaler and RNG from the latest durable checkpoint and resumes a partial round with its original ordered assignments. The default export includes the most recent adapter and metadata. Select `EXPORT_FULL_RUNS=True` to move the optimizer, RNG and complete history.

## Build or check from Git

```bash
python -B tools/formal_training/build.py --output "$OUTPUT_DIR"
python -B -m student.fixed_run --strategy principle --rounds 180 --n 25 --plan-only
python -B -m unittest discover -s tests -p 'test_formal_training.py'
```

The build writes both ZIPs and a copy of the checked-in Notebook. The overlay contains only changed deployment and runner files. It checks that every inherited dependency matches the earlier package. CUDA smoke runs and full campaign timing on the target notebook remain to be measured.
