# Offline vLLM evaluation

Run from the repository root in a Linux Python environment with a working vLLM CUDA wheel and the Student scoring dependencies. Use the fixed Qwen3-0.6B snapshot at revision `c1899de289a04d12100db370d81485cdf75e47ca`. Each worker uses one visible GPU. Choose FP16 on T4 and BF16 on a GPU with native BF16 support.

```bash
python -B -m student.offline_vllm plan --cohort dev30 --output results/vllm-dev30-base
CUDA_VISIBLE_DEVICES=0 python -B -m student.offline_vllm evaluate \
    --model-dir "$MODEL_DIR" --cohort dev30 --samples 2 --dtype float16 \
    --output results/vllm-dev30-base
CUDA_VISIBLE_DEVICES=1 python -B -m student.offline_vllm evaluate \
    --model-dir "$MODEL_DIR" --checkpoint "$CHECKPOINT" --cohort dev64 \
    --samples 2 --dtype float16 --output results/vllm-dev64-checkpoint
python -B -m student.offline_vllm export \
    --output results/vllm-dev64-checkpoint --archive results/vllm-dev64-checkpoint.zip
```

`evaluate` accepts either a standard PEFT adapter directory or a full checkpoint containing `adapter/`. Transport `adapter_config.json`, `adapter_model.safetensors` and `student_adapter.json` when available. A known-model PEFT adapter without revision metadata is recorded as unverified for revision. The explicit `--allow-unverified-adapter` covers an adapter saved with an otherwise unidentifiable base path after the operator confirms its provenance. Adapter structure must be supported by the installed vLLM and match the pinned base. The adapter's training precision is separate from inference precision.

`dev30` follows the existing frozen, ordered 30-question manifest. `dev64` uses every frozen Dev row. `test` uses all 1,193 rows in `splits/test.jsonl` and requires explicit `--samples`. Confirm the team's Test sampling and reporting protocol before starting Test. The 4 samples used by online Reward are recorded in its own config. Offline and online use the same Prompt B, vLLM decoding parameters and Math-Verify grading. Offline assigns each request its seed plus the original split row index for stable resume. Online Reward continues to use its existing seed and output format.

`mean_sample_accuracy` divides correct completions by all completions. `any_correct_rate` is the observed share of questions with at least one correct completion at the selected sample count. The subject CSV uses the same measures within each subject. Token, truncation and timing statistics describe the recorded run. Question timing is a shared batch duration when batch size exceeds 1. Use `--batch-size 1` for generation time measured one question at a time. Timings exclude scoring and loading, and measure generation as observed by the worker.

Each committed batch is written atomically under `batches/`. Rerun the same command and output directory after a stop. Plans bind the dataset, checkpoint, source, engine settings and environment. Use a new directory when these change. `--stop-at` accepts Unix seconds and stops between batches. The export command runs on CPU and can rebuild partial results from committed batches after a process interruption. The archive contains the journals needed to continue the same run with the same inputs and compatible frozen environment.
