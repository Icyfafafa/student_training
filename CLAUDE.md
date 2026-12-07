# CLAUDE.md

Class project: learn a small controller that picks how a frozen teacher (Luna, via API) writes training
material for a small student (Qwen3-0.6B, later Qwen3-1.7B): math-only solution, principle-first
explanation, or mistake-focused correction. Reward = student improvement on new MATH problems after a
short LoRA update. Read [HANDOFF.md](HANDOFF.md) for goals, decisions, experiment rules and status.

## Layout
- `baseline.py` – vLLM zero-shot baseline on all of MATH (train + test), thinking off; `--data <jsonl>` runs on
  other problems instead (skips rows with a `reject` reason).
- `synthetic_counts.py` – from the synthetic pass@16 run (job 575749), writes `synthetic/pass16_counts.json`
  (correct out of 16 per problem, both models) and `synthetic/hard.jsonl` (0.6B under 50%). Tables are in
  `synthetic/pass16_summary.txt`. `hard` was selected on these samples, so measure 0.6B with fresh ones.
- `math_utils.py` – `load_math`, `last_boxed`, `is_correct` (math-verify): the grader to reuse everywhere.
- `make_splits.py` – builds `splits/` (levels 3-5, no geometry, no [asy], 0.6B pass rate < 50% over 16
  samples): `test` (MATH test), `reward` and `train_pool` (MATH train, disjoint); `teacher_pool` is now the same
  rows as `train_pool`. Use these files; don't draw new splits. `spot_check.py` prints random problems from them.
  Splits were selected on 0.6B's own samples, so measure 0.6B baselines/controls with fresh samples.
- `pass_counts.py` – writes `results/math_full/pass16_counts.json` (correct out of 16 per problem, both models)
  from the git-ignored raw pass@16 jobs 569213 (0.6B) and 569214 (1.7B).
- `teacher.py` – calls GPT-6 Luna (`gpt-6-luna`, high reasoning) with `prompts/{mathOnly,principle,mistake}.md`
  plus one `train_pool` problem; appends to `teacher_outputs/<format>.jsonl`. Costs money: ask before running
  it without `--dry-run`.
- `split_correct.py` – keeps only usable teacher rows in `teacher_outputs/<format>.jsonl` (others move to
  `teacher_outputs/rejected/`) and writes `splits/train_ready.jsonl` (usable in all three formats) and
  `splits/train_rerun.jsonl`. Train only on ids in `train_ready`; it grows after reruns. Rows with `regraded: true`
  were rejected by `is_correct` for formatting only (matrix row spacing, `M =`, trailing period, choice letter).
- `teacher_outputs/viewer.html` – browse the three teacher outputs next to the official solution, with API costs;
  `export_solutions.py` writes the `teacher_outputs/solutions.jsonl` it needs.
- `run_baseline.sbatch` – Slurm job: one vLLM process per allocated GPU (1-4), both models in turn.
- `summarize.py <job folder>` – merges shard outputs in `results/math_full/<jobid>/` and prints accuracy tables.
- `baseline_mlx.py` – original Apple-Silicon script, reference only.
- `results/` – earlier Mac baseline rows (GSM8K/MATH/DAPO). `results/math_full/` holds the full-MATH baseline (job 567710, 4 GPUs): `Qwen3-*.jsonl.gz` (read with `gzip -dc`, one row per problem with response/correct/truncated/n_tokens) and `summary.txt`. Per-job shard folders are git-ignored.
- `.venv/`, `models/`, `data/`, `logs/` are git-ignored; recreate them (see below).

## Environment (UCSB cluster, Slurm)
- GPU partition `gpu`: 14 nodes x 4 V100 32GB, mostly busy. Code must work with 1-4 GPUs, so scale by
  sharding over `CUDA_VISIBLE_DEVICES`, not by assuming 4 GPUs.
- V100 has no bf16: use float16. vLLM is pinned to 0.10.2 because 0.20+ dropped V100 (sm_70).
- On V100, vLLM's V1 engine (FlexAttention) ran at ~5 tok/s; the sbatch defaults to the V0 engine (`VLLM_USE_V1=0`).
- Setup: `conda create -p .venv python=3.12`, then `.venv/bin/pip install "vllm==0.10.2" "transformers==4.56.2"
  huggingface_hub pyarrow "math-verify[antlr4_13_2]"` (vLLM 0.10.2 breaks on transformers 5.x). Models are downloaded with `snapshot_download` at
  the revisions in HANDOFF.md; MATH goes to `data/hendrycks_math`. Compute nodes run offline
  (`HF_HUB_OFFLINE=1`), so download on the login node.
- Run `sbatch --gres=gpu:v100:N run_baseline.sbatch [--limit 200]`. Extra args go to `baseline.py`. `--n-samples 16` gives
  pass@16 (one row per sample, full response kept); `MODELS=...` picks models; `OUT=<folder>` resumes a timed-out job
  (same GPU count). Thinking is off, so `response` is the step-by-step solution, not a separate reasoning trace.
- Qwen non-thinking sampling: temperature 0.7, top_p 0.8, top_k 20, min_p 0. Avoid greedy; if outputs
  repeat, raise `--presence-penalty` (0-2).

## Rules
- Ask before submitting Slurm jobs or pushing to git; the user runs those.
- Keep code simple and short; this is basic stuff, don't over-engineer.
- Keep train problems, controller reward problems and final test problems separate (HANDOFF.md).
- The API key lives only in `.env` (git-ignored). Never read, print, copy or commit `.env`; never put keys in
  any other file.
