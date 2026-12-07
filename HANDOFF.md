# Handoff: adaptive teaching strategies

## Goal
Learn a small controller that picks how a frozen teacher writes training material for a small student: **math-only solution**, **principle-first explanation** or **mistake-focused correction**. The reward is the student's improvement on new problems after a short LoRA update, with the teacher removed. Later: does the policy transfer to another student or subject?

## Decisions
- **Data:** MATH only (`EleutherAI/hendrycks_math`, 7 subjects, levels 1-5). Start with levels 3-4.
- **Models:** `Qwen/Qwen3-0.6B` (student) and `Qwen/Qwen3-1.7B` (proposed second student for transfer).
- **Teacher:** Luna through API credits generates the training material.
- **Training:** LoRA.

## Status (2026-12-07)
- **Baseline:** both models on all of MATH, in `results/math_full/` (overall 51.3% for 0.6B, 72.1% for 1.7B).
- **Splits:** `splits/` holds `train_pool` (2,100), `reward` (360) and `test` (1,193).
- **Luna material:** `train_ready` has 1,884 problems with all three formats usable.
- **Controller:** initial code on the `controller` branch, tested with a fake student only. The LoRA backend (`lora_accuracy` in `student.py`) is not written.
- **Synthetic problems:** 1,527 written by Claude Sonnet 5.5 (below); 1,359 of them are in `synthetic/hard.jsonl` (0.6B solves under 50%). Not used for training yet.

## Synthetic problems
`generate.py` calls the Claude Code CLI on a Claude subscription (no API key). Each `train_pool` problem seeds one new problem of the same subject and level. A second Sonnet call solves it without seeing the answer, and it is kept only if the two answers match and it is not an exact copy (ignoring spacing and punctuation) of an existing problem. Test and reward problems are never seeds.

`synthetic/claude-sonnet-5-5.jsonl` has 1,553 rows. **Use only rows with `"reject": null`** (1,527; 21 had differing answers, 5 were ill-posed). Fields include `question`, `gold`, `solution` (Sonnet's), `seed_id`, `subject` and `level` (the seed's level, not measured).

| Subject | Kept |
|---|---|
| intermediate_algebra | 539 |
| number_theory | 266 |
| counting_and_probability | 241 |
| precalculus | 225 |
| algebra | 175 |
| prealgebra | 81 |

Limits of this data:
- **Answers are not a verified key.** Both calls are the same model and can share a mistake.
- **Many are close to their seed:** by text similarity, 408 are over 80% and 172 over 90%. Consider dropping the closest ones.
- **Difficulty is unchecked** for all but the pilot below. `train_pool` only has problems 0.6B solves less than half the time.
- 547 seeds are unused. To continue: `python generate.py --n 2100` (resumes; `--variants K` allows more than one per seed).

**Difficulty pilot** (`check_difficulty.py`, Qwen3-0.6B, 16 samples, MLX on a Mac): 30 problems from the same 15 seeds, half written by Sonnet and half by Haiku 5.5. 27 were under 50% (Sonnet 13/15, Haiku 14/15). The Mac was not compared against the cluster's vLLM pass rates. Responses are in `synthetic/qwen0.6b_samples.jsonl`; the Haiku problems are in `synthetic/claude-haiku-5-5.jsonl`.

## Setup on the cluster
See `CLAUDE.md` for the environment and how to run the baseline.

Download the models and MATH, pinned to the revisions seen during setup. Run from the project folder, ideally on storage that compute nodes can read (about 5.5 GB):

```python
from huggingface_hub import snapshot_download

snapshot_download("Qwen/Qwen3-0.6B", local_dir="models/Qwen3-0.6B",
                  revision="c1899de289a04d12100db370d81485cdf75e47ca")
snapshot_download("Qwen/Qwen3-1.7B", local_dir="models/Qwen3-1.7B",
                  revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
snapshot_download("EleutherAI/hendrycks_math", repo_type="dataset", local_dir="data/hendrycks_math",
                  revision="main")
```

The MATH revision was not recorded, so it uses `main`. Note the commit you get. If compute nodes have no internet, download on the login node.

## Next tasks
1. Done: pass@16 on the kept synthetic problems (`synthetic/pass16_summary.txt`); pass@1 is 15.0% for 0.6B and 41.6% for 1.7B.
2. Have Luna write the three formats for `synthetic/hard.jsonl` and reject answer mismatches, which also checks Sonnet's answers. `teacher.py` and `split_correct.py` only read `train_pool`, so they need a change. Costs API credits.
3. Write the LoRA backend and pilot one subject.

## Experiment rules (proposed)
- Keep training problems, controller reward problems (both from the train split) and final test problems (test split) separate. Exclude the 100 MATH baseline problems from the reward set.
- Match training tokens and steps across strategies.
- Controls: no training, MATH's own solutions, random strategy, best single strategy.
- Starting sizes: about 300 reward problems, 1,000 or more test problems, and LoRA runs with 200, 500 and 1,000 training problems. These are estimates to check in the pilot.
- Check Luna's final answers against the answer key.
- Report gains over controls, since the models may have seen MATH during their own training.

## Notes
- Grading: `is_correct` in `math_utils.py` takes the last `\boxed{}` and compares it using math-verify. Reuse it.
- `results/*.jsonl` also contains GSM8K and DAPO rows. Their `correct` fields, and MATH's, reflect the latest grader.
- Keep API keys in environment variables, not in the project files.
