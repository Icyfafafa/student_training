# Handoff: adaptive teaching strategies

## Goal
Learn a small controller that picks how a frozen teacher writes training material for a small student: **worked solution**, **principle-first explanation** or **mistake-focused correction**. The reward is the student's improvement on new problems after a short LoRA update, with the teacher removed. Later: does the policy transfer to another student or subject?

## Decisions
- **Data:** MATH only (`EleutherAI/hendrycks_math`, 7 subjects, levels 1-5). Start with levels 3-4.
- **Models:** `Qwen/Qwen3-0.6B` (student) and `Qwen/Qwen3-1.7B` (proposed second student for transfer).
- **Teacher:** Luna through API credits generates the training material.
- **Training:** LoRA.

## Status
Done: a zero-shot baseline on a Mac. Not started: Luna generation, LoRA training, controller.

| MATH level (20 problems each) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 0.6B | 70% | 75% | 80% | 60% | 20% |
| 1.7B | 100% | 90% | 85% | 85% | 40% |

Settings: seed 0, train split, greedy, thinking off, 1,536 max new tokens. Subjects were mixed. Samples are small, so treat the scores as rough. At level 5, answers hit the token cap 3 times (0.6B) and 8 times (1.7B).

## Setup on the cluster
Copy `baseline.py`, `results/` and this file. Do **not** copy `.venv/`. `models/` and `data/` can be downloaded again.

**`baseline.py` will not run as is on a Linux cluster.** It uses MLX (`mlx_lm`), which was set up here for Apple Silicon. Assuming NVIDIA GPUs, replace `load` and `batch_generate` with Hugging Face Transformers or vLLM, and use PEFT for LoRA. This port has not been written or tested.

Suggested environment (untested on Linux; install the PyTorch build that matches the cluster's CUDA version):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch transformers peft accelerate datasets huggingface_hub pyarrow "math-verify[antlr4_13_2]"
```

Mac versions, for reference: transformers 5.24.1, math-verify 0.9.0, pyarrow 26.0.1.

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

## First tasks
1. Port `baseline.py`, and make it MATH only. Remove the GSM8K and DAPO sections of `build_samples`; `--n-gsm 0 --n-dapo 0` alone still downloads both datasets.
2. Rerun the baseline and compare with the table. Small differences from the Mac are expected. The sampled problems depend on the seed and sampling code, so check them against the `math_L*` rows in `results/`.
3. Run a larger baseline on levels 3-4, by subject.
4. Pilot one subject: generate all three formats for the same problems the student got wrong, train, and compare.

## Experiment rules (proposed)
- Keep training problems, controller reward problems (both from the train split) and final test problems (test split) separate. Exclude the 100 MATH baseline problems from the reward set.
- Match training tokens and steps across strategies.
- Controls: no training, MATH's own solutions, random strategy, best single strategy.
- Starting sizes: about 300 reward problems, 1,000 or more test problems, and LoRA runs with 200, 500 and 1,000 training problems. These are estimates to check in the pilot.
- Check Luna's final answers against the answer key.
- Report gains over controls, since the models may have seen MATH during their own training.

## Notes
- Grading: `is_correct` in `baseline.py` takes the last `\boxed{}` and compares it using math-verify. Reuse it.
- `results/*.jsonl` also contains GSM8K and DAPO rows. Their `correct` fields, and MATH's, reflect the latest grader.
- Keep API keys in environment variables, not in the project files.
