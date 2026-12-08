# Adaptive Teaching Strategies for Small-Model Reasoning

**CS 291K Research Project**
**By**: Vigyan Sahai, Sofija Dimitrijevic, Bingyu Yang, Divya Subramonian

**Main Idea**: A frozen teacher model writes training material for a small student model, and a learned **controller** decides which *style* of material the teacher should write. The controller is rewarded by how much the student improves on new MATH problems after a short LoRA update.

## Motivation

Distilling a large model into a small one usually means training the student on the teacher's solutions. But a teacher can explain the same problem in many ways, and it is not obvious which helps a small model learn most. Is it better to show a rigorous worked solution, to explain the general principle first, or to point out the mistakes students usually make? The answer may also depend on the topic: counting problems may need a different style than
algebra.

We treat this as a decision problem. A small controller picks a teaching style per subject, the student trains on material in that style, and the student's measured improvement is the reward. The questions we want to answer:

1. Does the choice of teaching style measurably change how much a small student learns?
2. Can a simple controller find the best style per subject faster than trying every option equally?

## Approach

```
 MATH train problem ──► Teacher (GPT-6 Luna) ──► material in one of 3 styles ──┐
                                                                                ▼
 Controller (Thompson sampling, per subject) ── picks style ──► LoRA update of Qwen3-0.6B
          ▲                                                                     │
          └──────── reward = change in accuracy on held-out reward problems ◄───┘
```

**The three teaching styles** (prompts in [prompts/](prompts/)). Each is a full solution ending in `\boxed{}`:

| Style | What the teacher writes |
|---|---|
| `mathOnly` | A rigorous, proof-style solution that shows every calculation. |
| `principle` | Starts with the general method for this type of problem, then explains each formula and how it applies. |
| `mistake` | A step-by-step solution that warns about common errors at the step where each would happen. |

**Controller** ([controller.py](controller.py)). A Thompson-sampling bandit with one arm per (subject, style).
Subjects take turns, one per round. In each round:

1. pick a style for the subject by Thompson sampling;
2. take that subject's next `--n` problems from `train_ready`, written in that style (the k-th round of a subject
   uses the same problems whatever the style, so styles are compared on equal problems);
3. train the student's LoRA adapter on them;
4. grade the student on that subject's 60 reward problems (4 samples each);
5. reward = the accuracy change since that subject's previous round. The adapter keeps training across rounds, so comparing with the untrained student would credit each round with all earlier training;
6. update the policy and append one line to `log.jsonl`.

**Controls.** These go through the same loop, problems and training, so only the choice of style differs
(`--policy`):

| Policy | Meaning |
|---|---|
| `thompson` | the controller |
| `fixed:<style>` | always the same style (best single style) |
| `random` | a random style each round |
| `official` | MATH's own human-written solutions |
| `none` | no training, which shows how noisy one measurement is |

## Data

All data is MATH ([EleutherAI/hendrycks_math](https://huggingface.co/datasets/EleutherAI/hendrycks_math)). We keep levels 3-5, drop geometry and problems with `[asy]` diagrams, and keep only problems Qwen3-0.6B solves **less than half the time** over 16 samples, so there is room to improve. Near-duplicate problems are removed across splits.

| File in `splits/` | Source | Problems | Used for |
|---|---|---|---|
| `train_pool.jsonl` | MATH train | 2,100 | problems the teacher writes material for |
| `train_ready.jsonl` | subset of `train_pool` | 1,884 | problems with usable material in **all three** styles; train only on these |
| `train_rerun.jsonl` | rest of `train_pool` | 216 | problems to request from the teacher again |
| `reward.jsonl` | MATH train | 360 (60 per subject) | the controller's reward |
| `dev.jsonl` | MATH test, not in `test` | 64 | tuning the student's training setup and pilot runs |
| `test.jsonl` | MATH test | 1,193 | final evaluation only |

Train, reward and test problems never overlap. The six subjects are algebra, counting & probability, intermediate algebra, number theory, prealgebra and precalculus. The splits were picked using 0.6B's own samples, so always measure 0.6B baselines with **fresh** samples, not the stored pass rates.

**Teacher material** (`teacher_outputs/<style>.jsonl`). A teacher output is kept only if it has a `<solution>` block and its final answer matches the MATH answer key:

| Style | Kept | Rejected |
|---|---|---|
| `mathOnly` | 1,947 | 171 |
| `principle` | 2,021 | 79 |
| `mistake` | 2,007 | 93 |

### 1. Baselines (GPU, Slurm)

```bash
sbatch --gres=gpu:v100:4 run_baseline.sbatch                       # one sample per problem, both models
MODELS=Qwen3-0.6B sbatch --gres=gpu:v100:4 --time=08:00:00 run_baseline.sbatch --n-samples 16 --chunk-size 250
python summarize.py results/math_full/<jobid>                       # accuracy tables
python pass_counts.py                                               # -> results/math_full/pass16_counts.json
```

The scripts work with 1-4 GPUs. `OUT=<folder>` resumes a job that timed out (use the same GPU count). Set
`JOBS` in `pass_counts.py` to your pass@16 job folders.

### 2. Splits

```bash
python make_splits.py          # -> splits/test, reward, train_pool (seed 0)
```

Don't redraw the splits for this project. The committed files are the ones all results use.

### 3. Teacher material (**costs API credits**)

Needs `OPENAI_API_KEY` in a git-ignored `.env`. Never commit it.

```bash
python teacher.py --prompt principle --n 3 --dry-run                # see the request, no API call
for p in mathOnly principle mistake; do python teacher.py --prompt $p --n 2100; done
python split_correct.py                                             # keep usable rows -> splits/train_ready.jsonl
```

Rerunning `teacher.py` only requests problems that are missing, so after `split_correct.py` it fills in rejected ones. Run `split_correct.py` again afterwards. `python export_solutions.py` then lets you browse everything in `teacher_outputs/viewer.html`.