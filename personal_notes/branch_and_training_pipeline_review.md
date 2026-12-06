# Git 分支与学生训练流程审查

审查日期为 2026-12-04（美国太平洋时间）。以本地 `main` 的 `6690fcb` 为比较基准，同时核对已配置的 `origin` 和 `upstream`。远端分支列表由 `git ls-remote --symref <remote> HEAD 'refs/heads/*'` 直接确认，返回的提交与本地跟踪引用一致。

**结论。** 找到了 `upstream/data-splits`。它实现的是 MATH 题目划分、评分函数抽取与抽检，两个开发提交已合入本地 `main`。教师生成脚本和三份 Prompt 来自之后的主线提交。四个实际分支快照中均无已提交的教师生成材料、学生训练入口或 Controller 实现。当前能确认的是零样本评估、现成题集和教师生成接口；学生训练样本、loss 范围及训练后评估协议仍需确定。

本文的 **仓库事实** 指提交、代码或数据产物可直接验证的内容，**项目计划** 指说明文件提出的做法，**推断** 指当前接口可能如何衔接，**待确认** 指尚无实现或需查看仓库外材料的内容。历史定位采用 `<ref>:<path>:<行号>`，可用 `git show <ref>:<path>` 直接查看。

## 1. 本地和远程分支

时间是 tip commit 的 committer 时间（PST，UTC−08:00）。Git 分支引用没有这里可核实的远端最后推送时间。

| 位置 | 分支 | 最新 commit | 更新时间（PST） | 最新改动 |
| --- | --- | --- | --- | --- |
| 本地 | `main`（当前工作分支） | `6690fcb` | 2026-12-03 23:53:08 | 为原则解释、错误纠正分别明确最终输出名称。 |
| 远端 `origin` | `origin/main` | `cd95f93` | 2026-12-03 23:51:23 | 加入带 `<solution>` 和 boxed 答案要求的模板，以及提取和判分。 |
| 远端 `upstream` | `upstream/main` | `6690fcb` | 2026-12-03 23:53:08 | 与本地 `main` 指向同一提交。 |
| 远端 `upstream` | `upstream/data-splits` | `daa5eb5` | 2026-12-03 21:39:04 | 提交原始四份 MATH 题目池。 |

本地只有 `main`。两个远端的默认分支均为 `main`，本地的 `origin/HEAD → origin/main` 是符号引用。依据为 `git for-each-ref refs/heads refs/remotes`、对两个远端的 `git ls-remote`，以及 `git log / git show`。

### data-splits 原本交付的内容

**仓库事实。** 该分支从 `58079b1` 起新增两个提交。`8718d60` 新增 `make_splits.py`、`math_utils.py`、`spot_check.py`，并修改 `baseline.py`，把 MATH 加载和判分改为共用 helper。`daa5eb5` 新增 `splits/{reward,test,train_pool,teacher_pool}.jsonl`。按 `git diff --name-status 58079b1..upstream/data-splits` 核对，累计新增 7 个文件、修改 1 个、删除 0 个。主要实现位置为 `upstream/data-splits:make_splits.py:18–101`、`upstream/data-splits:math_utils.py:11–47`、`upstream/data-splits:baseline.py:14–16,37–42,57–69`、`upstream/data-splits:spot_check.py:10–24`。

历史上 `de8dcd0` 合入该分支，`7150ba0` 再把这条历史并入当前主线。`git merge-base main upstream/data-splits` 返回 `daa5eb5`，`git rev-list --left-right --count main...upstream/data-splits` 返回 `9 0`。因此该分支上没有尚未纳入当前 `main` 的提交。

### 当前各分支与 main 的文件差异

下表按 `git diff --name-status main <ref>` 的方向列出。表中的「缺少」表示另一快照没有该文件，这些文件大多来自 `main` 后续新增。

| 比较对象 | 新增、修改或缺少的文件 | 变更含义 |
| --- | --- | --- |
| `upstream/main` | 无差异。 | 与本地 `main` 同一提交。 |
| `origin/main` | 修改 2 个文件。`prompts/mistake.md`、`prompts/principle.md` 均只差第 3 行。无新增或缺少。 | 两份模板的第 3 行仍都写 `final worked solution`。本地 `main` 将其分别改为 `final mistake-focused correction` 和 `final principle-first explanation`。生成器和 schema 相同，`workedSolution.md` 相同。 |
| `upstream/data-splits` | 新增 0 个。修改 10 个。`.gitignore`、`CLAUDE.md`、`baseline.py`、`make_splits.py`、`run_baseline.sbatch`、`summarize.py` 和 4 份 `splits/*.jsonl`。缺少 7 个。`.claude/settings.json`、`pass_counts.py`、3 份 `prompts/*.md`、`results/math_full/pass16_counts.json`、`teacher.py`。 | 分支使用早期划分和单次 baseline。主线后来加入多样本和续跑、基于 16 次结果的筛题、题面去重、教师生成及密钥相关配置。`math_utils.py`、`spot_check.py` 与当前 `main` 内容相同。 |

重点位置为 `upstream/data-splits:baseline.py:21–34,49–69` 与 [main:baseline.py:22–36,47–80](../baseline.py#L22)，`upstream/data-splits:summarize.py:7–21` 与 [main:summarize.py:13–39](../summarize.py#L13)，以及 `origin/main:prompts/{mistake,principle}.md:3` 与 [main 的 mistake 模板](../prompts/mistake.md#L3)、[main 的 principle 模板](../prompts/principle.md#L3)。

### 划分规则与产物差异

| 项目 | `upstream/data-splits` | 本地 `main`、`origin/main`、`upstream/main` |
| --- | --- | --- |
| 题目过滤 | Level 3–4，排除 geometry 与含 `[asy]` 的题面，默认保留 precalculus。两模型的历史一次采样正确标记附到行上。 | Level 3–5，保留相同学科和题面条件，再要求 0.6B 16 次采样中答对少于 8 次。 |
| 基础划分 | 按学科与 seed 0 从原始 test 取最多 200 题，从原始 train 取最多 60 道非 Mac 基线题作 reward，其余合格 train 进 train_pool。 | 延续同一结构，过滤后先对归一化题面去重再抽样。 |
| 题量 | test 1,183，reward 360，train_pool 2,456，teacher_pool 1,069。 | test 1,193，reward 360，train_pool 2,100，teacher_pool 2,100。 |
| `teacher_pool` | 选自 `train_pool`，仅保留单次 0.6B 基线的 `correct_0.6b is False` 行。 | 与 `train_pool` 文件逐字节相同。该候选训练池已通过 0.6B 多样本阈值，教师脚本直接读 `train_pool`。 |
| 数据字段 | `id, split, subject, level, question, gold, correct_0.6b, correct_1.7b`。 | 增加 `passrate_0.6b`、`passrate_1.7b`。 |

代码依据为 `upstream/data-splits:make_splits.py:18–71,81–86` 与 [main:make_splits.py:21–86](../make_splits.py#L21)、[main:teacher.py:39–49](../teacher.py#L39)。数量由两个提交的 JSONL 逐行核对。按 ID、去首尾空白的题面和当前主线归一化规则核对，两个 tip 各自的 test/reward/train_pool 两两均无交集。历史主线中间提交 `ea806a8` 曾把同一道归一化题面放进 reward 和 train_pool（分别为 `train/precalculus/624`、`train/precalculus/138`），`9aeb862` 修复了该问题。历史分支的断言只检查集合之间的精确文本和 ID，当前主线增加了归一化检查。 [main:make_splits.py:38–40,57–59,97–102](../make_splits.py#L97)

## 2. 教师生成代码、Prompt 和数据

### 实现在哪个分支

`upstream/data-splits` 只有题目池和数据划分逻辑，策略名称出现在 `upstream/data-splits:HANDOFF.md:3–10,55–63`，树中没有生成器或 Prompt 文件。主线 `0ebff43` 加入 `teacher.py` 和初始空模板，`cd95f93` 填入模板并实现 `<solution>` 提取和判分，`6690fcb` 调整两份模板的末段策略名称。当前三个 main 快照均可看到生成器，`origin/main` 与本地或上游 `main` 的差异仅为上一节所述两行。 [main:teacher.py:29–94](../teacher.py#L29)

### 三份实际 Prompt

以下是本地 `main` 与 `upstream/main`（`6690fcb`）模板的正文。脚本将模板尾部空白去掉，再追加空行、`Problem:` 和一道题面。 [main:teacher.py:39–54](../teacher.py#L39)

**workedSolution**。逐步给出覆盖题目各个细节的完整示范解。 [main:prompts/workedSolution.md:1–6](../prompts/workedSolution.md#L1)

```text
You are a teacher. For the following problem, please solve it and then output the solution in a worked step by step solution that goes over every single detail of the problem.

Please solve the problem first, then analyze your solution for notes to make for each step, and then output the final worked solution.

Put your final output between <solution> and </solution> tags, using each tag exactly once.
End the solution, inside the tags, with the final answer in \boxed{}.
```

**principle**。讲述有关的通用公式或原理，以及它们如何用于各个具体步骤。 [main:prompts/principle.md:1–6](../prompts/principle.md#L1)

```text
You are a teacher. For the following problem, please solve it and then output the solution in a step by step solution that goes over the solution in a principle-first explanation. You should reference general formulas used in the solution and inform the reader how they work and tie into the solution.

Please solve the problem first, then analyze your solution for notes to make for each step, and then output the final principle-first explanation.

Put your final output between <solution> and </solution> tags, using each tag exactly once.
End the solution, inside the tags, with the final answer in \boxed{}.
```

**mistake**。先求解，再列举常见错误并给出逐步提醒。教师自行设想常见错误，现有请求中没有学生实际作答。 [main:prompts/mistake.md:1–6](../prompts/mistake.md#L1) · [main:teacher.py:53–64](../teacher.py#L53)

```text
You are a teacher. For the following problem, please solve it and then output the solution in a step by step fashion. You should think of some common mistakes that are made when solving the problem and list them and warn the reader not to do so.

Please solve the problem first, then analyze your solution for notes to make for each step, and then output the final mistake-focused correction.

Put your final output between <solution> and </solution> tags, using each tag exactly once.
End the solution, inside the tags, with the final answer in \boxed{}.
```

### 生成参数与输出格式

| 环节 | 实际实现 |
| --- | --- |
| 输入与选题 | `--prompt` 一次指定一种策略。生成器从 `splits/train_pool.jsonl` 读取，按可选 `--subject` 筛选，以 `--seed`（默认 0）打乱，选前 `--n` 条（默认 1）。三次使用相同题池、学科、seed 和数量会选到相同 ID，输出行顺序可因并发完成顺序不同。 |
| API 参数 | `OpenAI().responses.create(model="gpt-6-luna", reasoning={"effort": "high"}, input=...)`。请求正文只有模板加题面；无显式 temperature、top-p、最大输出 token 数或 API 随机种子。`--workers` 默认 8，SDK 设置 `max_retries=5`、`timeout=900`。`--dry-run` 只打印第一条待请求内容。 |
| 解析与判分 | 只处理 API 状态为 `completed` 的结果。`response` 保存 `resp.output_text`；`solution` 是正则提取的标签正文。提取到非空正文及 boxed 答案时，`is_correct(gold, solution)` 产生布尔值，其他情况保存 `null`。正则用贪婪匹配，未独立验证标签只出现一次。 |
| 文件与 schema | 写到 `teacher_outputs/<format>.jsonl`，一行含 `id, subject, level, question, gold, format, model, effort, request, response, solution, correct, usage`。每个格式按已写入 ID 跳过，异常和未完成请求可重跑。判错或格式异常但已经写入的 ID 也会被跳过，需要另行处理。 |

依据为 [main:teacher.py:19–64](../teacher.py#L19)、[main:teacher.py:66–90](../teacher.py#L66)、[main:math_utils.py:11–34](../math_utils.py#L11)。四个实际分支的提交树都没有 `teacher_outputs/`、已跟踪 Luna 样本或转换好的 SFT 数据，当前工作树也未见该目录。历史作业是否已在组员机器上生成、清洗或共享，需要另行确认。代码中存在上述路径和格式定义。

历史分支 `upstream/data-splits:splits/teacher_pool.jsonl:2` 是一条真实的**候选题**，显示了该文件能提供的字段。

```json
{
  "id": "train/algebra/771",
  "split": "train",
  "subject": "algebra",
  "level": "Level 4",
  "question": "If $\\lceil{\\sqrt{x}}\\rceil=15$, how many possible integer values of $x$ are there?",
  "gold": "29",
  "correct_0.6b": false,
  "correct_1.7b": true
}
```

### 人工标准解答目前怎样使用

- **仓库事实。** `load_math()` 从原始 MATH Parquet 的参考解字段 `solution` 提取最后一个 `\boxed{...}` 作为 `gold`，保留题面和标签，输出行没有完整参考解。这个逻辑在 `upstream/data-splits:math_utils.py:37–47` 及各 main 快照相同。学生 baseline 和教师生成完成后的评分使用 `gold` 比较最终答案。教师请求不包含 `gold`、完整标准解答或学生错误轨迹。 [main:math_utils.py:37–47](../math_utils.py#L37) · [main:baseline.py:71–80](../baseline.py#L71) · [main:teacher.py:53–64,79–87](../teacher.py#L53)
- **项目计划。** 交接将 MATH 原始参考解作为拟议对照之一。若实施，需要取回与题目 ID 匹配的 Parquet 快照中的完整 `solution`，并按组内确认的样式构造该对照的训练数据。代码当前没有这一转换。 [main:HANDOFF.md:36–49,57–63](../HANDOFF.md#L36)

## 3. 学生训练方法与样本构造

| 议题 | 能确认的状态 |
| --- | --- |
| 微调代码、配置和产物 | **仓库事实。** 四个实际分支均无学生训练入口、SFT/LoRA 配置、训练 checkpoint、adapter 或训练日志。现有 `baseline.py` 调用 `LLM.chat` 并记录输出，`run_baseline.sbatch` 调度推理分片。见 `upstream/data-splits:baseline.py:49–72`、[main:baseline.py:62–84](../baseline.py#L62)、[main:run_baseline.sbatch:31–43](../run_baseline.sbatch#L31)。 |
| SFT、LoRA 或其他训练方式 | **项目计划。** `HANDOFF.md` 写明计划使用 LoRA，并提及 PEFT，说明中也提出短程更新、匹配训练 tokens 和 steps。**待确认。** 是否采用 SFT 目标、对应训练框架、是否保留其他训练控制和实际配置均未落实。见 `upstream/data-splits:HANDOFF.md:6–13,25–31,55–63` 与 [main:HANDOFF.md:6–13](../HANDOFF.md#L6)、[main:HANDOFF.md:55–63](../HANDOFF.md#L55)。 |
| 教师材料是学生输入还是训练目标 | **仓库事实。** 生成器明确把标签内 `solution` 视为教学材料，保留 `question` 与原始记录，但没有训练 dataset 或 collator 读取这些字段。**推断。** 把 `question` 和 `solution` 配成输入与监督目标是一种可能的实现，当前没有证据表明组内已选择这项接口。见 [main:teacher.py:79–87](../teacher.py#L79)。 |
| 样本构造与 loss | **待确认。** 没有已落地的 chat template、role 映射、输出标签保留规则、数据过滤/配对规则、tokenization/packing 或 `labels`/loss mask。无法确定 loss 覆盖整段序列、assistant 标签内解答，还是其他片段，也无法确认最终答案与解释的权重。当前 `is_correct` 是离散最终答案评分函数。见 [main:math_utils.py:24–34](../math_utils.py#L24)、[main:teacher.py:79–87](../teacher.py#L79)。 |

## 4. 从基线到 Controller 的实验流程

| 阶段 | 输入、实际处理与输出 | 状态及下一阶段 |
| --- | --- | --- |
| **初始学生评估** | 本地 Qwen3-0.6B、Qwen3-1.7B 快照和原始 MATH Parquet。vLLM 关闭 thinking，让模型独立解题，按最后一个 boxed 答案判分，写每次响应、正确标记、截断与 token 数。数据分支为单样本版本；主线支持多次采样、续跑和 pass@k。 | **已实现且有结果。** 一次采样归档和 16 次正确计数供划分。原始 16 次响应分片没有提交。见 `upstream/data-splits:baseline.py:37–72`、[main:baseline.py:27–84](../baseline.py#L27)、[main:pass_counts.py:10–23](../pass_counts.py#L10)、[main:summarize.py:19–39](../summarize.py#L19)。 |
| **划分题目** | 根据原始划分、难度、学科和历史 baseline 筛题。当前主线从原始 train 得到 2,100 条训练候选和 360 条 reward，另从原始 test 取 1,193 条 test。 | **已实现且有文件。** `train_pool` 进入教师生成，reward 留给拟议 Controller，test 留作最终独立评估。见 `upstream/data-splits:make_splits.py:26–86`、[main:make_splits.py:30–101](../make_splits.py#L30)。 |
| **教师生成** | 从 `train_pool` 选题，一次跑一种模板，请求 GPT-6 Luna，抽出 `solution` 并记录答案评分。三种策略可以针对同一批题生成材料。 | **生成器已实现，产物未见。** 下一步要交付三份版本明确、可按 `id` 配对的材料。见 [main:teacher.py:39–90](../teacher.py#L39)。 |
| **固定策略学生训练** | 拟将三种材料接入同一学生训练流程，从共同初始权重分别独立更新。具体训练输入、监督目标、loss 和 checkpoint 约定待定。 | **训练实现待补。** LoRA 是项目计划。固定策略比较不依赖 Controller。见 [main:HANDOFF.md:55–63](../HANDOFF.md#L55)、[main:teacher.py:79–87](../teacher.py#L79)。 |
| **训练后学生独立评估** | 拟移除教师，由更新后的学生在冻结的新题和统一评估条件下作答，比较与未更新学生的差异。现有判分与 pass@k 公式可复用。 | **评估编排待补。** `baseline.py` 总是先读全量 MATH，无留出 JSONL 参数，也未实现基座与 adapter 联合加载。需适配训练产物和固定评估题集。0.6B 正式前测应使用新采样，避免复用参与筛题的旧 16 次样本。见 [main:baseline.py:22–42,62–80](../baseline.py#L22)、[main:summarize.py:19–39](../summarize.py#L19)、[main:CLAUDE.md:11–16](../CLAUDE.md#L11)。 |
| **Controller 策略选择** | 计划由 Controller 选择三种教师动作之一，用生成或准备好的材料短程更新学生，再根据其在新题上的提升反馈策略。长期问题是这套策略能否迁移到另一学生或学科。 | **计划。** 当前无 Controller 状态、特征、动作粒度、reward 精确定义或更新代码。`splits/reward.jsonl` 是留出的题目，文件中没有已计算的 Controller reward。最终 test 与策略训练分开。见 `upstream/data-splits:HANDOFF.md:3–10,55–63` 与 [main:HANDOFF.md:3–10](../HANDOFF.md#L3)、[main:HANDOFF.md:55–63](../HANDOFF.md#L55)。 |

## 5. 环境、GPU 脚本和模型配置差异

- **data-splits 的分支增量。** 没有新增环境文件、训练作业脚本、模型配置或依赖锁。抽出的 `math_utils.py` 和划分脚本使用已有 PyArrow 与 math-verify，`spot_check.py` 使用标准库。原有 `run_baseline.sbatch` 延续 V100、Conda `./.venv`、`HF_HUB_OFFLINE=1` 和 vLLM V0 设置。见 `upstream/data-splits:math_utils.py:1–5`、`upstream/data-splits:make_splits.py:7–16`、`upstream/data-splits:spot_check.py:5–8`、`upstream/data-splits:run_baseline.sbatch:8–40`、`upstream/data-splits:CLAUDE.md:17–28`。
- **主线增量。** `run_baseline.sbatch` 增加 `MODELS`、`OUT` 可覆盖设置和多样本示例；教师入口新增 `openai` 与 `python-dotenv` 的使用。`.gitignore` 忽略 `.env`，`.claude/settings.json` 禁止对应工具读取该文件。仍无可复现训练的依赖锁或容器定义。`origin/main` 与其他 main 快照在环境文件上没有差异。 [main:run_baseline.sbatch:2–8,22–35](../run_baseline.sbatch#L22) · [main:teacher.py:19–22,58–64](../teacher.py#L19) · [main:.gitignore:7–10](../.gitignore#L7) · [main:.claude/settings.json:1–5](../.claude/settings.json#L1)
- **模型与已记录环境。** 各分支的 `HANDOFF.md` 保持 0.6B 与 1.7B 两个 Hugging Face 模型快照记录。当前集群 baseline 文档仍为 Python 3.12、vLLM 0.10.2、Transformers 4.56.2；这几个版本对应推理环境。详细的 GPU 和 Kaggle T4 条件已记录在 [GPU 环境与远程平台准备](gpu_environment_review.md)。 [main:HANDOFF.md:36–49](../HANDOFF.md#L36) · [main:CLAUDE.md:26–39](../CLAUDE.md#L26)

## 6. 开始写学生训练代码前的交接清单

1. **教师材料。** 确认三种 JSONL 是否已在仓库外生成、路径和权限、Prompt 提交、实际 API 返回的模型版本，以及共同可用 ID、覆盖学科和缺失/错答处理。确定是否需要继续用教师自拟常见错误，或让组员提供新的真实学生错误数据。现有生成器支持按 ID 对齐和答案评分，缺少材料承验流程。 [main:teacher.py:39–90](../teacher.py#L39)
2. **确定数据接口和 loss。** 需要一条团队同意的真实训练样本作为格式契约，明确问题、教学内容与答案分别放在哪个角色或字段，使用哪个 chat template，哪些 token 计入 loss，标签或异常输出怎么处理。若做原始 MATH 解答对照，还需同版本 Parquet。 [main:teacher.py:79–87](../teacher.py#L79) · [main:math_utils.py:37–47](../math_utils.py#L37) · [main:HANDOFF.md:57–63](../HANDOFF.md#L57)
3. **确认学生初始化、训练实现与运行环境。** 确认本轮是否只做 0.6B、共同的权重/tokenizer revision、LoRA 计划与实际训练目标如何对接、采用哪个训练框架、怎样记录每次独立运行及保存可评估产物。训练入口、配置、依赖清单和远端启动方式仍需交付。 [main:HANDOFF.md:6–10,25–49](../HANDOFF.md#L6) · [main:CLAUDE.md:26–39](../CLAUDE.md#L26)
4. **确认评估和 Controller 边界。** 明确开发验证集、reward 和最终 test 各自用途，是否需要重新采样基础学生，统一评估题集、推理选项与指标。固定策略训练与 Controller 先做哪一步、是否共享材料、怎样记录短程更新前后的 reward，由组内确定。 [main:CLAUDE.md:11–16](../CLAUDE.md#L11) · [main:HANDOFF.md:55–63](../HANDOFF.md#L55)
5. **现在可独立准备的内容。** 用当前划分、`teacher.py` 输出 schema、`math_utils.is_correct()` 和 `summarize.py` 确定题目 ID、评分和汇总所需字段；先检查现有数据与模型版本，不必等待 Controller。训练格式和 loss 的决策仍需获得以上交接信息。 [main:teacher.py:79–87](../teacher.py#L79) · [main:math_utils.py:24–34](../math_utils.py#L24) · [main:summarize.py:19–39](../summarize.py#L19)
