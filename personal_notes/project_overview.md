# Bandit Teacher 项目梳理

审阅范围为当前工作树 `main`（`6690fcb`），日期 2026-12-04。根目录没有 `README.md`，项目说明主要见 [HANDOFF.md](../HANDOFF.md#L3) 和 [CLAUDE.md](../CLAUDE.md#L3)。本文阅读了当前提交的代码、配置和说明，并用 Python 标准库遍历全部已提交的 JSONL、压缩 JSONL 和计数文件，在内存中复算结果与划分。原始 Parquet、模型权重、远端作业目录与日志未随当前快照提供。本次没有运行模型推理、教师 API、训练或 Slurm 作业。

状态标记使用 **已实现**（有代码）、**已产出/复核**（有数据或结果文件）、**文档计划**（交接文档中的目标或建议）、**推断**（基于代码行为推导）、**待确认**（当前工作树缺少证据）。有生成脚本与有实际产物是两个独立的判断。

## 1. 研究目标与当前进度

研究目标是让一个小型 Controller 为冻结的教师选择教学策略。教师用 worked solution、principle-first explanation 或 mistake-focused correction 生成材料，小型 Qwen3 学生使用材料短程更新，移除教师后独立做新题。学生表现提升是拟用于 Controller 的 reward。后续问题包括策略能否迁移到另一个学生或其他学科。交接文档把 LoRA 写为拟用的训练方式，仓库中尚无对应实现。见 [HANDOFF.md:3–10](../HANDOFF.md#L3)、[CLAUDE.md:3–6](../CLAUDE.md#L3)。

对你负责的固定策略比较，关键是让三份学生分别从同一初始 checkpoint 出发，每份只接收一类教学材料，再使用相同条件测量各自的提升。已有题目池和评分逻辑可直接支撑数据对齐与评分。当前缺的是经确认的三套材料、训练入口，以及按固定留出集评估各 checkpoint 的编排。

```mermaid
flowchart TD
    A["原始 MATH Parquet · train / test"] --> B["math_utils.load_math · 题目、难度、gold、id"]
    B --> C["baseline.py / Slurm · 两个 Qwen3 零样本作答"]
    C --> D["已归档 · 单样本 gzip / summary"]
    C --> E["16 样本作业 → pass_counts.py → 已归档正确次数"]
    B --> F["make_splits.py · 按难度、学科、0.6B 表现筛题"]
    D --> F
    E --> F
    M["早期 Mac MATH 题面"] --> F
    F --> T["train_pool · 2,100 题 / teacher_pool 同一份"]
    F --> R["reward · 360 题"]
    F --> S["test · 1,193 题"]
    T --> G["已实现 · teacher.py + 三种 Prompt"]
    G -. "当前快照未见产物" .-> H["每种格式一份 teacher_outputs JSONL"]
    H -.-> I["待实现 · 三组独立学生训练"]
    I -.-> J["待实现 · 学生独立评估"]
    S -.-> J
    H -.-> K["文档计划 · Controller 选择教学动作"]
    K -.-> L["短程学生更新与改进量"]
    R -.-> L
    L -.-> K
```

| 阶段 | 状态与证据 |
| --- | --- |
| 初步零样本试验 | **已产出**。两个 Mac 小样本结果涵盖 GSM8K、MATH、DAPO。 |
| 全量 MATH 性能摸底 | **已产出**。两模型各 12,496 题的一次采样响应及汇总。另有每题 16 次采样的正确次数，原始 16 次响应未纳入当前快照。 |
| 难题筛选与划分 | **已产出/复核**。现有题集采用 Level 3–5、文本题筛选和 0.6B 的经验单次成功率阈值。 |
| 教学材料生成 | **已实现**。三份 Prompt 和单策略 API 入口已提交。**待确认**是否已有组员在仓库外完成 pilot 或批量生成。 |
| 固定策略学生更新与独立评估 | **文档计划/缺实现**。通用判分、推理和汇总可复用。没有训练入口、微调 checkpoint、固定策略专用评估运行器或结果。 |
| Controller 训练及迁移 | **文档计划**。未见策略模型、特征、动作分配、reward 回路或迁移产物。1.7B 有零样本结果，迁移仍待验证。 |

历史说明存在版本差。`HANDOFF.md` 的 “Start with levels 3-4”、MLX 版 `baseline.py` 和 “port has not been written” 对应早期状态。当前 `baseline.py` 已是 vLLM 版，Apple Silicon 入口为 `baseline_mlx.py`。提交 `daa5eb5` 的旧划分数量为 test 1,183、reward 360、train_pool 2,456、teacher_pool 1,069。`ea806a8` 加 Level 5 和 pass rate 筛选，`9aeb862` 修复题面重复，`0ebff43`、`cd95f93`、`6690fcb` 补上教师生成器和策略 Prompt。以当前代码及实物为准。见 [HANDOFF.md:7–25](../HANDOFF.md#L7)、[CLAUDE.md:8–24](../CLAUDE.md#L8)、[make_splits.py:43–86](../make_splits.py#L43)。

## 2. 仓库结构、入口与调用关系

```text
student_training/
├── .claude/settings.json
├── .gitignore
├── CLAUDE.md
├── HANDOFF.md
├── baseline.py
├── baseline_mlx.py
├── math_utils.py
├── pass_counts.py
├── summarize.py
├── make_splits.py
├── spot_check.py
├── teacher.py
├── run_baseline.sbatch
├── logs/.gitkeep
├── prompts/
│   ├── workedSolution.md
│   ├── principle.md
│   └── mistake.md
├── results/
│   ├── baseline_Qwen3-0.6B.jsonl
│   ├── baseline_Qwen3-1.7B.jsonl
│   └── math_full/
│       ├── Qwen3-0.6B.jsonl.gz
│       ├── Qwen3-1.7B.jsonl.gz
│       ├── pass16_counts.json
│       └── summary.txt
├── splits/
│   ├── train_pool.jsonl
│   ├── teacher_pool.jsonl
│   ├── reward.jsonl
│   └── test.jsonl
└── personal_notes/project_overview.md
```

| 文件 | 从代码确认的职责、输入与输出 |
| --- | --- |
| `math_utils.py` | `load_math()` 用 PyArrow 读本地 Parquet，得到 `id/split/subject/level/question/gold`。`last_boxed()` 逆找最后一个 `\boxed{`，按花括号深度提取。`is_correct()` 给 baseline 和教师输出评分。见 [math_utils.py:11–47](../math_utils.py#L11)。 |
| `baseline.py` | `main() → load_math() → LLM(...) / SamplingParams(...) → llm.chat(...) → is_correct()`。先可选随机抽题，再按照 `samples[shard::num_shards]` 切分。每次回答写一行，文件名为 `{model目录名}_shard{i}of{N}.jsonl`。恢复时按该 shard 中每题行数是否等于 `n_samples` 判断题目完成。见 [baseline.py:22–84](../baseline.py#L22)。 |
| `run_baseline.sbatch` | 为同一模型按 `CUDA_VISIBLE_DEVICES` 每卡启动一个进程，各 GPU 复制完整模型处理不同题目。依次处理 `MODELS` 中的模型，等待所有进程成功后调用 `summarize.py`。`OUT` 可指向既有作业目录用于恢复。见 [run_baseline.sbatch:11–43](../run_baseline.sbatch#L11)。 |
| `summarize.py` | 位置参数为作业目录。按 `*_shard*.jsonl` 找模型与分片，跨分片按 `id` 聚合后打印 split、level、subject、ALL 的 pass@k、截断数和平均生成长度。合并只发生在内存里。脚本没有写出 `summary.txt` 或 gzip 的步骤。见 [summarize.py:13–39](../summarize.py#L13)。 |
| `pass_counts.py` | 写死作业目录 `569213/569214`，读各目录的所有 `*.jsonl`，按题累计 `correct`，断言每题恰好 16 行后写出 `results/math_full/pass16_counts.json`。见 [pass_counts.py:10–23](../pass_counts.py#L10)。 |
| `make_splits.py` | 顶层脚本，读取原始 Parquet、两份 gzip、pass16 计数及 0.6B Mac MATH 题面，筛选、去重并构建四份 JSONL，再检查重复、输出分布及平均 pass rate。见 [make_splits.py:21–116](../make_splits.py#L21)。 |
| `spot_check.py` | 顶层脚本，按 subject 分组后用固定 seed 随机抽题，只打印 ID、难度、题目和答案。默认文件 `splits/train_pool.jsonl`、每学科 10 题、seed 0，仅用标准库。见 [spot_check.py:10–24](../spot_check.py#L10)。 |
| `teacher.py` | `main()` 读取一种策略模板和 `train_pool`，按 subject/seed/n 选题；内部 `ask()` 并发请求 Responses API，再提取 `solution` 并评分，按格式写入 JSONL。见 [teacher.py:29–94](../teacher.py#L29)。 |
| `baseline_mlx.py` | 历史 Mac 路径。`main() → build_samples() / read() → mlx_lm.load() → apply_chat_template() → batch_generate() → 本文件 is_correct()`。读取原始 train 数据，保存单次输出。见 [baseline_mlx.py:28–95](../baseline_mlx.py#L28)、[baseline_mlx.py:98–146](../baseline_mlx.py#L98)。 |
| 说明及配置 | `HANDOFF.md` 是历史交接与拟议实验规则，`CLAUDE.md` 记录当前 baseline、划分及集群环境。`.claude/settings.json` 的唯一设置为禁止相应工具读取 `.env`。`.gitignore` 忽略本地环境、权重、原始数据、日志、full-MATH 下的作业子目录和 `.env`。`logs/.gitkeep` 是空文件。见 [.claude/settings.json:1–5](../.claude/settings.json#L1)、[.gitignore:1–10](../.gitignore#L1)。 |

**执行顺序。** 对当前学生训练任务，从已提交的 `splits/` 开始，先核对题目及待交接教师材料，再接训练与评估。单看已提交题目可使用 `python spot_check.py --n 2 --file splits/train_pool.jsonl`，无需权重或 GPU。教师生成可通过 `python teacher.py --prompt principle --n 5 --dry-run` 查看拟发请求，需先有本地 Python 依赖；正式生成时把 `--prompt` 分别换成三个允许值。上述命令是入口说明，未在本次执行。见 [CLAUDE.md:11–19](../CLAUDE.md#L11)、[teacher.py:29–61](../teacher.py#L29)。

如果另有完整重建需要，其依赖顺序为：准备相同数据快照与权重 → 运行一次采样 baseline → 汇总分片并归档为预期的两份 gzip → 运行每题 16 次采样作业 → 让 `pass_counts.py` 指向实际作业目录 → 运行 `make_splits.py` → `spot_check.py`。原命名归档与新 job ID 的对接是手动缺口。`make_splits.py` 默认会覆盖现有 split 文件，已有划分足以继续当前任务；重建入口提供 `--out-dir`。大多数脚本依赖工作目录为项目根目录，`teacher.py` 用其自身的 `ROOT` 解析模板和数据路径。见 [baseline.py:39–45](../baseline.py#L39)、[run_baseline.sbatch:19–43](../run_baseline.sbatch#L19)、[make_splits.py:21–36](../make_splits.py#L21)、[make_splits.py:79–86](../make_splits.py#L79)、[teacher.py:24–26](../teacher.py#L24)。

Linux/Slurm 下的入口示例见下方。默认单样本作业依序处理两个模型。多样本示例只选 0.6B，1.7B 可用其模型名另起作业。`summarize.py` 也可对已经完成的 job 目录单独运行。这里列出可用入口，历史作业的确切命令需查远端日志。见 [run_baseline.sbatch:2–8,28–43](../run_baseline.sbatch#L2)、[summarize.py:1–5,13–17](../summarize.py#L1)。

```bash
sbatch --gres=gpu:v100:4 run_baseline.sbatch
MODELS=Qwen3-0.6B sbatch --gres=gpu:v100:4 --time=08:00:00 run_baseline.sbatch --n-samples 16 --chunk-size 250
python summarize.py results/math_full/<jobid>  # 把 <jobid> 替换为实际作业编号
```

## 3. 教师、学生与已有运行参数

| 模型 | 来源、模型版本和规模 | 当前角色 |
| --- | --- | --- |
| GPT-6 Luna | OpenAI API，通过 `MODEL = "gpt-6-luna"` 请求，`EFFORT = "high"`。代码未指定带日期的模型快照；教师参数量、服务端硬件、实际返回的 `resp.model` 当前无法确认。 | 冻结教师，负责为训练题生成教学文本。推理由 API 托管，调用端无需本地 GPU。见 [teacher.py:19–26](../teacher.py#L19)、[teacher.py:58–87](../teacher.py#L58)。 |
| `Qwen/Qwen3-0.6B` | Qwen 官方 Hugging Face checkpoint，总计 0.6B（不含 embedding 为 0.44B）；交接指定 revision `c1899de289a04d12100db370d81485cdf75e47ca`。 | 主要学生；用过 Mac 和全量零样本评估；其 16 次采样成功比例决定目前筛题门槛。[交接下载说明](../HANDOFF.md#L36) · [该 revision 的官方模型卡](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/README.md) |
| `Qwen/Qwen3-1.7B` | Qwen 官方 Hugging Face checkpoint，总计 1.7B（不含 embedding 为 1.4B）；交接指定 revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。 | 已跑两条零样本路径，也是拟迁移学生。其 pass rate 写入题集供参考，未参与筛选。 [交接下载说明](../HANDOFF.md#L36) · [该 revision 的官方模型卡](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/README.md) |

两个 Qwen3 模型都是已做 post-training 的 causal LM，官方上下文上限 32,768 tokens。仓库由 `snapshot_download` 把指定 revision 准备到 `models/Qwen3-*`，运行时传入本地路径。vLLM CLI 和已提交的推理行没有记录 revision 字段，历史权重版本的依据是交接下载记录，启动脚本本身不会校验目录内容。 [Qwen3-0.6B 官方模型卡](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/README.md) · [Qwen3-1.7B 官方模型卡](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/README.md) · [HANDOFF.md:36–49](../HANDOFF.md#L36) · [run_baseline.sbatch:31–35](../run_baseline.sbatch#L31)

| 路径 | 代码中的参数 |
| --- | --- |
| 当前 vLLM | `LLM(dtype="half", max_model_len=max_tokens+2048, seed=0, gpu_memory_utilization=0.8)`。默认 `max_tokens=4096`，上下文预算 6144，`chunk_size=1000` 题。默认 `n_samples=1`，常用多样本入口 `--n-samples 16`。`temperature=0.7`、`top_p=0.8`、`top_k=20`、`min_p=0.0`、`presence_penalty=0.0`。`llm.chat` 关闭 thinking，user 消息要求逐步解题并在 `\boxed{}` 中给出答案。输出因此仍有解题过程。见 [baseline.py:19–42](../baseline.py#L19)、[baseline.py:58–80](../baseline.py#L58)。 |
| 历史 MLX | `mlx_lm.load(args.model)`，通过 tokenizer 的 `apply_chat_template` 构建请求；默认 greedy、thinking off，可用 `--thinking` 打开；`max_tokens=1536`，`batch_size=16`，`chunk_size=50`，抽样 seed 0。截断标记以重新编码的长度 `>= max_tokens - 2` 近似。见 [baseline_mlx.py:22–25](../baseline_mlx.py#L22)、[baseline_mlx.py:98–135](../baseline_mlx.py#L98)。 |
| 教师 API | `client.responses.create(model=MODEL, reasoning={"effort": EFFORT}, input=...)`。默认 seed 0 仅控制题目顺序，每次选 1 题，最多 8 个并发请求，SDK `max_retries=5`、`timeout=900`；无显式 temperature、最大输出 token 或 API 随机种子。见 [teacher.py:29–68](../teacher.py#L29)。 |
| 学生微调 | **文档计划**写 LoRA，并提出匹配训练 tokens 和 steps。当前无方法的实现或可运行训练配置，无 LR、rank、batch size、训练步数、训练序列长度等已采用参数。文档列的训练量和对照是 pilot 估计。见 [HANDOFF.md:6–10](../HANDOFF.md#L6)、[HANDOFF.md:55–63](../HANDOFF.md#L55)。 |

资源按运行路径区分。vLLM 分片一进程一 GPU，不做模型并行；32 GiB 是项目已记载的 V100 档位，尚无更低显存的实际基准。仅按标称参数量估算 FP16 权重约 1.2 GB / 3.4 GB（十进制，粗估），推理还需 KV cache、CUDA 上下文、采样和临时张量。训练还涉及激活、优化器及可能的梯度，最低显存与耗时在当前仓库无法确定。交接估计两套权重与 MATH 下载共约 5.5 GB，共享存储还需为环境、结果和 checkpoint 留空间。见 [baseline.py:58–66](../baseline.py#L58)、[run_baseline.sbatch:25–39](../run_baseline.sbatch#L25)、[HANDOFF.md:36–49](../HANDOFF.md#L36)、[CLAUDE.md:26–34](../CLAUDE.md#L26)。

## 4. 数据来源、结构与划分

### 4.1 原始数据和真实样本

核心数据为 Hendrycks 等人的 MATH 竞赛数学数据集，从 `EleutherAI/hendrycks_math` 获取，12,500 题，train 7,500、test 5,000。Hugging Face 版本按七个 subject 各存 train/test Parquet。学科为 `algebra`、`counting_and_probability`、`geometry`、`intermediate_algebra`、`number_theory`、`prealgebra`、`precalculus`。原始字段均为字符串，`problem` 是题面，`level` 是数据源提供的难度，`type` 是学科标签，`solution` 是含最终答案的完整参考解。项目使用目录名作为 `subject`，以最后一个完整 `\boxed{...}` 里的 LaTeX 作为 `gold`。基线归档含 7,496 条 train 与 5,000 条 test，由原始规模和 loader 行为可推知 4 条 train 未通过可提取非空 boxed 答案的条件。原始数据 revision 当时未记录，下载示例使用 `main`；本次没有原始 Parquet 可逐项核验这四条。 [MATH 原论文](https://arxiv.org/abs/2103.03874) · [Hugging Face 文件和字段说明](https://huggingface.co/datasets/EleutherAI/hendrycks_math/blob/main/README.md) · [math_utils.py:7–8,37–47](../math_utils.py#L37) · [HANDOFF.md:36–49](../HANDOFF.md#L36) · [全量结果汇总](../results/math_full/summary.txt#L1)

原始数据查看器中的真实短样本如下。JSON 中反斜杠按标准转义。 [Hugging Face MATH 数据预览](https://huggingface.co/datasets/EleutherAI/hendrycks_math)

```json
{
  "problem": "The function $f(x)$ is defined by $f(x)=x^{2}-x$. What is the value of $f(4)$?",
  "level": "Level 1",
  "type": "Algebra",
  "solution": "$f(4)=4^2-4=16-4=\\boxed{12}$."
}
```

当前训练题池真实样本，取自 [splits/train_pool.jsonl 第 1 行](../splits/train_pool.jsonl#L1)。

```json
{
  "id": "train/algebra/458",
  "split": "train",
  "subject": "algebra",
  "level": "Level 5",
  "question": "Find the sum of the $x$-coordinates of the solutions to the system of equations $y=|x^2-6x+5|$ and $y=\\frac{29}{4}-x$.",
  "gold": "\\frac{17}{2}",
  "correct_0.6b": false,
  "correct_1.7b": true,
  "passrate_0.6b": 0.375,
  "passrate_1.7b": 0.8125
}
```

`458` 是该学科原始 train Parquet 内从 0 开始的行号。`correct_*` 对应全量一次采样的单次判分，`passrate_*` 对应另一次作业中每题正确数除以 16（该例 6/16 和 13/16）。两份 gzip 解压后都可在第 6,363 行看到该题。0.6B 的 `response` 以 `\boxed{12}` 结束（1,151 tokens），1.7B 以 `\boxed{\frac{17}{2}}` 结束（1,335 tokens），两者都未截断。这些 `response` 是学生作答，题池只保留 `gold`，原始参考解 `solution` 和教师教学文本都未写入题池。见 [math_utils.py:37–47](../math_utils.py#L37)、[make_splits.py:30–36,60–62](../make_splits.py#L30)、[Qwen3-0.6B 归档](../results/math_full/Qwen3-0.6B.jsonl.gz)、[Qwen3-1.7B 归档](../results/math_full/Qwen3-1.7B.jsonl.gz)。

GSM8K 和 DAPO-Math-17k 仅进入早期 Mac 探索。`build_samples()` 读取 `openai/gsm8k` 的 train Parquet，用最后一个 `####` 后的文本作答案并去逗号。DAPO 从 `BytedTsinghua-SIA/DAPO-Math-17k` 读 `prompt/reward_model`，解析字符串形式的结构，按首条 prompt 文本合并，只保留唯一一致的 `ground_truth`，用汉字范围正则排除含汉字内容，再去除 prompt 包装。当前仅提交两项探索各自抽到的 100/50 题，未保留原始快照或 DAPO 去重后的规模。历史脚本即使传 `--n-gsm 0 --n-dapo 0` 也会尝试读这两个数据源。见 [baseline_mlx.py:28–31,47–82](../baseline_mlx.py#L47)、[HANDOFF.md:51–54,65–67](../HANDOFF.md#L51)。

### 4.2 筛选和划分如何生成

1. `load_math()` 先按 train、test 及固定学科顺序读表，要求最后一个 boxed 答案可提取且非空。`make_splits.py` 用 Parquet 元数据计算初始行数。另加载两份一次采样 gzip 作为 `base`、pass16 正确计数换算为 `rate`，以及 0.6B Mac 结果中 `set` 以 `math_L` 开头的题面集合 `mac`。见 [math_utils.py:37–47](../math_utils.py#L37)、[make_splits.py:30–46](../make_splits.py#L30)。
2. 按顺序保留 Level 3–5，去掉 `geometry` 和含字面量 `[asy]` 的题面，默认保留 `precalculus`（`--no-include-precalc` 可关），要求 `rate["0.6B"][id] < 0.5`，即 16 次中答对 0–7 次。难度标签来自源数据，模型成功率是第二道筛选条件。基于一次采样归档与 16 次计数重算，12,496 → 9,251（难度）→ 8,165（geometry）→ 7,699（[asy]）→ 4,164（0.6B pass rate）。见 [make_splits.py:21–27,43–56](../make_splits.py#L43)。
3. `norm(question)` 统一转小写，按正则保留 ASCII 字母、数字、反斜杠及部分运算符，去掉空白、美元符、花括号等字符。筛选后在 train/test 合并池做一次 dict 去重。同一归一化键保留最后遇到的行，字典位置沿用首次出现的位置。实际合并了 `train/precalculus/138` 和 `train/precalculus/624`，留后者，剩 4,163 题（train 2,460、test 1,703）。两个模型的单次 `correct_*` 与多样本 `passrate_*` 随后附到每一行。见 [make_splits.py:38–40,57–62](../make_splits.py#L38)。
4. 用同一个 `random.Random(seed=0)`，按排序后的 subject 分别打乱 test、train。每科取最多 200 道原始 test 题入 `test`，其中 prealgebra 只有 193。train 去掉题面经 `strip()` 后与 Mac MATH 精确匹配的题再每科取 60 入 `reward`。剩余的筛选后 train 进 `train_pool`，包括符合筛选条件的 Mac 题；将其复制为 `teacher_pool`。符合条件但未被选中的原始 test 为 510 题，未转作训练。见 [make_splits.py:64–87](../make_splits.py#L64)。
5. 脚本在写文件后断言 `test/reward/train_pool` 内及其间无重复 ID 或归一化题面，并检查 reward 无 Mac 精确题面。另打印学科×难度、各模型平均 pass rate 和各步剔除数。本次按 `id` 反推原始读表顺序，用归档重建划分，核对三份 split 的全部 ID 顺序与文件一致，也比对每道题的题面、gold 与两个模型的元数据。见 [make_splits.py:89–116](../make_splits.py#L89)。

| 当前文件 | 来源与用途 | 总数 | L3 | L4 | L5 |
| --- | --- | ---: | ---: | ---: | ---: |
| [train_pool.jsonl](../splits/train_pool.jsonl) | 原始 train，扣除 reward 后的候选训练题 | 2,100 | 362 | 616 | 1,122 |
| [teacher_pool.jsonl](../splits/teacher_pool.jsonl) | 与 train_pool 逐字节相同，兼容的题池文件名 | 2,100 | 362 | 616 | 1,122 |
| [reward.jsonl](../splits/reward.jsonl) | 原始 train，独立留作拟议 Controller reward | 360 | 77 | 84 | 199 |
| [test.jsonl](../splits/test.jsonl) | 原始 test，筛选后留作最终独立评估 | 1,193 | 225 | 368 | 600 |

| 学科 | train_pool / teacher_pool 各 | reward | test |
| --- | ---: | ---: | ---: |
| algebra | 242 | 60 | 200 |
| counting_and_probability | 332 | 60 | 200 |
| intermediate_algebra | 727 | 60 | 200 |
| number_theory | 361 | 60 | 200 |
| prealgebra | 114 | 60 | 193 |
| precalculus | 324 | 60 | 200 |

仓库没有供学生超参数选择的独立 validation split，也没有设置训练过程中的验证机制。`reward` 是为 Controller 的学生进步测量留出的题集，固定策略阶段能否用于开发评估需确认。题池里没有三种教学内容，没有每种策略的训练、验证实例数量。见 [HANDOFF.md:55–63](../HANDOFF.md#L55)、[make_splits.py:64–86](../make_splits.py#L64)、[teacher.py:42–49,79–87](../teacher.py#L42)。

### 4.3 重叠、筛选偏差与泄漏

- **已复核的重复范围。** `train_pool`、`reward`、`test` 各自无重复，彼此交集的 ID 和 `norm(question)` 都为 0。100 道历史 Mac MATH 题与 reward、test 的精确题面和归一化交集均为 0；与 train_pool 的两种交集均为 17。`teacher_pool` 只是 train_pool 的复制。Git 历史 `9aeb862` 记录旧版一个重复题曾跨 reward/train_pool。见 [make_splits.py:38–40,57–59,97–102](../make_splits.py#L97)。
- **近重复仍可能存在。** 归一化只能对齐特定表面变体，会抹掉部分数学符号差异，也无法发现改写、同模板题或跨数据集复现。数字行 ID 由 Parquet 版本和顺序决定，变更数据快照有可能让已有结果按 ID 错配。代码按 ID 取计数，未逐题比较底本。见 [math_utils.py:37–47](../math_utils.py#L37)、[make_splits.py:30–40,47–62](../make_splits.py#L30)。
- **难题选择已经使用基础模型在 test 上的回答。** 这是按原始数据集难度和 0.6B 自身表现定制的题集，分数只刻画这批题。用筛选用的同一批 16 次结果当 0.6B 的前测会偏低。正式评估应对冻结题集使用新采样，并避免用最终 test 选择训练配置。历史全量推理已覆盖这些题，本次未发现仓库里的学生训练过程把测试题喂给模型。见 [CLAUDE.md:11–16](../CLAUDE.md#L11)、[make_splits.py:47–75](../make_splits.py#L47)。
- **预训练污染未知。** 已公开的 MATH 题有可能出现在任一模型先前训练数据里，当前无法核实。交接建议对比同底座控制组的增益。未来材料若混入 reward/test 题目、把 `gold` 拼入模型评估请求、或反复用最终 test 挑配置，将使结论难以解释。现有 `teacher.py` 只取 train_pool 并发送题目，学生 baseline 推理也只发送题面和固定指令，判分时才使用 gold。见 [HANDOFF.md:57–63](../HANDOFF.md#L57)、[teacher.py:39–54,79–87](../teacher.py#L39)、[baseline.py:71–80](../baseline.py#L71)。

## 5. 已有实验、指标和评估复用

### 5.1 Mac 探索性 zero-shot baseline

目的为比较两种学生尺度和几个数学数据源的粗略表现。两份文件逐行核对为相同题面顺序，每个模型共 250 题，均抽取原始 train。运行入口是现存的 `baseline_mlx.py`；MATH 每难度 20 题、学科混合。表中为正确率，括号为截断条数。见 [HANDOFF.md:12–20](../HANDOFF.md#L12)、[baseline_mlx.py:47–82,98–142](../baseline_mlx.py#L98)、[0.6B Mac JSONL](../results/baseline_Qwen3-0.6B.jsonl)、[1.7B Mac JSONL](../results/baseline_Qwen3-1.7B.jsonl)。

| 数据子集 | 题数 | 0.6B | 1.7B |
| --- | ---: | ---: | ---: |
| GSM8K | 100 | 64%（0） | 82%（0） |
| DAPO | 50 | 18%（17） | 28%（26） |
| MATH L1 | 20 | 70%（0） | 100%（0） |
| MATH L2 | 20 | 75%（0） | 90%（1） |
| MATH L3 | 20 | 80%（0） | 85%（2） |
| MATH L4 | 20 | 60%（1） | 85%（1） |
| MATH L5 | 20 | 20%（3） | 40%（8） |

### 5.2 全量 MATH 单次采样

`CLAUDE.md` 记录 job `567710` 使用 4 张 GPU。当前 gzip 每模型各 12,496 行且每题一行，最大 `n_tokens=4096`，归档字段比当前 `baseline.py` 少 `sample`。表中结果按归档复核，单次正确率即此次作业的 pass@1。归档缺完整命令和逐次运行配置，当前代码默认值不能证明历史作业所有参数。见 [CLAUDE.md:20–24](../CLAUDE.md#L20)、[results/math_full/summary.txt:1–41](../results/math_full/summary.txt#L1)、[baseline.py:76–80](../baseline.py#L76)。

| 子集 | 题数 | 0.6B 正确率 / 截断 | 1.7B 正确率 / 截断 |
| --- | ---: | ---: | ---: |
| ALL | 12,496 | 51.31% / 108 | 72.10% / 314 |
| 原始 train | 7,496 | 50.76% / 65 | 71.57% / 209 |
| 原始 test | 5,000 | 52.14% / 43 | 72.88% / 105 |
| Level 1 | 1,001 | 86.71% / 0 | 94.21% / 0 |
| Level 2 | 2,242 | 72.57% / 3 | 89.12% / 10 |
| Level 3 | 2,721 | 60.68% / 14 | 82.40% / 24 |
| Level 4 | 2,904 | 47.42% / 26 | 71.87% / 69 |
| Level 5 | 3,626 | 24.46% / 65 | 47.90% / 211 |
| Level ? | 2 | 100% / 0 | 100% / 0 |

Level 1 至 5 两模型准确率持续下降，Level 5 正确率差约 23.4 个百分点；截断也更多。Level 5 的平均输出长度分别为 1,056 和 1,392 tokens。学科正确率在单次采样结果中，0.6B algebra 最高（74.1%）、intermediate_algebra 最低（32.7%），1.7B algebra 最高（91.1%）、geometry 最低（56.3%）。截断计数本身不能解释错误归因，它还与输出长度和 token 预算有关。Mac 和全量结果的题集、采样和长度上限不同，分数变化不能作为训练增益解释。见 [results/math_full/summary.txt:5–20,26–41](../results/math_full/summary.txt#L5)、[baseline.py:27–35,76–79](../baseline.py#L27)、[baseline_mlx.py:104–105,123–131](../baseline_mlx.py#L104)。

### 5.3 16 次采样与 pass@k

`summarize.py` 设每题生成 `n` 个回答，正确 `c` 个，从中不放回取 `k` 个。该题的估计是 `1 - comb(n - c, k) / comb(n, k)`，最后对子集内各题做等权平均。`n=16` 时，pass@1 为 `c/16`，pass@4 用组合数公式，pass@16 为是否至少答对一次的 0/1 值。例：16 个回答中 4 个正确，该题三个数值分别为 25%、72.80%、100%。`passrate_0.6b` 是第一个量，筛题规则要求它低于 50%，所以某题即使至少成功一次、拥有 100% 的单题 pass@16，也可能入选。截断会单独计数，代码仍按最后的 boxed 答案评分，不会仅因达到长度上限判错。平均长度按生成次数加权。见 [summarize.py:19–39](../summarize.py#L19)、[baseline.py:76–80](../baseline.py#L76)、[make_splits.py:33–34,47–52](../make_splits.py#L33) · [pass@k 估计的原论文](https://arxiv.org/abs/2107.03374)。

16 次作业为 `569213`（0.6B）与 `569214`（1.7B）。仓库同时收录了两个模型各 12,496 个题目 ID 的正确计数，ID 与 gzip 完全吻合，计数范围 0–16。下表用计数文件与 gzip 的元数据按代码公式重新计算，单位为百分比，三列依次为 pass@1 / pass@4 / pass@16。原始多采样响应、截断明细、运行命令与耗时缺失，无法独立检查原始 16 个回答的重复率或评分。见 [pass_counts.py:10–23](../pass_counts.py#L10)、[CLAUDE.md:15–16,35–39](../CLAUDE.md#L15)、[results/math_full/pass16_counts.json](../results/math_full/pass16_counts.json)。

| 子集 | 题数 | 0.6B | 1.7B |
| --- | ---: | ---: | ---: |
| ALL | 12,496 | 51.06 / 69.65 / 81.45 | 72.26 / 84.83 / 91.21 |
| 原始 train | 7,496 | 50.69 / 68.80 / 80.59 | 71.84 / 84.23 / 90.73 |
| 原始 test | 5,000 | 51.61 / 70.94 / 82.74 | 72.89 / 85.73 / 91.92 |
| Level 1 | 1,001 | 83.90 / 95.08 / 98.10 | 94.01 / 97.97 / 98.90 |
| Level 2 | 2,242 | 73.20 / 89.57 / 95.72 | 89.10 / 95.81 / 97.95 |
| Level 3 | 2,721 | 61.09 / 81.44 / 91.40 | 82.36 / 92.75 / 96.40 |
| Level 4 | 2,904 | 47.10 / 68.87 / 83.02 | 72.49 / 86.54 / 93.46 |
| Level 5 | 3,626 | 23.93 / 42.08 / 59.29 | 48.07 / 67.11 / 79.21 |
| Level ? | 2 | 81.25 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| 筛选后 train_pool | 2,100 | 11.98 / 33.47 / 57.52 | 46.12 / 68.56 / 81.71 |
| 筛选后 reward | 360 | 14.46 / 40.33 / 67.22 | 53.09 / 74.72 / 85.83 |
| 筛选后 test | 1,193 | 14.01 / 38.45 / 63.96 | 50.68 / 72.76 / 85.08 |

在筛选后 test 上，独立的历史一次采样归档中 0.6B 答对 219/1,193（18.36%），1.7B 答对 598/1,193（50.13%）。这是从旧单次作业回溯得到的参照，和表里的 16 次采样估计属于两批响应。0.6B 的 14.01% 恰好来自筛题所用的样本。上述两批结果都没有经过策略材料训练。

### 5.4 评估代码能复用到哪里

- **直接复用判分核心。** `is_correct(gold, response)` 只看最后一个能闭合的 `\boxed{...}`，无可提取盒子直接返回 `False`；先去掉简单 `\text{...}` 包装和空格作快速相等比较，再尝试 `math_verify.parse/verify`，异常时用去首尾空白的字符串比较。分数反映最终答案及其格式，无法衡量过程正确性、原则讲解或纠错质量。见 [math_utils.py:11–34](../math_utils.py#L11)。
- **推理入口需要适配。** 当前 `baseline.py` 总是读完整 MATH，两份留出 JSONL 没有入口参数。`--limit` 只是用 seed 0 从全量题里抽取子样本。`--model` 可传模型目录，但无 adapter 路径、基座组合逻辑或运行 manifest。若产物本身是 vLLM 可独立加载的完整模型目录，才可沿用该加载方式。比较策略需要固定同一题集、推理协议和输出 schema。历史引擎种子写死为 0，前测如需和筛题采样明确分开，还需要可记录的采样种子/运行标识。见 [baseline.py:22–45,58–80](../baseline.py#L22)。
- **汇总可复用公式和 schema。** 现有 `summarize.py` 按目录命名和 `id` 合并，按任意题的最大 `n` 选可报告的 k。若一些题的作业未完成、`n<k`，该题分母为 0；重复分片也会被重复累计。baseline 续跑只检查该 ID 出现次数，未校验重复 `sample`、模型版本或其他参数一致性。正式对比需要确认每组评到同一批 ID、每题采样数完整且无重复，分别保存基座和三组结果。见 [baseline.py:43–56](../baseline.py#L43)、[summarize.py:13–39](../summarize.py#L13)。

## 6. 三种教学策略、训练数据和 Controller

| 策略 | 模板实际要求 | 现有输入范围 |
| --- | --- | --- |
| `workedSolution` | 先求解并检查各步，再给出覆盖各个细节的 worked step-by-step solution。见 [prompts/workedSolution.md:1–6](../prompts/workedSolution.md#L1)。 | 当前题面。 |
| `principle` | 逐步解题，同时指出所用通用公式或原理，讲解它们如何起作用及如何接到具体步骤。见 [prompts/principle.md:1–6](../prompts/principle.md#L1)。 | 当前题面。 |
| `mistake` | 逐步解题，列出并提醒读者避免常见错误，再输出 mistake-focused correction。见 [prompts/mistake.md:1–6](../prompts/mistake.md#L1)。 | 当前题面。常见错误由教师自行设想，当前 prompt 未接收学生真实错误轨迹。 |

三份模板都要求恰好一对 `<solution>...</solution>`，在标签内以 `\boxed{}` 放最终答案。`teacher.py` 把完整模板加上 `Problem:` 和题面交给 API，`gold` 用于返回后的本地判分。相同 train_pool 文件顺序、`--subject`、`--seed` 和 `--n` 下，三次调用会得到同样的目标 ID 列表；扩大 `--n` 会扩展该列表。并发完成顺序可不同，续跑某格式会跳过该格式已经写入的 ID，配对须用 `id` 联结。见 [teacher.py:29–56,63–88](../teacher.py#L29)。

每个成功完成的 API 请求写入 `teacher_outputs/<format>.jsonl`，字段为 `id, subject, level, question, gold, format, model, effort, request, response, solution, correct, usage`。`response` 为 API 文本，`solution` 用贪婪正则提取标签中间文本，`correct` 可能为 `true`、`false`、`null`。请求异常和非 `completed` 状态不会写入，可在重跑时重试。格式异常或答错的已完成条目仍可写入并被视作 done，当前脚本不会验证标签只出现一次，也不会校验最终盒子位于末尾。输出缺 prompt/数据版本和请求时间字段，但保留完整 `request`、API 返回的 `model`、`usage`。同一 ID 重跑不会自动更新旧 Prompt 对应的条目。当前工作树未见任何此类 JSONL，`.gitignore` 也未将 `teacher_outputs/` 排除。见 [teacher.py:47–56,66–90](../teacher.py#L47)、[.gitignore:1–10](../.gitignore#L1)。

**材料到训练的接口仍待定。** 从 `teacher.py` 的输出与注释可推断，每份训练材料可以从 `question` 与提取后的 `solution` 建立输入和教学目标。`response`、`request`、`gold`、`usage` 目前适合做追溯与质检，仓库尚无把它们转换成学生训练样本的规则。三组能否保持题目一一对应取决于三种格式的完成率和质检处理。单策略的错误条目如何补生成、三套共享 ID 如何选取、最终训练输入/目标是否加入其他字段，均需要交接确认。见 [teacher.py:42–56,79–90](../teacher.py#L42)、[HANDOFF.md:55–63](../HANDOFF.md#L55)。

| 实验 | 主要问题 | 需要的闭环 |
| --- | --- | --- |
| 固定教学策略 | 从同一初始权重独立更新后，哪套固定材料带来的变化更大、体现在哪些学科/难度？ | 同一道题可预生成三类材料；每个学生固定使用一类，独立训练并与同底座前测比较。Controller 无需参与。 |
| Controller 自适应教学 | 一个策略能否根据所见信息选择教师动作，使一轮学生更新后的新题表现提高？这种选择是否迁移？ | Controller 从三个教学动作选择，教师生成或读取材料，学生短程更新，利用独立 reward 题测改善并反馈给 Controller，最终另在 test 汇报。动作粒度、可见特征、更新算法、reward 精确定义和时序均缺实现。 |

两者可共享题池、教师材料、学生训练接口与判分。交接列出的 no training、MATH 原始解答、random strategy、best single strategy 是拟议的对照。当前没有这四个对照的策略训练结果，现有 zero-shot 仅提供基础模型的历史分数。若需要原始参考解对照，需从匹配版本的原 Parquet 按 ID 取回完整 `solution`。见 [HANDOFF.md:3–10,55–63](../HANDOFF.md#L3)、[math_utils.py:37–47](../math_utils.py#L37)。

## 7. 与学生微调和评估职责的衔接

| 类型 | 对你的任务意味着什么 |
| --- | --- |
| 现在能复用 | 使用当前 `train_pool/reward/test` 及共同 `id`；从 `math_utils.is_correct/last_boxed` 沿用最终答案评分；从 `baseline.py` 沿用评估问题提示、chat template 调用方式与输出 schema；从 `summarize.py` 沿用 pass@k 和分组计算。`spot_check.py` 可先用于人工看题。 |
| 必须新增或接入 | 教师产物读取、按 ID 配对和有效性检查；统一的学生训练数据样式；支持从同一基座独立启动三次、分别保存结果的训练入口；对指定留出文件与各训练产物可运行的评估入口，以及按相同题集对比基线和微调后输出的汇总。vLLM 已有入口只做推理。 |
| 正式训练前的依赖 | 获得组员交付的三套教师 JSONL（或批准用现有脚本生成），带生成版本、题目 ID 和错误/缺失状态；确认训练样本清单与初始模型/tokenizer revision；确认哪一组数据负责开发评估、哪一组保留给 Controller，以及服务器环境和可写存储。固定策略对比可以独立推进，不依赖 Controller 先实现。 |
| 可单独完成的准备 | 在本地用标准库检查 JSONL schema、计数、题目对齐、重复、覆盖及特殊答案；用真实 baseline 输出整理评分样例；用现有记录整理一次采样与 16 次采样口径、明确输出字段和运行记录需要覆盖的内容；记录远端路径、环境和 checkpoint 交接所需信息。 |

建议对组员逐项确认以下未定信息，作为交接问题清单。

1. 学生训练职责本轮是否只覆盖 0.6B？1.7B 是在固定策略阶段也训练，还是留给 Controller 迁移？以哪个 checkpoint revision、tokenizer revision 和聊天模板作为共同初始状态？
2. 三份 Luna 输出是否已有、放在哪里、覆盖哪个学科和多少 ID、对应什么 Prompt 提交/API 返回模型版本？三种格式的缺失、答错、标签无效由谁补齐？mistake 是否维持常见错误定义，还是以后要使用真实学生错误？
3. 固定策略训练与 Controller 是否共享同一份材料？谁冻结三组共同题目清单、数据版本及质量标准？如果纳入 MATH 原始解答对照，用哪个 Parquet snapshot 取解？
4. `reward` 是否专供 Controller？固定策略阶段哪批是开发/验证题，何时解封 `test`？评估讨论需统一比较指标、采样方式、对照、每组预算、需记录的评估协议。训练方法与超参数留待组内决定。
5. 远端用哪个集群、账号/配额、分区与 GPU，谁负责 Slurm、baseline 新采样、教师 API credits、训练与 checkpoint 移交？是否留有历史作业实际参数、日志与原始 16 样本结果？

依据为 [HANDOFF.md:48–63](../HANDOFF.md#L48)、[CLAUDE.md:11–19,26–45](../CLAUDE.md#L11)、[teacher.py:39–90](../teacher.py#L39)、[baseline.py:22–84](../baseline.py#L22)。

## 8. 环境和本地/远程边界

### 8.1 依赖来源和已记录版本

当前根目录无 `requirements.txt`、`pyproject.toml`、Conda 环境文件或依赖锁定文件。实际 import 与文档给出的版本如下。

| 场景 | 依赖及已有配置 |
| --- | --- |
| 读现有 JSONL/GZip、抽检、汇总 | Python 标准库。`spot_check.py`、`summarize.py`、`pass_counts.py` 本身不需要 GPU。最后一个仍要有原始作业目录才可运行。见 [spot_check.py:5–24](../spot_check.py#L5)、[summarize.py:7–25](../summarize.py#L7)、[pass_counts.py:6–23](../pass_counts.py#L6)。 |
| 数学数据加载和判分 | `pyarrow`、`math-verify[antlr4_13_2]`，数学 helper 把两者一起导入。旧 Mac 记录 `pyarrow 26.0.1`、`math-verify 0.9.0`、`transformers 5.24.1`；当前集群文档未锁 PyArrow 或 math-verify 版本。见 [math_utils.py:1–5](../math_utils.py#L1)、[HANDOFF.md:27–34](../HANDOFF.md#L27)、[CLAUDE.md:31–34](../CLAUDE.md#L31)。 |
| GPU baseline | 项目集群文档用 Conda prefix `.venv`、Python 3.12、`vllm==0.10.2`、`transformers==4.56.2`、`huggingface_hub` 及上述数学依赖。组合针对现有 V100 运行记录。vLLM 的 wheel 与 PyTorch/CUDA 构建组合还需匹配实际驱动，仓库没指定具体 torch/CUDA build。见 [CLAUDE.md:26–39](../CLAUDE.md#L26) · [vLLM 0.10.2 官方 GPU 安装文档](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html#requirements)。 |
| 历史 Apple Silicon baseline | `mlx-lm`、`huggingface_hub`、`pyarrow`、`math-verify`。MLX 入口来自 Mac 的历史环境。见 [baseline_mlx.py:16–20](../baseline_mlx.py#L16)、[HANDOFF.md:22–34](../HANDOFF.md#L22)。 |
| 教师生成 | `openai`、`python-dotenv` 加 `math_utils` 引入的依赖，SDK 版本未锁。正式调用需要可访问 API、`OPENAI_API_KEY` 及可用 credits；脚本从根目录 `.env` 加载，并检查环境里的 key。dry-run 早于加载密钥，但晚于模块 import，因此仍需上述 Python 包。见 [teacher.py:19–22,47–64](../teacher.py#L47)。 |
| 微调 | `torch/transformers/peft/accelerate/datasets` 出现在交接的建议安装清单。当前尚无训练入口验证组合或记录实际需要的 CUDA build、库版本、精度与 checkpoint 格式。见 [HANDOFF.md:25–34](../HANDOFF.md#L25)。 |

### 8.2 本地 Windows 和 RTX 3050

本次只读硬件查询得到 `NVIDIA GeForce RTX 3050 Laptop GPU`、4,096 MiB、compute capability 8.6、驱动 546.30。当前命令行 Python 为 3.12.5，该解释器的包元数据未找到 PyTorch、Transformers、vLLM、MLX、PyArrow、math-verify、OpenAI SDK 或 python-dotenv。文档中的能力判断以这张实际 4 GiB 显卡为准。

- **可以在当前环境完成**：浏览脚本，读所有已提交数据，运行标准库题目抽检，复算结果并核对数据交集。判分小测试需要将来具备数学依赖。教师 API 也无需本地 GPU，须另外具备 API 访问和依赖。
- **适合小规模 smoke test 的范围**：在合适的 PyTorch/CUDA 环境下，0.6B 少量短题推理可作为实际验证对象。原生 Windows 没有官方 vLLM 0.10.2 支持；若目标是使用仓库 vLLM 入口，需可访问 GPU 的 WSL/Linux，核对驱动与所选 wheel 的 CUDA 运行时。4 GiB 机器上，0.6B 在 FP16 下权重虽约 1.2 GB，但仓库默认上下文、采样和引擎缓存仍可能使显存不足。1.7B 的约 3.4 GB FP16 权重本身已经逼近上限。尚未实测本机可跑的模型上下文和并发上限。 [baseline.py:58–66](../baseline.py#L58) · [vLLM 0.10.2 官方平台和 CUDA 要求](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html#requirements)
- **更适合远程 GPU**：两模型全量抽样、pass@16、需要正式可比的完整评估，以及三组正式微调和可能的 Controller 反复短程更新。所有本地训练可行性目前未验证，现有项目证据只覆盖 baseline 的推理环境。见 [CLAUDE.md:20–39](../CLAUDE.md#L20)。

### 8.3 远程 Linux / Slurm 准备

1. **核对实际集群。** `CLAUDE.md` 记载 `gpu` 分区、V100 32 GB、按 1–4 张卡运行。UCSB CSC 的 Pod GPU 提交指南则写 V100/40 GB 和泛型 `--gres=gpu:1`。仓库 job 的硬件与实时队列未在本次查询，具体服务器、GPU 显存、GRES 名称、配额和网络访问需用组内实际账号、节点或调度器信息确认。 [CLAUDE.md:26–35](../CLAUDE.md#L26) · [UCSB CSC GPU 作业指南](https://csc.cnsi.ucsb.edu/docs/running-gpu-jobs-pod)
2. **准备路径和离线资产。** 当前 sbatch 直接 `cd /home/vigyan/robotlearning291Kproj`，从 `/sw/miniconda/miniconda-3.13/etc/profile.d/conda.sh` 加载 Conda 并激活项目下 `.venv`。远端需核对实际项目路径、conda 环境、可写输出/logs 目录与共享存储；推理脚本设置 `HF_HUB_OFFLINE=1`，计算节点须能读已在登录节点准备好的对应权重、tokenizer 与 Parquet。教师 API 应在具备外网访问且获授权的环境调用。见 [run_baseline.sbatch:17–29](../run_baseline.sbatch#L17)、[HANDOFF.md:36–49](../HANDOFF.md#L36)、[CLAUDE.md:31–37](../CLAUDE.md#L31)。
3. **沿用已经记录的推理环境。** V100 走 FP16，项目 sbatch 默认 `VLLM_USE_V1=0`，因为项目记录该卡的 V1/FlexAttention 约 5 tok/s。vLLM 0.10.2 的官方 GPU 文档要求 Linux、Python 3.9–3.12，NVIDIA compute capability 至少 7.0，并给出 CUDA wheel 构建说明。学校实际节点上的驱动、PyTorch/CUDA ABI 与 wheel 对齐后才可复现。`CLAUDE.md` 记载选择旧版系出于 V100 支持和 Transformers 版本兼容，不能据此推断未来训练栈。 [CLAUDE.md:26–39](../CLAUDE.md#L26) · [run_baseline.sbatch:9–10,19–23](../run_baseline.sbatch#L19) · [vLLM 0.10.2 官方文档](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html#getting-started-installation-gpu)
4. **区分已有 baseline 作业和将来训练作业。** 现有 sbatch 声明默认一张 V100、8 CPU、64 GB 主存、6 小时，`logs/%x-%j.out` 存调度输出，每张卡的日志另存。`MODELS` 可过滤模型；`OUT` 用于恢复，恢复应保持同一 shard 数和运行配置。文档例子允许 `--limit` 做小批量验证，或 `--n-samples 16 --chunk-size 250` 做多样本评估。训练的资源、时限与产物路径目前没有 sbatch 配置，也没有真实峰值显存和耗时记录。见 [run_baseline.sbatch:2–17,25–43](../run_baseline.sbatch#L25)、[baseline.py:24–36,43–56](../baseline.py#L24)。

## 当前交付判断

已有证据能支撑的起点是 2,100 道候选训练题、360 道 Controller reward 题与 1,193 道最终测试题，以及两种 Qwen3 的独立零样本基线、共用数学评分和三种教师 Prompt。当前分支下一项关键交接物是带版本信息、可按题目 ID 对齐的三套教师材料。你的固定策略比较可在此基础上独立接入学生训练和评估，是否以及如何接入 Controller 属于后续实验决策。
