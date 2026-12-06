# 12 月 5 日项目增量分析

比较范围为 `6690fcb..d90388a`。当前本地 `main`、本地跟踪的 `upstream/main` 和 `origin/main` 均指向 `d90388a`。本文续接 [project_overview.md](project_overview.md)，其中有关旧策略名称和「尚无教师产物」的描述对应 `6690fcb` 快照。已合入主线的 `upstream/data-splits` 仍指向 `daa5eb5`。此前的 [分支与训练流程审查](branch_and_training_pipeline_review.md) 保留 `6690fcb` 时点的比较结果。

**本次变化集中在教师材料试跑。** 当前三种策略为 `mathOnly`、`principle`、`mistake`，各有同一批 3 题的输出，合计 9 条，保存的最终答案判分全部正确。`solutions.jsonl` 的 2,100 条覆盖整个训练题池，内容来自 MATH 原始参考解。全量 Luna 生成、学生 SFT + LoRA 以及训练后评估尚未在当前提交中落地。

可以从提交、代码或数据直接确认的内容标为仓库事实或实测核对。交接文档提出的做法按项目计划理解，训练实现建议及仍需要组内决定的事项列在第 6 节。

## 1. 提交与策略变化

| 提交 | 核对到的变化 |
| --- | --- |
| `f8570e1` | 首次提交三种旧策略各 3 条 completion，新增 HTML viewer、参考解导出脚本和 2,100 条参考解。 |
| `8dedebd`、`7a07977` | 前一个提交先替换 `mistake.jsonl`，后一个再更新 `prompts/mistake.md`。当前保存的三条 `request` 均已与更新后的模板匹配。 |
| `d194d96` | 更新 `principle` 模板及其 3 条输出，要求开头先给解题通法或直觉。 |
| `fac712e` | 用 `mathOnly` 替换 CLI 和 viewer 中的 `workedSolution`。加入第一版 `mathOnly` 输出及 `mistakeOLD.jsonl`、`principleOLD.jsonl` 两份归档。 |
| `d90388a` | 将 `mathOnly` 从「只用编号代数过渡」改为「严谨的正式证明风格」，并替换它的 3 条试跑输出。 |

### 当前 Prompt 的策略要求

下方逐份列出完整的英文模板。脚本将选定模板的全文与题面拼接为请求。`workedSolution.md` 和其试跑输出仍保存在仓库，当前 `teacher.py --prompt` 和 viewer 只接受上述三种活跃格式。`HANDOFF.md` 仍沿用旧策略名称，当前参数和文件以 `teacher.py` 及 `CLAUDE.md` 为准。 [teacher.py:29–54](../teacher.py#L29) · [CLAUDE.md:3–6,17–23](../CLAUDE.md#L17) · [HANDOFF.md:3–10](../HANDOFF.md#L3) · [旧 workedSolution 模板](../prompts/workedSolution.md#L1)

**`mathOnly` · math-only solution。** 旧 `workedSolution` 要求覆盖各个细节的示范解。`fac712e` 的第一版 `mathOnly` 要求只用编号的代数过渡。当前改为明确写出数学计算、用正式证明式组织推导，允许为论证服务的自然语言。 [prompts/mathOnly.md:1–6](../prompts/mathOnly.md#L1)

```text
You are a teacher. For the following problem, please solve it and then output the solution in a pure-math step by step solution that explicitly goes over every mathematical calculation in a rigorous formal proof style. 

Please solve the problem first, then analyze your solution for notes to make for each step, and then output the final rigorous proof solution.

Put your final output between <solution> and </solution> tags, using each tag exactly once.
End the solution, inside the tags, with the final answer in \boxed{}.
```

**`principle` · principle-first explanation。** 名称和讲清通用公式与当前步骤如何相连的要求延续旧版。新增的约束是把题型的通法或直觉明确放在答案开头。 [prompts/principle.md:1–6](../prompts/principle.md#L1)

```text
You are a teacher. For the following problem, please solve it and then output the solution in a step by step solution that goes over the solution in a principle-first explanation. You should reference general formulas used in the solution and inform the reader how they work and tie into the solution. 

Please solve the problem first, then analyze your solution for notes to make for each step, and then output the final principle-first explanation, at the beginning of the output solution you should include a generalized styled solution/intuition for how to tackle the type of problem presented.

Put your final output between <solution> and </solution> tags, using each tag exactly once.
End the solution, inside the tags, with the final answer in \boxed{}.
```

**`mistake` · mistake-focused correction。** 旧版要求列出并提示常见错误，没有指定它们在正文中的位置。新版要求在可能犯错的具体步骤提醒，并举了错误展开平方的例子。错误由教师设想，请求仍不含学生实际的错误作答。 [prompts/mistake.md:1–6](../prompts/mistake.md#L1) · [teacher.py:53–64](../teacher.py#L53)

```text
You are a teacher. For the following problem, please solve it and then output the solution in a step by step fashion. You should think of some common mistakes that are made when solving the problem and list them and warn the reader not to do so.

Please solve the problem first, then analyze your solution for notes to make for each step, and then output the final mistake-focused correction, ensure you mention the common mistakes when they might occur mid-step in the solution. For example, if you are doing some algebra and a common mistake would be to do (a+b)^2=a^2+b^2, say this at the step in the solution when this is relevent, not at the end as a footnote.

Put your final output between <solution> and </solution> tags, using each tag exactly once.
End the solution, inside the tags, with the final answer in \boxed{}.
```

## 2. 教师模型、API 与数据格式

**代码确认。** 相对 `6690fcb`，`teacher.py` 的唯一代码变更是把 `--prompt` 的 `workedSolution` 选项换成 `mathOnly`。继续通过 OpenAI Responses API 调用 `gpt-6-luna`，`reasoning={"effort": "high"}`。请求用选中的策略模板，拼上 `Problem:` 与一道来自 `splits/train_pool.jsonl` 的题面。标准答案、完整 MATH 参考解、学生历史输出均未进入请求。API 未显式设 temperature、top-p、最大输出 token 或随机种子。`--seed 0` 只控制选题。默认每次 1 题、8 个并发，SDK 最大重试数 5、timeout 900 秒。 [teacher.py:19–64](../teacher.py#L19)

**实际产物。** 当前三个格式与三个归档文件里的每条记录均写有 `model="gpt-6-luna"`、`effort="high"`。当前策略 9 条记录的 `request` 逐条重建后与相应 HEAD 模板和题面完全一致，未发现活跃文件混入旧版 Prompt。保存的模型名未进一步标识服务端快照。 [mathOnly.jsonl](../teacher_outputs/mathOnly.jsonl) · [principle.jsonl](../teacher_outputs/principle.jsonl) · [mistake.jsonl](../teacher_outputs/mistake.jsonl)

每种策略的生成器写 `teacher_outputs/<format>.jsonl`，一行对应一个保存的完成响应。Schema 与旧代码相同。 [teacher.py:47–49,79–90](../teacher.py#L79)

| 字段 | 含义 |
| --- | --- |
| `id, subject, level, question, gold` | 题目 ID、学科、难度、题面与标准最终答案。 |
| `format, model, effort, request` | 教学格式、API 返回的模型名、推理强度、实际发送的完整请求。 |
| `response, solution, correct` | 完整可见回复、从标签提取且去首尾空白的教学正文、基于 boxed 答案的本地判分。没有可检查结果时 `correct=null`。 |
| `usage` | API 返回的 token 计数，包括 `input_tokens`、`output_tokens`、`total_tokens` 和输入缓存、输出推理等细目。 |

## 3. 实际完成量、正确率和完整性

| 文件 | 当前用途 | 行数 / 不同 ID | 保存的 `correct=true` | 当前 2,100 题池覆盖 |
| --- | --- | ---: | ---: | ---: |
| [mathOnly.jsonl](../teacher_outputs/mathOnly.jsonl) | 当前证明式策略 | 3 / 3 | 3/3（100%） | 3/2,100 |
| [principle.jsonl](../teacher_outputs/principle.jsonl) | 当前原则优先策略 | 3 / 3 | 3/3（100%） | 3/2,100 |
| [mistake.jsonl](../teacher_outputs/mistake.jsonl) | 当前步骤内纠错策略 | 3 / 3 | 3/3（100%） | 3/2,100 |
| [workedSolution.jsonl](../teacher_outputs/workedSolution.jsonl) | 旧示范解，历史保留 | 3 / 3 | 3/3 | 历史试跑 |
| [principleOLD.jsonl](../teacher_outputs/principleOLD.jsonl) | 初始原则解释归档 | 3 / 3 | 3/3 | 历史试跑 |
| [mistakeOLD.jsonl](../teacher_outputs/mistakeOLD.jsonl) | 初始错误纠正归档 | 3 / 3 | 3/3 | 历史试跑 |
| [solutions.jsonl](../teacher_outputs/solutions.jsonl) | MATH 原始参考解，字段 `id, official_solution` | 2,100 / 2,100 | 无 `correct` 字段 | 2,100/2,100 |

**已复核。** 六份 Luna 文件合计 18 条，均覆盖相同的 3 个 ID。活跃的 9 条全部有且只有一对 `<solution>` 标签，回复的首尾与标签对应，正文非空，与保存的 `solution` 一致，均可提取 boxed 答案。按 `id` 回查，题面、学科、难度与 `gold` 均与训练池一致。`mistake` 的二进制串题保存的 boxed 内容是 `m+n=73`，标准答案是 `73`，记录中 `correct=true`。表中的 100% 按已保存判分统计，只衡量这批记录的最终答案，不验证每一步论证或代表全池质量。两份 OLD 文件分别与 `f8570e1` 的最初输出内容相同，归档行内的 `format` 仍是 `principle` 或 `mistake`。 [teacher.py:79–87](../teacher.py#L79) · [math_utils.py:11–34](../math_utils.py#L11) · [train_pool.jsonl](../splits/train_pool.jsonl)

三道试跑题分别是 `train/counting_and_probability/446`（Level 5，答案 73）、`train/counting_and_probability/354`（Level 5，答案 117）与 `train/intermediate_algebra/169`（Level 3，答案 502）。其集合与默认 seed 0、不限学科时的洗牌前 3 题一致。具体执行命令没有保存在输出中。各文件行序不同，例如 `mistake.jsonl` 的第 2 行对应其他两份的第 3 行，应按 ID 配对。 [train_pool 第 252 行](../splits/train_pool.jsonl#L252) · [第 270 行](../splits/train_pool.jsonl#L270) · [第 1156 行](../splits/train_pool.jsonl#L1156) · [teacher.py:42–49,66–69](../teacher.py#L42)

**全量状态。** 仓库可确认的活跃教学材料覆盖率为每策略约 0.143%，三策略共同覆盖同样的 3 题。如果组内目标是三种策略覆盖整个 2,100 题池，当前文件每策略尚缺 2,097 题，共 6,291 个题目—策略单元。已存活跃样本没有 `correct=false/null` 或缺标签记录。API 异常或非 `completed` 响应只打印日志，不写入 JSONL，因此无法从现有文件区分未请求的题目和曾失败但未保存的题目，也无法判断仓库外是否已有全量输出。另一个续跑细节是，脚本仅按已写入的 `id` 跳过记录，Prompt 更新或既有记录判错时不会自动替换。 [teacher.py:47–56,66–90](../teacher.py#L47)

**参考解的独立用途。** `export_solutions.py` 读 `train_pool`，从 `id` 取得学科和原始 Parquet 行号，加载对应 train 表，断言原始题面与题池内题面一致，再导出该行的完整 `solution`。已核对导出文件与 `train_pool` 的 ID 一一对应，2,100 条均非空，且每条最后一个 boxed 答案文本均与对应 `gold` 一致。当前已知用途是 viewer 中的人工参考解对照。若用于学生训练，它对应交接所提的 MATH 自带参考解控制组，仍需要独立构造和确认训练接口。 [export_solutions.py:8–22](../export_solutions.py#L8) · [viewer.html:120–140](../teacher_outputs/viewer.html#L120) · [HANDOFF.md:57–63](../HANDOFF.md#L57)

## 4. HTML viewer 位置和用法

viewer 位于 [teacher_outputs/viewer.html](../teacher_outputs/viewer.html)。它用三种活跃输出 ID 的并集生成题目选择器，按 `id` 左右翻页，展示题目、难度、标准答案、MATH 参考解及三种教师正文。顶部显示每种格式的保存数量、正确数、输入/输出和 reasoning tokens、正文长度，以及按文件中硬编码价格计算的费用。全池费用是用试跑均值乘以 2,100 的外推，未计未保存请求，也不是实付账单。当前 viewer 只识别 `mathOnly.jsonl`、`principle.jsonl`、`mistake.jsonl` 与 `solutions.jsonl` 这四个文件名。 [viewer.html:30–47,80–117](../teacher_outputs/viewer.html#L80) · [viewer.html:120–156](../teacher_outputs/viewer.html#L120)

- **直接打开。** 打开 `teacher_outputs/viewer.html`，在文件选择框一次选择同目录中上述四个 JSONL。用下拉、Prev/Next 或左右方向键翻题，用 `raw text` 查看原文。浏览器直接打开本地文件时通常阻止自动 fetch，因而使用文件选择器。 [viewer.html:7–12,144–163](../teacher_outputs/viewer.html#L144)
- **HTTP 自动加载。** 如果需要自动读同目录文件，可在项目根目录按下列方式用 Python 标准库提供本地页面。HTML 使用 CDN 上的 KaTeX 和 marked 渲染数学和 Markdown，加载不到它们时有原文显示路径。本次按代码检查使用方法，未启动服务或浏览器测试。 [viewer.html:7–12,59–77,157–163](../teacher_outputs/viewer.html#L59)

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory teacher_outputs
```

浏览器访问 [本地 viewer](http://127.0.0.1:8000/viewer.html)。“Official solution” 列加载的是 `solutions.jsonl`。只提交 3 题 Luna 输出时，选择器仍只显示这 3 题，尽管参考解文件有 2,100 条。 [viewer.html:80–95,120–140](../teacher_outputs/viewer.html#L80)

## 5. 三种策略实际生成内容的区别

以下对比基于对同一批三道题的现行输出逐条阅读。策略之间既有叙述方式的差别，也出现了不同的数学推导路径。

| 题目 | `mathOnly` | `principle` | `mistake` |
| --- | --- | --- | --- |
| 二进制串无相邻 1（`446`） | 按末位 0/1 分成互斥且穷尽的两类，写出递推与初值，成组展开 `A₂` 至 `A₁₀` 的逐项运算，再约分。 | 开头先介绍等可能样本空间和邻接限制通常怎样通过递推处理，再按末位推导，用小标题组织计数和概率。 | 按前缀 `0` 或 `10` 得到相同递推，随步骤提示分母应包括全部串、递推下标差 2，以及相邻约束不能当成独立事件相乘。 |
| 三属性卡片组合（`354`） | 用集合 `D` 和 `k=|D|` 统一表示变化的坐标，给出每个 `k` 的通式，再求和。 | 开头解释如何独立处理属性、乘法计数、去重复并将有序变无序。实际用 `(9³−27)/6` 直接计算。 | 同样用变化属性数 `k`，但把 `k=1,2,3` 分开算，提醒 `3!` 排列、排除同一卡及最后除以 6。最后一次提醒放在除法之后、boxed 答案之前。 |
| 奇偶递推与起点计数（`169`） | 用等价不等式和模 4 同余构造充要条件，展开偶数、奇数分支，最后用 `0≤k≤501` 算出 502。 | 开头概括「按奇偶拆分、推到需要的项、同余转等差数列」，再用带解释的小标题代入和计数。 | 直接比较 `a₃−x`、`a₄−x`，按 `x mod 4` 拆分，在对应位置提示严格不等号与边界值 `x=1`、等差序列的首尾。 |

行号见 [mathOnly 第 1–3 行](../teacher_outputs/mathOnly.jsonl#L1)、[principle 第 1–3 行](../teacher_outputs/principle.jsonl#L1)、[mistake 第 1–3 行](../teacher_outputs/mistake.jsonl#L1)。MATH 对第三题的参考解在 `x=4k+1` 分支直接写 `a₄<a₁`，而边界 `x=1` 时实际等于。当前 mistake 样本显式说明相等仍不满足题目要求的严格不等式。两份解答给出相同最终答案，这也说明答案判分与逐步质检的区别。 [官方参考解第 1156 行](../teacher_outputs/solutions.jsonl#L1156) · [mistake 第 2 行](../teacher_outputs/mistake.jsonl#L2)

**与旧输出对照。** 两份旧归档和唯一旧示范解文件都用同一批题。`mistakeOLD` 三条均把常见错误集中到解答结束附近的独立小节，现版把提示更多地放进对应步骤。`principleOLD` 已有通用概念，例如无相邻 1 一题先写了等可能概率公式，但只有现版所有三条都以显式 `General strategy` 或 `General strategy and intuition` 开场。旧 `workedSolution` 更接近日常逐步示范。`fac712e` 的初版 `mathOnly` 更紧凑，例如递推题把 15 条编号推导放在同一个 LaTeX 对齐块里；现版加入定义、分类完备性、排列如何计数等简短论证。因而现版 `mathOnly` 的名称应理解为证明式组织，当前样本仍含自然语言。 [mistakeOLD.jsonl](../teacher_outputs/mistakeOLD.jsonl) · [principleOLD.jsonl](../teacher_outputs/principleOLD.jsonl) · [workedSolution.jsonl](../teacher_outputs/workedSolution.jsonl) · [mathOnly.jsonl](../teacher_outputs/mathOnly.jsonl)

### 同题原文摘录

题目 `train/counting_and_probability/446` 要求计算均匀取一个长度为 10 的二进制串时，不含相邻 1 的概率，并求最简分数分子与分母之和。三条回答都数出 144 个合格串，将 `144/1024` 约为 `9/64`，最终答案为 73。下列原文摘自三份 JSONL 的 `solution` 字段。 [训练题第 252 行](../splits/train_pool.jsonl#L252)

- **`mathOnly`** 先定义计数对象，再按末位分类。 [mathOnly.jsonl 第 1 行](../teacher_outputs/mathOnly.jsonl#L1)

  ```text
  Let \(A_n\) denote the number of binary sequences of length \(n\) that contain no two consecutive \(1\)s.

  For \(n\ge 2\), separate these sequences according to their final digit:
  ```

- **`principle`** 先说明等可能样本空间的通用比例公式，再解释何时可以用递推。 [principle.jsonl 第 1 行](../teacher_outputs/principle.jsonl#L1)

  ```text
  For a restriction involving neighboring entries, count valid strings by separating them according to how they end. This often produces a recurrence, avoiding the need to list every string.
  ```

- **`mistake`** 算出总串数后，立即提醒分母必须包含全部串。 [mistake.jsonl 第 1 行](../teacher_outputs/mistake.jsonl#L1)

  ```text
  *Common mistake:* Don’t count only sequences that satisfy the condition when finding the total number of outcomes; the denominator must include **all** sequences.
  ```

### 回答长度与 token 口径

正文字符数按提取的 `solution` 计算，含 Markdown、LaTeX 和换行。API 输出 token 含 reasoning tokens，可见回复近似口径取两者之差，仍包含标签等可见符号。以后训练 token 长度要以学生 tokenizer 和实际 SFT 模板重新计数。 [teacher.py:79–90](../teacher.py#L79) · [viewer.html:51–54,97–114](../teacher_outputs/viewer.html#L97)

| 版本 | 各题正文字符数（`446 / 354 / 169`） | 平均正文字符 | 平均 API 输出 token | 其中平均 reasoning token | 平均输出减 reasoning |
| --- | --- | ---: | ---: | ---: | ---: |
| 当前 `mathOnly` | 1,258 / 1,546 / 1,576 | 1,460 | 1,404.0 | 830.0 | 574.0 |
| 当前 `principle` | 1,438 / 1,595 / 1,743 | 1,592 | 1,094.3 | 590.7 | 503.7 |
| 当前 `mistake` | 1,512 / 1,868 / 1,702 | 1,694 | 1,268.3 | 716.3 | 552.0 |
| `fac712e` 的初版 `mathOnly` | 727 / 504 / 999 | 743.3 | 1,325.0 | 965.7 | 359.3 |
| 历史 `workedSolution` | 943 / 1,348 / 1,222 | 1,171 | 981.7 | 552.0 | 429.7 |
| 历史 `principleOLD` | 1,063 / 1,227 / 1,274 | 1,188 | 1,105.3 | 699.0 | 406.3 |
| 历史 `mistakeOLD` | 1,576 / 1,772 / 1,584 | 1,644 | 1,426.3 | 880.7 | 545.7 |

初版 `mathOnly` 取自 `git show fac712e:teacher_outputs/mathOnly.jsonl`，其他行来自现有六个 JSONL。这批样本中 `mistake` 的平均正文字符数最多，`mathOnly` 的平均 API 输出 token 最多。三题试跑只支持描述本批输出，不能确定全量的长度排序。卡片题也表明，若用当前材料比较训练效果，策略之间可能同时有讲解风格、正文长度和推导方法差异。训练和分析如何处理这些差异需要组内确认。

### 当前输出的逐题 API token 数

每个单元格依次是 `input_tokens / output_tokens / reasoning_tokens`。输出 token 已包含 reasoning。 [mathOnly.jsonl](../teacher_outputs/mathOnly.jsonl) · [principle.jsonl](../teacher_outputs/principle.jsonl) · [mistake.jsonl](../teacher_outputs/mistake.jsonl)

| 题目 ID | `mathOnly` | `principle` | `mistake` |
| --- | ---: | ---: | ---: |
| `train/counting_and_probability/446` | 175 / 962 / 447 | 218 / 846 / 379 | 252 / 843 / 377 |
| `train/counting_and_probability/354` | 284 / 1,541 / 1,034 | 327 / 912 / 516 | 361 / 1,435 / 910 |
| `train/intermediate_algebra/169` | 230 / 1,709 / 1,009 | 273 / 1,525 / 877 | 307 / 1,527 / 862 |

## 6. 学生训练、评估和运行环境

**版本核对。** 本次 6 个提交没有新增学生训练入口、LoRA 配置、SFT 数据转换、训练 checkpoint、学生训练后评估脚本、Controller 或 GPU 配置。`baseline.py`、`baseline_mlx.py`、`math_utils.py`、`make_splits.py`、`summarize.py`、`pass_counts.py`、`run_baseline.sbatch`、`splits/` 和旧 `results/` 均无 diff。新增的 `export_solutions.py` 使用既有 PyArrow，HTML 加入浏览器端 KaTeX/marked CDN。教师答案质检范围仍是最终 boxed 答案。此前 [GPU 环境与远程平台准备](gpu_environment_review.md) 记录的推理环境和 T4 兼容性没有本轮代码变更。 [export_solutions.py:5–21](../export_solutions.py#L5) · [viewer.html:7–12](../teacher_outputs/viewer.html#L7) · [teacher.py:79–87](../teacher.py#L79) · [run_baseline.sbatch:19–43](../run_baseline.sbatch#L19)

### 你的固定策略 SFT + LoRA 已有的输入

- **策略和数据接口可查。** 活跃组名为 `mathOnly / principle / mistake`。已有 3 个完全配对的题目，可用于检查训练样本转换、字段保留与学生 tokenizer 行为。`request` 能追溯版本，`solution` 提供提取后的教学文本，`correct` 提供答案质检信号。将 `question` 和 `solution` 映射到学生的输入和监督目标仍需确认。 [teacher.py:79–87](../teacher.py#L79)
- **评估基础可复用。** `train_pool`、`reward` 与 `test` 仍有 2,100、360、1,193 题。评分函数和 pass@k 汇总已存在。当前 vLLM 入口读取全量 MATH，没有直接指定留出 JSONL、加载 LoRA adapter 或比较三组训练产物的实现。固定策略比较可独立于 Controller，使用新采样的共同基座对照仍需统一口径。 [CLAUDE.md:9–16](../CLAUDE.md#L9) · [baseline.py:22–42,58–80](../baseline.py#L22) · [summarize.py:19–39](../summarize.py#L19)
- **训练方式的状态。** 你的任务按三组独立 SFT + LoRA 来准备，项目交接也提出 LoRA、对照与训练预算匹配。当前代码未规定 SFT 具体样式、loss 范围或训练超参数，也没有验证现有环境适合训练。 [HANDOFF.md:6–13,55–63](../HANDOFF.md#L55)

### 技术建议与训练实现边界

现有数据足以先编写框架无关的数据读取和检查代码。可以从三个当前文件读取记录，以 `(format, id)` 检查重复，用 `id` 与 `train_pool` 联结并核对题面、答案和数据边界，再报告策略交集、缺失、判分状态及文本长度。当前 9 条可作为本地解析和配对样例。建议保留原始 `request` 作为版本溯源字段，等团队确定模板后，用同一个学生 tokenizer 和实际训练格式统计三组 token。最终是否按判分筛选、取共同 ID 或补生成，由组内数据规则决定。 [teacher.py:39–49,79–87](../teacher.py#L39) · [make_splits.py:64–102](../make_splits.py#L64)

现有信息也足以复用最终答案评分函数，定义「模型产物、题目 ID、生成回答、判分」的评估记录，并为固定题集加载和聚合预留接口。实际训练启动和评估加载仍取决于样本映射、loss mask、基座 revision、训练框架以及交付的是完整 checkpoint 还是 adapter。`HANDOFF.md` 的 LoRA、预算匹配与控制组是项目计划。用户承担的 SFT + LoRA 是当前任务范围，具体实现约定见下节待确认事项。 [math_utils.py:24–34](../math_utils.py#L24) · [baseline.py:71–80](../baseline.py#L71) · [HANDOFF.md:6–10,55–63](../HANDOFF.md#L55)

### 开始实现前需向组员确认

1. **策略和材料版本。** `d90388a` 的证明式 `mathOnly` 是否已经冻结？旧 `workedSolution` 是否只保留历史参考？全量由谁生成、是否已有仓库外版本、需覆盖 2,100 全池还是共同子集？交接能否提供三份数据的共同 ID、生成版本和失败或重跑记录？
2. **质检与配对。** 错答、缺失、解析失败和推导有瑕疵分别如何处理？某题只有两种可用材料时是补生成还是剔除？是否需要更细的风格或推导抽检？当前代码可按 ID 对齐并查最终答案，Prompt 更新与已写入 ID 的重跑规则需要另行约定。 [teacher.py:47–56,66–90](../teacher.py#L47)
3. **SFT 样本与 loss。** 需要组内认可的一条真实训练样本，明确学生看到的题面和指令、teaching content 的角色、是否保留 `<solution>` 标签、如何处理 `gold` 和参考解、哪些 token 参与 loss、截断或超长时如何处理。当前 JSONL 是教师 API 记录，训练转换尚未定义。
4. **共同基座与三组可比性。** 确认是否本轮只使用 0.6B、基座与 tokenizer revision、运行的独立性及 checkpoint/adapter 交付格式。需要确认三组预算按题数、训练 tokens、steps 或其他口径对齐，关系到当前样本中的长度差别。选择训练框架、配置和 GPU 平台由组内决定。 [HANDOFF.md:36–49,57–63](../HANDOFF.md#L36)
5. **评估与控制组。** 确认基座新采样、开发验证集、最终 test、Controller reward 的用途及使用时机。约定共同的评分、推理设定和对照，特别是是否需要使用本轮已导出的 2,100 条原始参考解构造额外控制组。 [CLAUDE.md:11–16](../CLAUDE.md#L11) · [HANDOFF.md:57–63](../HANDOFF.md#L57) · [export_solutions.py:13–21](../export_solutions.py#L13)
