# 学生模型微调原始数据检查

检查对象为当前本地 `main` 的 HEAD `cd5a87c`。相较 `d90388a` 的三题试跑，本次提交新增全池教师响应、筛除归档和两份划分。三种策略在主文件及各自筛除档合并后均覆盖整池 2,100 个 ID，**三种主文件与人工参考解可一一配对的共同集合为 1,884 道题**。其余 216 道至少有一种策略尚无可用解答。本节的真实样例仍来自当前四份主文件，逐条确认与上一次引用的文本一致。 [CLAUDE.md:17–25](../CLAUDE.md#L17) · [split_correct.py:36–62](../split_correct.py#L36)

## 1. 同一道题的四份完整解答

选取 `train/counting_and_probability/446`，学科为 `counting_and_probability`，难度为 `Level 5`。以下保留仓库中解答字段的完整正文、原始英文、Markdown 和 LaTeX，使用代码块显示以便查看原文。

**原始题目。** 来自 `question`，三份教师记录均与训练题池的原始题面一致。 [train_pool.jsonl 第 252 行](../splits/train_pool.jsonl#L252)

```text
A sequence of ten $0$s and/or $1$s is randomly generated. If the probability that the sequence does not contain two consecutive $1$s can be written in the form $\dfrac{m}{n}$, where $m,n$ are relatively prime positive integers, find $m+n$.
```

**Gold Answer** 为 `73`，它在三条教师记录中的实际 JSON 类型是字符串。人工参考解也以这个数值作为最终答案。

### mathOnly · 正式证明式

来源为 [mathOnly.jsonl 第 1 行](../teacher_outputs/mathOnly.jsonl#L1) 的 `solution`，共 1,258 字符。

```text
Let \(A_n\) denote the number of binary sequences of length \(n\) that contain no two consecutive \(1\)s.

For \(n\ge 2\), separate these sequences according to their final digit:

- If the final digit is \(0\), the first \(n-1\) digits may be any valid sequence, giving \(A_{n-1}\) possibilities.
- If the final digit is \(1\), the preceding digit must be \(0\). The first \(n-2\) digits may then be any valid sequence, giving \(A_{n-2}\) possibilities.

These two cases are disjoint and include every valid sequence, so
\[
A_n=A_{n-1}+A_{n-2}.
\]
The initial values are \(A_0=1\), corresponding to the empty sequence, and \(A_1=2\), corresponding to \(0\) and \(1\). Thus,
\[
\begin{aligned}
A_2&=A_1+A_0=2+1=3,\\
A_3&=A_2+A_1=3+2=5,\\
A_4&=A_3+A_2=5+3=8,\\
A_5&=A_4+A_3=8+5=13,\\
A_6&=A_5+A_4=13+8=21,\\
A_7&=A_6+A_5=21+13=34,\\
A_8&=A_7+A_6=34+21=55,\\
A_9&=A_8+A_7=55+34=89,\\
A_{10}&=A_9+A_8=89+55=144.
\end{aligned}
\]

There are \(2^{10}=1024\) equally likely sequences of ten \(0\)s and \(1\)s. Therefore, the probability of obtaining a sequence with no two consecutive \(1\)s is
\[
\frac{144}{1024}=\frac{9}{64},
\]
where the reduction follows by dividing numerator and denominator by \(16\). Hence \(m=9\), \(n=64\), and
\[
m+n=9+64=\boxed{73}.
\]
```

### principle · 原理优先

来源为 [principle.jsonl 第 1 行](../teacher_outputs/principle.jsonl#L1) 的 `solution`，共 1,438 字符。

```text
**General strategy:** When a sequence is chosen uniformly from all strings of a fixed length, its probability of satisfying a condition is
\[
\frac{\text{number of strings that satisfy the condition}}{\text{total number of strings}}.
\]
For a restriction involving neighboring entries, count valid strings by separating them according to how they end. This often produces a recurrence, avoiding the need to list every string.

**Step 1: Count all possible sequences.**  
Each of the 10 positions can be either \(0\) or \(1\), so the total number of sequences is
\[
2^{10}=1024.
\]

**Step 2: Count sequences with no consecutive \(1\)s.**  
Let \(a_n\) be the number of length-\(n\) sequences with no two consecutive \(1\)s.

A valid sequence of length \(n\) either:

- ends in \(0\), in which case its first \(n-1\) entries can be any valid sequence, giving \(a_{n-1}\) choices; or
- ends in \(1\), in which case the previous entry must be \(0\), leaving a valid sequence of length \(n-2\), giving \(a_{n-2}\) choices.

Therefore,
\[
a_n=a_{n-1}+a_{n-2}.
\]
The initial values are \(a_0=1\) (the empty sequence) and \(a_1=2\). Applying the recurrence gives
\[
a_2=3,\ a_3=5,\ a_4=8,\ a_5=13,\ a_6=21,\ a_7=34,\ a_8=55,\ a_9=89,\ a_{10}=144.
\]

**Step 3: Find and simplify the probability.**  
Since all \(1024\) sequences are equally likely,
\[
P=\frac{144}{1024}=\frac{9}{64}.
\]
Thus \(m=9\) and \(n=64\), so
\[
m+n=9+64=\boxed{73}.
\]
```

### mistake · 解题步骤内提示常见错误

来源为 [mistake.jsonl 第 1 行](../teacher_outputs/mistake.jsonl#L1) 的 `solution`，共 1,512 字符。

```text
**Step 1: Count all possible sequences.**  
Each of the 10 positions can be either 0 or 1, so the total number of equally likely sequences is
\[
2^{10}=1024.
\]
*Common mistake:* Don’t count only sequences that satisfy the condition when finding the total number of outcomes; the denominator must include **all** sequences.

**Step 2: Count sequences with no two consecutive 1s.**  
Let \(A_n\) be the number of valid sequences of length \(n\). A valid sequence either:

- begins with \(0\), followed by any valid sequence of length \(n-1\); or
- begins with \(10\), followed by any valid sequence of length \(n-2\).

Therefore,
\[
A_n=A_{n-1}+A_{n-2}.
\]
The starting values are \(A_0=1\) (the empty sequence) and \(A_1=2\) (the sequences \(0,1\)). Applying the recurrence gives
\[
A_2=3,\ A_3=5,\ A_4=8,\ A_5=13,\ A_6=21,\ A_7=34,\ A_8=55,\ A_9=89,\ A_{10}=144.
\]
*Common mistake:* When the sequence begins with \(1\), the next digit must be \(0\), which is why that case contributes \(A_{n-2}\), not \(A_{n-1}\). Also, be careful not to shift the recurrence’s starting values and miscount the length-10 result.

**Step 3: Find and simplify the probability.**
\[
P=\frac{144}{1024}=\frac{9}{64}.
\]
*Common mistake:* Don’t treat the different “no consecutive 1s” restrictions as independent events and multiply probabilities for each adjacent pair. The recurrence counts whole sequences directly. Also, reduce the fraction before identifying \(m\) and \(n\).

Thus \(m=9\), \(n=64\), and
\[
\boxed{m+n=73}.
\]
```

### MATH 人工参考解答

来源为 [solutions.jsonl 第 252 行](../teacher_outputs/solutions.jsonl#L252) 的 `official_solution`，共 829 字符。

```text
Let $a_n$ denote the number of sequences of length $n$ that do not contain consecutive $1$s. A sequence of length $n$ must either end in a $0$ or a $1$. If the string of length $n$ ends in a $0$, this string could have been formed by appending a $0$ to any sequence of length $n-1$, of which there are $a_{n-1}$ such strings. If the string of length $n$ ends in a $1$, this string could have been formed by appending a $01$ (to avoid consecutive $1$s) to any sequence of length $n-2$, of which there are $a_{n-2}$ such strings. Thus, we have the recursion\[a_n = a_{n-1} + a_{n-2}\]Solving for initial conditions, we find $a_1 = 2, a_2 = 3$. Thus we have the Fibonacci sequence with shifted indices; indeed $a_n = F_{n+2}$, so $a_{10} = F_{12} = 144$. The probability is $\frac{144}{2^{10}} = \frac{9}{64}$, and $m+n=\boxed{73}$.
```

## 2. 四种 JSONL 的实际字段结构

各文件一行对应一个 JSON 对象。下面的 JSON 用类型名标示字段结构，字段来自实际记录。三个教师文件共用以下必需的顶层和嵌套结构，筛选脚本也会在部分行加入可选字段。 [mathOnly.jsonl 第 1 行](../teacher_outputs/mathOnly.jsonl#L1) · [principle.jsonl 第 1 行](../teacher_outputs/principle.jsonl#L1) · [mistake.jsonl 第 1 行](../teacher_outputs/mistake.jsonl#L1)

```json
{
  "id": "string",
  "subject": "string",
  "level": "string",
  "question": "string",
  "gold": "string",
  "format": "string",
  "model": "string",
  "effort": "string",
  "request": "string",
  "response": "string",
  "solution": "string",
  "correct": "boolean",
  "usage": {
    "input_tokens": "integer",
    "input_tokens_details": {
      "cache_write_tokens": "integer",
      "cached_tokens": "integer",
      "cache_write_tokens_details": {
        "ttl_12h_tokens": "integer",
        "ttl_30m_tokens": "integer"
      }
    },
    "output_tokens": "integer",
    "output_tokens_details": {
      "reasoning_tokens": "integer"
    },
    "total_tokens": "integer"
  }
}
```

当前三份教师主输出还会条件写入布尔键 `"regraded": true`。检查到 `mathOnly` 40 条、`principle` 31 条、`mistake` 36 条带该键。该标记由 `split_correct.py` 写入，表示生成时未被判为正确，而在规范化答案后复判通过，随后将 `correct` 更新为 `true`。原始 `response`、`solution` 与 `gold` 保持在记录中。第 1 节的三个样例都没有该可选字段。 [split_correct.py:20–47](../split_correct.py#L20)

`solutions.jsonl` 的实际字段结构如下。 [solutions.jsonl 第 252 行](../teacher_outputs/solutions.jsonl#L252)

```json
{
  "id": "string",
  "official_solution": "string"
}
```

| 教师记录字段 | 含义及来源 |
| --- | --- |
| `id` | 可跨文件使用的题目键，形如 `split/subject/行号`。行号从 0 开始，指向原始学科 Parquet 内的行。 |
| `subject`、`level` | 学科目录名及原始 MATH 难度标签，由题池记录提供。 |
| `question` | 原始 MATH `problem` 文本，由题池直接复制到 JSONL。构建教师请求时只在拼接前对题面调用 `strip()`。 |
| `gold` | 标准最终答案字符串。加载 MATH 时从人工解答的最后一个完整 `\boxed{...}` 中提取括号内文本。教师 API 请求只包含模板和题面，`gold` 供返回后判分。 |
| `format`、`model`、`effort` | 分别为所选教学策略、API 实际返回的模型名称和传给 API 的推理强度。当前三种值为 `mathOnly`／`principle`／`mistake`，示例模型为 `gpt-6-luna`，强度为 `high`。 |
| `request` | 实际发给 Responses API 的文本，由当前策略模板、空行、`Problem:` 和去首尾空白后的题面组成。 |
| `response` | 已完成 API 响应的完整可见文本，即 `resp.output_text`，保留 `<solution>` 标签及模型可能在标签外生成的文字。 |
| `solution` | 从 `response` 用跨行正则 `<solution>(.*)</solution>` 提取的内部正文，再去首尾空白。没有匹配时存为 JSON `null`。第 1 节展示的三份教师文本均是此字段。 |
| `correct` | `solution` 非空、且能提取非空的 boxed 答案时，调用 `is_correct(gold, solution)` 写入 `true` 或 `false`。没有可检查的答案时写 `null`。筛选后，复判通过的记录会更新该标记。 |
| `usage.input_tokens`、`usage.output_tokens`、`usage.total_tokens` | API 报告的输入、输出及总 token 数。输出 token 含记账用的 reasoning tokens，字符长度统计独立于这些计数。 |
| `usage.input_tokens_details.cached_tokens`、`cache_write_tokens` | 输入 token 的缓存命中量与写入量。记录中的 `usage` 字段来自 SDK 对每次请求用量的序列化。 |
| `usage.input_tokens_details.cache_write_tokens_details.ttl_12h_tokens`、`ttl_30m_tokens` | 按 12 小时与 30 分钟生存期分别记录的缓存写入 token 数，属于 API 用量明细。 |
| `usage.output_tokens_details.reasoning_tokens` | API 报告的推理 token 数。该字段只存数量。 |

字段组装与解析依据为 [teacher.py:39–64](../teacher.py#L39)、[teacher.py:76–90](../teacher.py#L76)、[math_utils.py:11–47](../math_utils.py#L11)。

| 人工参考解字段 | 含义及来源 |
| --- | --- |
| `id` | 从 `splits/train_pool.jsonl` 复制的题目键。导出脚本按此键定位原始 train Parquet 的学科和行号，写出前断言原始题面与题池题面相同。 |
| `official_solution` | 原始 MATH Parquet 的完整 `solution` 字段，含参考推导与最终 boxed 答案。文件没有 `question`、`gold`、`response` 或 `correct` 列。需要题面和 Gold 时可用 `id` 查题池。 |

依据为 [export_solutions.py:13–21](../export_solutions.py#L13) 和 [math_utils.py:37–47](../math_utils.py#L37)。

### response、solution 和 correct 在本题上的实际区别

| 策略 | `response` 字符 | `solution` 字符 | 最后一个 boxed 内容 | 保存的 `correct` |
| --- | ---: | ---: | --- | --- |
| `mathOnly` | 1,281 | 1,258 | `73` | `true` |
| `principle` | 1,461 | 1,438 | `73` | `true` |
| `mistake` | 1,535 | 1,512 | `m+n=73` | `true` |

本题三条 `response` 都恰好由开标签、换行、完整 `solution`、换行、闭标签组成，因此与 `solution` 相差 23 字符。三条的 `question` 是同一段题面，`gold` 均为 `"73"`。`mistake` 保存的 `correct=true` 与 boxed 文本不完全相同并不矛盾。`is_correct()` 先尝试去简单 `\text{...}` 包装和空格后的文本匹配，再尝试用 Math-Verify 做数学等价判断，异常时回退到去首尾空白的文本比较。本次读取保存的判分，并单独核对 boxed 文本，没有重新运行 Math-Verify。该字段只给最终答案评分。 [teacher.py:79–87](../teacher.py#L79) · [math_utils.py:11–34](../math_utils.py#L11) · [mistake.jsonl 第 1 行](../teacher_outputs/mistake.jsonl#L1)

## 3. 按题目 ID 的对应关系

三种主输出和参考解各自没有重复 ID，所有 ID 均属于 `train_pool`。参考解有 2,100 个 ID，与整个题池逐条对应。三种主输出的 ID 集合不同，交集正好是 `train_ready.jsonl` 的 1,884 个 ID。它们在四份文件中均可一对一配对。其余 216 个 ID 恰好组成 `train_rerun.jsonl`。两份划分无交集，合并后覆盖整个题池，逐条都与原题池记录一致。 [train_ready.jsonl](../splits/train_ready.jsonl) · [train_rerun.jsonl](../splits/train_rerun.jsonl) · [train_pool.jsonl](../splits/train_pool.jsonl) · [split_correct.py:57–62](../split_correct.py#L57)

| 当前可用的策略数 | 题目数 | 涉及的 ID |
| --- | ---: | --- |
| 3 | 1,884 | `train_ready`，四份主文件均可配对 |
| 2 | 148 | `train_rerun` 中只缺一种可用输出 |
| 1 | 27 | `train_rerun` 中缺两种可用输出 |
| 0 | 41 | `train_rerun` 中三种可用输出都缺 |

只缺 `mathOnly`、`principle` 或 `mistake` 的题分别为 98、21、29 道。缺两种的 27 道中，同时缺 `mathOnly/principle` 为 4 道，缺 `mathOnly/mistake` 为 10 道，缺 `principle/mistake` 为 13 道。三种主输出保存顺序可不同，应按 `id` 联结。 [mathOnly.jsonl](../teacher_outputs/mathOnly.jsonl) · [principle.jsonl](../teacher_outputs/principle.jsonl) · [mistake.jsonl](../teacher_outputs/mistake.jsonl)

## 4. 文件统计与完整性

长度用解码后的 Unicode 字符数（Python `len`），计入换行、Markdown 和 LaTeX。教师文件计 `solution`，参考解计 `official_solution`。缺失、显式 `null` 与空白字符串按必需字段逐项检查，包括 `usage` 的嵌套字段。条件写入的 `regraded` 不列入缺失项。 [teacher.py:79–87](../teacher.py#L79) · [split_correct.py:41–53](../split_correct.py#L41) · [export_solutions.py:19–21](../export_solutions.py#L19)

| 当前文件 | 记录数 | 唯一 ID | 保留记录的正确率 | `regraded=true` | 缺失 / null / 空白 | 解答字符数（最短 / 中位 / 平均 / 最长 / 总计） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [mathOnly.jsonl](../teacher_outputs/mathOnly.jsonl) | 1,947 | 1,947 | 1,947/1,947（100%） | 40 | 0 / 0 / 0 | 190 / 960 / 1,096.99 / 5,935 / 2,135,832 |
| [principle.jsonl](../teacher_outputs/principle.jsonl) | 2,021 | 2,021 | 2,021/2,021（100%） | 31 | 0 / 0 / 0 | 410 / 1,378 / 1,475.21 / 4,170 / 2,981,392 |
| [mistake.jsonl](../teacher_outputs/mistake.jsonl) | 2,007 | 2,007 | 2,007/2,007（100%） | 36 | 0 / 0 / 0 | 287 / 1,296 / 1,378.69 / 3,737 / 2,767,024 |
| [solutions.jsonl](../teacher_outputs/solutions.jsonl) | 2,100 | 2,100 | 不适用 | 0 | 0 / 0 / 0 | 76 / 629.5 / 767.57 / 6,767 / 1,611,903 |

- 三份主输出的 5,975 条记录均有且仅有一对 `<solution>` 标签，按代码重新提取的正文与保存的 `solution` 一致，且均可提取 boxed 答案。所有记录的题面、学科、难度、`gold` 都与训练题池一致，`request` 与当前对应模板加题面逐条一致。 [teacher.py:39–54,79–87](../teacher.py#L39)
- 参考解的 2,100 条均有非空正文，最后一个 boxed 文本均与同 ID 的 `gold` 逐字一致。这是对参考解字段与提取结果的一致性检查。 [math_utils.py:37–47](../math_utils.py#L37) · [solutions.jsonl](../teacher_outputs/solutions.jsonl)

### 筛除归档和正确率口径

`split_correct.py` 先要求非空解答及可提取的 boxed 答案，然后接受原判正确的记录，或将答案去掉某些格式差异后重新判分。每个格式每题保留首条可用记录，其余记录追加到 `teacher_outputs/rejected/`，再用三种格式保留 ID 的交集写出 `train_ready`。因此主输出全为 `correct=true` 是筛选结果。 [split_correct.py:17–33,36–62](../split_correct.py#L20)

| 筛除文件 | 记录数 | 原 `correct`（true / false / null） | 显式 null（solution / correct） | 非空解答数 | 非空解答字符数（最短 / 中位 / 平均 / 最长 / 总计） |
| --- | ---: | ---: | ---: | ---: | --- |
| [mathOnly.jsonl](../teacher_outputs/rejected/mathOnly.jsonl) | 171 | 16 / 75 / 80 | 79 / 80 | 92 | 361 / 965 / 1,104.93 / 3,624 / 101,654 |
| [principle.jsonl](../teacher_outputs/rejected/principle.jsonl) | 79 | 0 / 76 / 3 | 3 / 3 | 76 | 721 / 1,487 / 1,570.53 / 3,555 / 119,360 |
| [mistake.jsonl](../teacher_outputs/rejected/mistake.jsonl) | 93 | 0 / 84 / 9 | 9 / 9 | 84 | 517 / 1,362 / 1,422.01 / 2,750 / 119,449 |

筛除文件的必需字段均存在，未发现空白字符串。`mathOnly` 筛除文件有 18 个 ID 同时出现在其主文件里，这些是同一策略和题目的额外记录。其中 16 条原判正确，仍因该 ID 已有保留记录而在筛除归档中。另两种策略当前没有这类 ID 重叠。将同策略的主文件和筛除文件按 ID 取并集，三种策略各自都覆盖 2,100 题。这表示每种策略都留下了覆盖全池的已保存响应记录。未保存的 API 失败次数仍无法由 JSONL 判断。 [split_correct.py:41–55](../split_correct.py#L41) · [teacher.py:66–90](../teacher.py#L66)

| 策略 | 当前可见记录的原判正确占比 | 题池可用覆盖 | 尚无可用解答的题数 |
| --- | ---: | ---: | ---: |
| `mathOnly` | 1,923/2,118（90.79%） | 1,947/2,100（92.71%） | 153 |
| `principle` | 1,990/2,100（94.76%） | 2,021/2,100（96.24%） | 79 |
| `mistake` | 1,971/2,100（93.86%） | 2,007/2,100（95.57%） | 93 |

原判正确占比把本轮主文件和筛除档的记录合并，主文件中带 `regraded=true` 的行从原判正确分子扣除。该列以记录为单位，`mathOnly` 含重复 ID，且无法计入未写盘的 API 失败。题池可用覆盖以保留的唯一 ID 为单位，包含复判通过的记录。本次按实际文件统计，未重新调用 Math-Verify。 [split_correct.py:27–53](../split_correct.py#L27)

### 对当前微调数据检查的结论

仓库文档明确指定三种固定策略共有的数据清单为 `splits/train_ready.jsonl`。该文件本身仍是题目元数据，同一题的教学正文分别在三份主输出的 `solution` 中，人工参考解在 `official_solution` 中。1,884 个共同 ID 已具备各取一份真实解答的条件。当前清单和原始记录未规定 SFT 字段映射或训练 loss 的范围。 [CLAUDE.md:20–25](../CLAUDE.md#L20) · [split_correct.py:57–62](../split_correct.py#L57)
