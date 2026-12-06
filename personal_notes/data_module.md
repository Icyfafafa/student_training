# Student Training Module 1 数据准备

`student.data.load_samples()` 从现有题目清单和教学材料中按 `id` 读取并构造候选 conversational SFT 样本。当前数据提交为 `cd5a87c`。默认使用 `train_ready`，四种来源都返回 1,884 条。该数量来自实际数据，代码没有固定样本数。 [student/data.py:47](../student/data.py#L47) · [train_ready.jsonl](../splits/train_ready.jsonl)

## 新增文件和目录

```text
student/
└── data.py
tests/
└── test_data.py
personal_notes/
└── data_module.md
```

- `student/data.py` 提供可导入的数据读取、ID 匹配、校验与候选样本构造。路径基于模块所在仓库定位，依赖只用 Python 标准库。 [student/data.py:1–15](../student/data.py#L1)
- `tests/test_data.py` 包含真实仓库数据的集成检查，以及在临时目录内构造的错误输入测试。 [tests/test_data.py:20](../tests/test_data.py#L20)
- `personal_notes/data_module.md` 记录接口、验证结果和完整真实输出。

## 调用接口

```python
from student.data import load_samples

all_math_samples = load_samples("mathOnly")
pilot_samples = load_samples(
    "human",
    split="train_ready",
    question_ids=[
        "train/counting_and_probability/354",
        "train/counting_and_probability/446",
    ],
)
```

| 参数 | 含义 |
| --- | --- |
| `strategy` | `mathOnly`、`principle` 和 `mistake` 从同名主 JSONL 读 `solution`。`human` 从 `teacher_outputs/solutions.jsonl` 读 `official_solution`。 |
| `split` | 已存在的 `splits/<split>.jsonl` 清单基名，省略扩展名。默认 `train_ready`。不重新划分题目。 |
| `question_ids` | 可选有序序列，例如 list 或 tuple。所有 ID 都必须属于所选 split 且不重复。省略时按 split 顺序，指定时按调用者提供的顺序。显式传空序列返回空列表。 |

函数返回字典列表。每条记录只输出 `id` 与 `messages`，第一个消息是原始题面，第二个消息是该策略字段中的完整解答。字符串按 JSON 解码后的原值返回，包含原始空白、换行、Markdown 与 LaTeX。`request`、`response`、`usage`、`gold` 和判分信息均不进入消息。 [student/data.py:77–106](../student/data.py#L77)

## 数据校验与范围

- **文件和 ID。** 两份输入 JSONL 都会建 ID 索引。无效 JSON、非对象行、缺失或空 ID、重复 ID 都会报 `ValueError`。重复记录的报错包含两个行号。所选 ID 不在 split 或在策略文件中没有对应解答时，函数会明确报错。文件不存在或不可读时由 Python 抛出文件错误。 [student/data.py:18–43](../student/data.py#L18) · [student/data.py:56–89](../student/data.py#L56)
- **题面与教师输出。** 所选题目的题面和对应解答字段必须是非空字符串。教师记录要求 `correct is True`，包括经上游复判后被标记为正确的记录，且 `format`、`question`、`subject`、`level` 与 `gold` 必须匹配策略和题单。人工参考解记录只有 ID 和正文，匹配以 ID 为准。模块信任上游的正确性标记，没有重复执行最终答案判分。 [student/data.py:77–97](../student/data.py#L77) · [split_correct.py:27–47](../split_correct.py#L27) · [export_solutions.py:13–21](../export_solutions.py#L13)
- **失败处理。** 函数不会静默跳过选中的题、补齐缺失回答或回退到其他策略。像 `train_pool` 这种范围更大的 split 可以用来查其中一个子集，但其所有题目未必都有对应策略的可用解答。对 JSON 对象、ID 和重复的检查覆盖整个输入文件，题面、解答和题目元数据校验针对所选题目。组内仓库说明将 `train_ready` 标为三种策略共同可用的清单。 [student/data.py:25–43](../student/data.py#L25) · [student/data.py:61–97](../student/data.py#L61) · [CLAUDE.md:20–23](../CLAUDE.md#L20)

当前 `messages` 是候选接口。最终 chat template、Tokenizer、实验所用格式和 loss mask 尚未确定。本模块只从已有数据读取，不涉及模型加载、训练或评估。每次调用独立读取输入文件并在内存中返回样本。

## 实际验证

在项目根目录实际执行以下命令，Python 3.12.5 报告 11 项测试全部通过。

```powershell
python -B -m unittest discover -s tests -p test_data.py -v
```

| 来源 | 默认 `train_ready` 返回数 |
| --- | ---: |
| `mathOnly` | 1,884 |
| `principle` | 1,884 |
| `mistake` | 1,884 |
| `human` | 1,884 |

真实数据测试逐一核对了四种来源的完整 ID 顺序，比较了同一道题返回的题面和各自原始解答，并用逆序的两个 ID 检验了调用者指定的顺序。临时输入测试覆盖无效策略和 split 名、重复 ID、缺失题目、缺失字段、空解答、非布尔正确标记、题目信息不一致与无效 JSON。保留的首尾空白和已复判正确的记录也经过检查。实现和运行验证前后，`splits/` 与 `teacher_outputs/` 中全部 17 个 JSONL 文件的 SHA-256 逐文件相同。 [tests/test_data.py:20–134](../tests/test_data.py#L20)

## 同一道真实题目的完整样本

以下四个 JSON 对象均直接来自运行 `load_samples()` 的返回值，题目 ID 为 `train/counting_and_probability/446`。JSON 中的 `\n` 和 `\\` 是文本的标准转义。四种来源都保留了同一完整题面与各自完整的解答。 [train_pool.jsonl 第 252 行](../splits/train_pool.jsonl#L252) · [mathOnly.jsonl 第 1 行](../teacher_outputs/mathOnly.jsonl#L1) · [principle.jsonl 第 1 行](../teacher_outputs/principle.jsonl#L1) · [mistake.jsonl 第 1 行](../teacher_outputs/mistake.jsonl#L1) · [solutions.jsonl 第 252 行](../teacher_outputs/solutions.jsonl#L252)

### mathOnly

```json
{
  "id": "train/counting_and_probability/446",
  "messages": [
    {
      "role": "user",
      "content": "A sequence of ten $0$s and/or $1$s is randomly generated. If the probability that the sequence does not contain two consecutive $1$s can be written in the form $\\dfrac{m}{n}$, where $m,n$ are relatively prime positive integers, find $m+n$.\n"
    },
    {
      "role": "assistant",
      "content": "Let \\(A_n\\) denote the number of binary sequences of length \\(n\\) that contain no two consecutive \\(1\\)s.\n\nFor \\(n\\ge 2\\), separate these sequences according to their final digit:\n\n- If the final digit is \\(0\\), the first \\(n-1\\) digits may be any valid sequence, giving \\(A_{n-1}\\) possibilities.\n- If the final digit is \\(1\\), the preceding digit must be \\(0\\). The first \\(n-2\\) digits may then be any valid sequence, giving \\(A_{n-2}\\) possibilities.\n\nThese two cases are disjoint and include every valid sequence, so\n\\[\nA_n=A_{n-1}+A_{n-2}.\n\\]\nThe initial values are \\(A_0=1\\), corresponding to the empty sequence, and \\(A_1=2\\), corresponding to \\(0\\) and \\(1\\). Thus,\n\\[\n\\begin{aligned}\nA_2&=A_1+A_0=2+1=3,\\\\\nA_3&=A_2+A_1=3+2=5,\\\\\nA_4&=A_3+A_2=5+3=8,\\\\\nA_5&=A_4+A_3=8+5=13,\\\\\nA_6&=A_5+A_4=13+8=21,\\\\\nA_7&=A_6+A_5=21+13=34,\\\\\nA_8&=A_7+A_6=34+21=55,\\\\\nA_9&=A_8+A_7=55+34=89,\\\\\nA_{10}&=A_9+A_8=89+55=144.\n\\end{aligned}\n\\]\n\nThere are \\(2^{10}=1024\\) equally likely sequences of ten \\(0\\)s and \\(1\\)s. Therefore, the probability of obtaining a sequence with no two consecutive \\(1\\)s is\n\\[\n\\frac{144}{1024}=\\frac{9}{64},\n\\]\nwhere the reduction follows by dividing numerator and denominator by \\(16\\). Hence \\(m=9\\), \\(n=64\\), and\n\\[\nm+n=9+64=\\boxed{73}.\n\\]"
    }
  ]
}
```

### principle

```json
{
  "id": "train/counting_and_probability/446",
  "messages": [
    {
      "role": "user",
      "content": "A sequence of ten $0$s and/or $1$s is randomly generated. If the probability that the sequence does not contain two consecutive $1$s can be written in the form $\\dfrac{m}{n}$, where $m,n$ are relatively prime positive integers, find $m+n$.\n"
    },
    {
      "role": "assistant",
      "content": "**General strategy:** When a sequence is chosen uniformly from all strings of a fixed length, its probability of satisfying a condition is\n\\[\n\\frac{\\text{number of strings that satisfy the condition}}{\\text{total number of strings}}.\n\\]\nFor a restriction involving neighboring entries, count valid strings by separating them according to how they end. This often produces a recurrence, avoiding the need to list every string.\n\n**Step 1: Count all possible sequences.**  \nEach of the 10 positions can be either \\(0\\) or \\(1\\), so the total number of sequences is\n\\[\n2^{10}=1024.\n\\]\n\n**Step 2: Count sequences with no consecutive \\(1\\)s.**  \nLet \\(a_n\\) be the number of length-\\(n\\) sequences with no two consecutive \\(1\\)s.\n\nA valid sequence of length \\(n\\) either:\n\n- ends in \\(0\\), in which case its first \\(n-1\\) entries can be any valid sequence, giving \\(a_{n-1}\\) choices; or\n- ends in \\(1\\), in which case the previous entry must be \\(0\\), leaving a valid sequence of length \\(n-2\\), giving \\(a_{n-2}\\) choices.\n\nTherefore,\n\\[\na_n=a_{n-1}+a_{n-2}.\n\\]\nThe initial values are \\(a_0=1\\) (the empty sequence) and \\(a_1=2\\). Applying the recurrence gives\n\\[\na_2=3,\\ a_3=5,\\ a_4=8,\\ a_5=13,\\ a_6=21,\\ a_7=34,\\ a_8=55,\\ a_9=89,\\ a_{10}=144.\n\\]\n\n**Step 3: Find and simplify the probability.**  \nSince all \\(1024\\) sequences are equally likely,\n\\[\nP=\\frac{144}{1024}=\\frac{9}{64}.\n\\]\nThus \\(m=9\\) and \\(n=64\\), so\n\\[\nm+n=9+64=\\boxed{73}.\n\\]"
    }
  ]
}
```

### mistake

```json
{
  "id": "train/counting_and_probability/446",
  "messages": [
    {
      "role": "user",
      "content": "A sequence of ten $0$s and/or $1$s is randomly generated. If the probability that the sequence does not contain two consecutive $1$s can be written in the form $\\dfrac{m}{n}$, where $m,n$ are relatively prime positive integers, find $m+n$.\n"
    },
    {
      "role": "assistant",
      "content": "**Step 1: Count all possible sequences.**  \nEach of the 10 positions can be either 0 or 1, so the total number of equally likely sequences is\n\\[\n2^{10}=1024.\n\\]\n*Common mistake:* Don’t count only sequences that satisfy the condition when finding the total number of outcomes; the denominator must include **all** sequences.\n\n**Step 2: Count sequences with no two consecutive 1s.**  \nLet \\(A_n\\) be the number of valid sequences of length \\(n\\). A valid sequence either:\n\n- begins with \\(0\\), followed by any valid sequence of length \\(n-1\\); or\n- begins with \\(10\\), followed by any valid sequence of length \\(n-2\\).\n\nTherefore,\n\\[\nA_n=A_{n-1}+A_{n-2}.\n\\]\nThe starting values are \\(A_0=1\\) (the empty sequence) and \\(A_1=2\\) (the sequences \\(0,1\\)). Applying the recurrence gives\n\\[\nA_2=3,\\ A_3=5,\\ A_4=8,\\ A_5=13,\\ A_6=21,\\ A_7=34,\\ A_8=55,\\ A_9=89,\\ A_{10}=144.\n\\]\n*Common mistake:* When the sequence begins with \\(1\\), the next digit must be \\(0\\), which is why that case contributes \\(A_{n-2}\\), not \\(A_{n-1}\\). Also, be careful not to shift the recurrence’s starting values and miscount the length-10 result.\n\n**Step 3: Find and simplify the probability.**\n\\[\nP=\\frac{144}{1024}=\\frac{9}{64}.\n\\]\n*Common mistake:* Don’t treat the different “no consecutive 1s” restrictions as independent events and multiply probabilities for each adjacent pair. The recurrence counts whole sequences directly. Also, reduce the fraction before identifying \\(m\\) and \\(n\\).\n\nThus \\(m=9\\), \\(n=64\\), and\n\\[\n\\boxed{m+n=73}.\n\\]"
    }
  ]
}
```

### human

```json
{
  "id": "train/counting_and_probability/446",
  "messages": [
    {
      "role": "user",
      "content": "A sequence of ten $0$s and/or $1$s is randomly generated. If the probability that the sequence does not contain two consecutive $1$s can be written in the form $\\dfrac{m}{n}$, where $m,n$ are relatively prime positive integers, find $m+n$.\n"
    },
    {
      "role": "assistant",
      "content": "Let $a_n$ denote the number of sequences of length $n$ that do not contain consecutive $1$s. A sequence of length $n$ must either end in a $0$ or a $1$. If the string of length $n$ ends in a $0$, this string could have been formed by appending a $0$ to any sequence of length $n-1$, of which there are $a_{n-1}$ such strings. If the string of length $n$ ends in a $1$, this string could have been formed by appending a $01$ (to avoid consecutive $1$s) to any sequence of length $n-2$, of which there are $a_{n-2}$ such strings. Thus, we have the recursion\\[a_n = a_{n-1} + a_{n-2}\\]Solving for initial conditions, we find $a_1 = 2, a_2 = 3$. Thus we have the Fibonacci sequence with shifted indices; indeed $a_n = F_{n+2}$, so $a_{10} = F_{12} = 144$. The probability is $\\frac{144}{2^{10}} = \\frac{9}{64}$, and $m+n=\\boxed{73}$."
    }
  ]
}
```
