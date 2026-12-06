# Qwen3 Tokenization 与监督边界实验

当前数据检查基于 Git 提交 `cd5a87c` 和 Module 1 的 `student.data.load_samples()`。四种来源均使用 `train_ready` 的相同 ID 和顺序，共 1,884 道题。示例题 `train/counting_and_probability/446` 在四种来源中均存在，使用了其原始题面和完整解答。

## 1. 环境与 Tokenizer 配置

| 项目 | 仓库事实或实际检查结果 |
| --- | --- |
| 原环境 | Windows，默认 Python 3.12.5。实验前的当前解释器未安装 Transformers、Tokenizers、Jinja2、Hugging Face Hub 或 PyTorch。默认 Hugging Face 缓存目录存在，未找到该模型对应快照；项目的 `models/Qwen3-0.6B` 也不存在。 |
| 临时实验环境 | 在系统临时目录创建隔离 venv。实际执行版本为 `transformers==4.56.2`、`tokenizers==0.22.0`、`jinja2==3.1.6`、`huggingface-hub==0.36.2`。未修改默认解释器，不需要 PyTorch。 |
| 固定模型与 revision | `Qwen/Qwen3-0.6B`，`c1899de289a04d12100db370d81485cdf75e47ca`。仅下载 `tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`、`config.json`、`generation_config.json` 到临时目录。脚本从该目录离线加载。 |
| 实际类和模板 | `Qwen2TokenizerFast`，由 `AutoTokenizer.from_pretrained(..., use_fast=True, local_files_only=True)` 返回。当前模板的 SHA-256 为 `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`。 |
| 配置中的上下文相关数值 | tokenizer 元数据的 `model_max_length=131072`。模型配置的 `model_type=qwen3`、`max_position_embeddings=40960`、`torch_dtype=bfloat16`。这两个长度字段含义不同，本轮没有用它们截断、加载模型或做显存推断。 |
| Tokenizer 默认设置 | 右侧 padding，`pad_token=<\|endoftext\|>`，`eos_token=<\|im_end\|>`，`bos_token=None`。模型的 `generation_config.json` 还单独设置了两个停止 ID `[151645,151643]`。 |

来源为 [HANDOFF.md:36–49](../HANDOFF.md#L36)、[CLAUDE.md:32–43](../CLAUDE.md#L32)、[固定 revision 的 tokenizer_config.json](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json)、[固定 revision 的 config.json](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json)、[固定 revision 的 generation_config.json](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/generation_config.json)。

## 2. Chat Template 实际运行结果

### principle 的完整原始 messages

以下为 Module 1 真实返回的 `messages`，JSON 中的反斜杠和换行按标准转义。 [student/data.py:47](../student/data.py#L47) · [教师数据第 1 行](../teacher_outputs/principle.jsonl#L1)

```json
[
  {
    "role": "user",
    "content": "A sequence of ten $0$s and/or $1$s is randomly generated. If the probability that the sequence does not contain two consecutive $1$s can be written in the form $\\dfrac{m}{n}$, where $m,n$ are relatively prime positive integers, find $m+n$.\n"
  },
  {
    "role": "assistant",
    "content": "**General strategy:** When a sequence is chosen uniformly from all strings of a fixed length, its probability of satisfying a condition is\n\\[\n\\frac{\\text{number of strings that satisfy the condition}}{\\text{total number of strings}}.\n\\]\nFor a restriction involving neighboring entries, count valid strings by separating them according to how they end. This often produces a recurrence, avoiding the need to list every string.\n\n**Step 1: Count all possible sequences.**  \nEach of the 10 positions can be either \\(0\\) or \\(1\\), so the total number of sequences is\n\\[\n2^{10}=1024.\n\\]\n\n**Step 2: Count sequences with no consecutive \\(1\\)s.**  \nLet \\(a_n\\) be the number of length-\\(n\\) sequences with no two consecutive \\(1\\)s.\n\nA valid sequence of length \\(n\\) either:\n\n- ends in \\(0\\), in which case its first \\(n-1\\) entries can be any valid sequence, giving \\(a_{n-1}\\) choices; or\n- ends in \\(1\\), in which case the previous entry must be \\(0\\), leaving a valid sequence of length \\(n-2\\), giving \\(a_{n-2}\\) choices.\n\nTherefore,\n\\[\na_n=a_{n-1}+a_{n-2}.\n\\]\nThe initial values are \\(a_0=1\\) (the empty sequence) and \\(a_1=2\\). Applying the recurrence gives\n\\[\na_2=3,\\ a_3=5,\\ a_4=8,\\ a_5=13,\\ a_6=21,\\ a_7=34,\\ a_8=55,\\ a_9=89,\\ a_{10}=144.\n\\]\n\n**Step 3: Find and simplify the probability.**  \nSince all \\(1024\\) sequences are equally likely,\n\\[\nP=\\frac{144}{1024}=\\frac{9}{64}.\n\\]\nThus \\(m=9\\) and \\(n=64\\), so\n\\[\nm+n=9+64=\\boxed{73}.\n\\]"
  }
]
```

### 完整训练文本与实际解码

以下是 `apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)` 的完整输出。对这份字符文本编码成 544 个 token 后，使用 `skip_special_tokens=False`、`clean_up_tokenization_spaces=False` 解码，所得字符串与下面的原输出逐字符一致。最后一个 `<|im_end|>` 后有一个换行。 [实验脚本的渲染与编码核对](tokenization_experiment.py#L98)

```text
<|im_start|>user
A sequence of ten $0$s and/or $1$s is randomly generated. If the probability that the sequence does not contain two consecutive $1$s can be written in the form $\dfrac{m}{n}$, where $m,n$ are relatively prime positive integers, find $m+n$.
<|im_end|>
<|im_start|>assistant
<think>

</think>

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
\]<|im_end|>
```

模板给用户段添加 `<|im_start|>user` 和 `<|im_end|>`，紧接 `<|im_start|>assistant`。当前完整对话模板为末条助手回复渲染了空 thinking 块，随后才是教师原文，最后以助手的 `<|im_end|>` 结束。样本没有 system 消息，实测未自动插入 system 段。

### 两个选项的实测矩阵

完整对话的基准文本为上面的完整输出。仅 user 的基准文本如下。

```text
<|im_start|>user
A sequence of ten $0$s and/or $1$s is randomly generated. If the probability that the sequence does not contain two consecutive $1$s can be written in the form $\dfrac{m}{n}$, where $m,n$ are relatively prime positive integers, find $m+n$.
<|im_end|>
```

表中列的是相对**对应基准文本末尾**新增的实际字符串，按 JSON 字符串展示换行。两个布尔值的所有组合均执行过。 [实验脚本](tokenization_experiment.py#L98) · [固定 revision 的 Qwen3 模板](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json)

| 传入消息 | `add_generation_prompt` | `enable_thinking` | 实际追加字符串 |
| --- | --- | --- | --- |
| 完整 user + assistant | `true` | `false` | `"<\|im_start\|>assistant\n<think>\n\n</think>\n\n"` |
| 完整 user + assistant | `true` | `true` | `"<\|im_start\|>assistant\n"` |
| 完整 user + assistant | `false` | `false` | `""` |
| 完整 user + assistant | `false` | `true` | `""` |
| 仅 user | `true` | `false` | `"<\|im_start\|>assistant\n<think>\n\n</think>\n\n"` |
| 仅 user | `true` | `true` | `"<\|im_start\|>assistant\n"` |
| 仅 user | `false` | `false` | `""` |
| 仅 user | `false` | `true` | `""` |

**实测解释。** 此 revision 支持 `enable_thinking`。当 `add_generation_prompt=True`，`False` 会在新增助手头后预填空 thinking 块，`True` 只追加助手头。完整 user + assistant 的样本在 `add_generation_prompt=False` 时，两种 thinking 值的渲染结果相同，现成答案前均有空 thinking 块。对已包含 gold assistant 回复的训练对话再设 `add_generation_prompt=True`，会在已有答案结束之后启动另一个 assistant 回合。候选训练因此用完整两轮消息和 `False`，独立推理用仅 user 的消息和 `True`。 [Transformers 4.56.2 Chat Template 文档](https://huggingface.co/docs/transformers/v4.56.2/en/chat_templating) · [固定 revision 的 Qwen3 模板](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json)

## 3. Tokenization 实际运行结果

完整原始文本和解码输出见第 2 节。以下用 `convert_ids_to_tokens()` 返回的拼写展示完整 principle 训练序列的前 30 和最后 20 个 token。`Ġ`、`Ċ` 是 tokenizer 的空格、换行表示方式，解码时恢复为对应文本。脚本也核对了 `apply_chat_template(tokenize=True)` 与先渲染再以 `add_special_tokens=False` 编码产生完全相同的 ID。 [实验脚本](tokenization_experiment.py#L33) · [Transformers 编码说明](https://huggingface.co/docs/transformers/v4.56.2/en/chat_templating)

### 前 30 个 token

| 位置 | Token | ID |
| ---: | --- | ---: |
| 0 | `"<\|im_start\|>"` | 151644 |
| 1 | `"user"` | 872 |
| 2 | `"Ċ"` | 198 |
| 3 | `"A"` | 32 |
| 4 | `"Ġsequence"` | 8500 |
| 5 | `"Ġof"` | 315 |
| 6 | `"Ġten"` | 5779 |
| 7 | `"Ġ$"` | 400 |
| 8 | `"0"` | 15 |
| 9 | `"$s"` | 16337 |
| 10 | `"Ġand"` | 323 |
| 11 | `"/or"` | 5144 |
| 12 | `"Ġ$"` | 400 |
| 13 | `"1"` | 16 |
| 14 | `"$s"` | 16337 |
| 15 | `"Ġis"` | 374 |
| 16 | `"Ġrandomly"` | 26618 |
| 17 | `"Ġgenerated"` | 7907 |
| 18 | `"."` | 13 |
| 19 | `"ĠIf"` | 1416 |
| 20 | `"Ġthe"` | 279 |
| 21 | `"Ġprobability"` | 18927 |
| 22 | `"Ġthat"` | 429 |
| 23 | `"Ġthe"` | 279 |
| 24 | `"Ġsequence"` | 8500 |
| 25 | `"Ġdoes"` | 1558 |
| 26 | `"Ġnot"` | 537 |
| 27 | `"Ġcontain"` | 6644 |
| 28 | `"Ġtwo"` | 1378 |
| 29 | `"Ġconsecutive"` | 23921 |

### 最后 20 个 token

| 位置 | Token | ID |
| ---: | --- | ---: |
| 524 | `"Ċ"` | 198 |
| 525 | `"\\"` | 59 |
| 526 | `"[Ċ"` | 9640 |
| 527 | `"m"` | 76 |
| 528 | `"+n"` | 38334 |
| 529 | `"="` | 28 |
| 530 | `"9"` | 24 |
| 531 | `"+"` | 10 |
| 532 | `"6"` | 21 |
| 533 | `"4"` | 19 |
| 534 | `"=\\"` | 34433 |
| 535 | `"boxed"` | 79075 |
| 536 | `"{"` | 90 |
| 537 | `"7"` | 22 |
| 538 | `"3"` | 18 |
| 539 | `"}.Ċ"` | 27275 |
| 540 | `"\\"` | 59 |
| 541 | `"]"` | 60 |
| 542 | `"<\|im_end\|>"` | 151645 |
| 543 | `"Ċ"` | 198 |

### 模板控制标记

ID 均由当前 tokenizer 查询。“注册为 special”取自 added-token 元数据。thinking 标签各是一个已添加的 token，但其 `special` 标记为 `false`。本实验保留所有标记再解码，以使边界和原文可直接比较。 [实验脚本](tokenization_experiment.py#L207)

| 标记 | Token ID | 注册为 special | 含义 |
| --- | ---: | --- | --- |
| `<\|endoftext\|>` | 151643 | 是 | 本次右侧 Padding 用的 pad token |
| `<\|im_end\|>` | 151645 | 是 | 消息结束标记，也是 tokenizer 的 EOS |
| `<\|im_start\|>` | 151644 | 是 | 消息开始标记，后接角色名和换行 |
| `<think>` | 151667 | 否 | thinking 块开始标记 |
| `</think>` | 151668 | 否 | thinking 块结束标记 |

### 同题四种解答的编码长度

| 策略 | 题面单独编码 | 解答单独编码 | 完整训练序列 | 完整序列中的解答正文 | 模板净增加 | 完整序列扣除解答正文 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mathOnly` | 62 | 522 | 598 | 522 | 14 | 76 |
| `principle` | 62 | 468 | 544 | 468 | 14 | 76 |
| `mistake` | 62 | 472 | 548 | 472 | 14 | 76 |
| `human` | 62 | 277 | 353 | 277 | 14 | 76 |

题面和解答单独编码均传 `add_special_tokens=False`，不套聊天模板。完整序列是用户和助手两条消息套用模板后的编码，含控制标记和末尾换行。序列内解答正文由 fast tokenizer 的字符偏移定位，排除助手头、thinking 块和 EOS。模板净增加为 `完整序列 - 独立题面 - 独立解答`，这是净计数，不用于推断某个 token 的位置。本题四种策略的独立解答 ID 都与其正文 token 区间逐项一致。 [边界算法](tokenization_experiment.py#L47) · [长度统计](tokenization_experiment.py#L128)

## 4. 四种策略的全量 Token 长度统计

逐条使用第 3 节定义编码，四组题目的 ID 和顺序逐项相等。统计没有使用教师 API `usage`，没有截断、删除或重新划分数据。P90、P95、P99 按排序后下标 `(n−1)×p` 线性插值，平均和百分位展示到最多两位小数。 [统计实现](tokenization_experiment.py#L76) · [数据读取及 ID 对比](tokenization_experiment.py#L98)

### 解答单独编码

| 策略 | 样本数 | 总 token | 最短 | 平均 | 中位数 | P90 | P95 | P99 | 最长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mathOnly` | 1,884 | 886,586 | 90 | 470.59 | 419 | 786 | 925.55 | 1,261.17 | 2,039 |
| `principle` | 1,884 | 954,679 | 149 | 506.73 | 472.5 | 755.7 | 859 | 1,077.25 | 1,432 |
| `mistake` | 1,884 | 938,639 | 122 | 498.22 | 467 | 769 | 872 | 1,087.34 | 1,361 |
| `human` | 1,884 | 614,105 | 27 | 325.96 | 266 | 601.4 | 772.85 | 1,204.19 | 2,494 |

### 完整训练序列

| 策略 | 样本数 | 总 token | 最短 | 平均 | 中位数 | P90 | P95 | P99 | 最长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mathOnly` | 1,884 | 1,043,505 | 131 | 553.88 | 497.5 | 894 | 1,038.8 | 1,358.17 | 2,111 |
| `principle` | 1,884 | 1,111,598 | 189 | 590.02 | 553.5 | 863 | 979.55 | 1,218.87 | 1,556 |
| `mistake` | 1,884 | 1,095,558 | 184 | 581.51 | 555 | 864.7 | 977.7 | 1,225.17 | 1,534 |
| `human` | 1,884 | 771,024 | 75 | 409.25 | 349.5 | 699.1 | 866.85 | 1,282.95 | 2,652 |

### 完整序列严格超过阈值

| 策略 | >512 | >1,024 | >2,048 | >4,096 |
| --- | ---: | ---: | ---: | ---: |
| `mathOnly` | 897（47.61%） | 98（5.20%） | 1（0.05%） | 0（0.00%） |
| `principle` | 1,126（59.77%） | 69（3.66%） | 0（0.00%） | 0（0.00%） |
| `mistake` | 1,086（57.64%） | 78（4.14%） | 0（0.00%） | 0（0.00%） |
| `human` | 474（25.16%） | 49（2.60%） | 3（0.16%） | 0（0.00%） |

## 5. Labels 与 Loss Mask

**原生 assistant mask 实测不可用。** 对真实 principle 样本调用 `return_assistant_tokens_mask=True` 时，Transformers 警告模板没有 `{% generation %}`；返回长度 544，结果为 544 个 0。此结果不能用来选出监督正文。 [原生 mask 调用](tokenization_experiment.py#L111) · [固定 revision 的 Qwen3 模板](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json)

### 两种可校验的边界构造

- **完整序列的字符偏移。** 在实际渲染文本中，用仅 user 的非 thinking 生成前缀与空 assistant 对话中的结束后缀，确定完整回答的字符区间。对完整序列一次编码，取与该区间重合的 token，检查有无跨界 token，再解码验证正文。示例正文是文本字符下标 `[309, 1747)`，对应 token 下标 `[74, 542)`。 [字符偏移实现](tokenization_experiment.py#L47)
- **经逐题验证的模板前缀。** 用仅 user、`add_generation_prompt=True`、`enable_thinking=False` 得到前缀，独立编码后确认它确实是完整序列的 ID 前缀，再与偏移法的起点比较。示例前缀 74 个 token。直接独立编码原始题面得到的 ID 则不是完整序列的开头。这个结论只覆盖当前模板、消息结构与现有语料，换模板或拼接规则需重新验证。 [前缀校验](tokenization_experiment.py#L61)

| 策略 | 模板前缀逐 ID 一致且与偏移起点一致 | 渲染正文与原解相同 | 正文 token 解码与原解相同 | 独立解答与序列内正文 ID 一致 | 有跨界 token 的样本 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mathOnly` | 1,884 | 1,884 | 1,884 | 1,884 | 0 |
| `principle` | 1,884 | 1,884 | 1,884 | 1,884 | 0 |
| `mistake` | 1,884 | 1,884 | 1,884 | 1,884 | 0 |
| `human` | 1,884 | 1,884 | 1,884 | 1,884 | 0 |

### 真实样本的候选序列

以下位置均从 0 开始。`input_ids`、`labels`、`attention_mask` 的实测长度分别为 **544、544、544**。本例无 padding。

| 字段 | 作用与本例结果 |
| --- | --- |
| `input_ids` | 输入的完整聊天 token 序列，含题面、助手前缀、教师正文和结束标记。 |
| `labels` | 下一个 token 的监督目标。下标 0–73 和 543 置 `-100`，包括用户题面、消息边界、助手头、空 thinking 块和最后的模板换行。下标 74–542 保留同位置的真实 ID，含 468 个正文 token 和 1 个 assistant EOS。 |
| `attention_mask` | 实际输入 token 为 1，padding 为 0。本例 544 个位置都是 1。被忽略的用户标签仍可作为上下文。 |

下表展示从用户结束到正文开始的实际位置。 [候选 labels 构造](tokenization_experiment.py#L88) · [实验结果组装](tokenization_experiment.py#L155)

| 位置 | Token | ID | Label | Attention Mask |
| ---: | --- | ---: | ---: | ---: |
| 61 | `"m"` | 76 | -100 | 1 |
| 62 | `"+n"` | 38334 | -100 | 1 |
| 63 | `"$"` | 3 | -100 | 1 |
| 64 | `".Ċ"` | 624 | -100 | 1 |
| 65 | `"<\|im_end\|>"` | 151645 | -100 | 1 |
| 66 | `"Ċ"` | 198 | -100 | 1 |
| 67 | `"<\|im_start\|>"` | 151644 | -100 | 1 |
| 68 | `"assistant"` | 77091 | -100 | 1 |
| 69 | `"Ċ"` | 198 | -100 | 1 |
| 70 | `"<think>"` | 151667 | -100 | 1 |
| 71 | `"ĊĊ"` | 271 | -100 | 1 |
| 72 | `"</think>"` | 151668 | -100 | 1 |
| 73 | `"ĊĊ"` | 271 | -100 | 1 |
| 74 | `"**"` | 334 | 334 | 1 |
| 75 | `"General"` | 15415 | 15415 | 1 |
| 76 | `"Ġstrategy"` | 8282 | 8282 | 1 |
| 77 | `":**"` | 66963 | 66963 | 1 |
| 78 | `"ĠWhen"` | 3197 | 3197 | 1 |

教师解答结束位置如下。

| 位置 | Token | ID | Label | Attention Mask |
| ---: | --- | ---: | ---: | ---: |
| 535 | `"boxed"` | 79075 | 79075 | 1 |
| 536 | `"{"` | 90 | 90 | 1 |
| 537 | `"7"` | 22 | 22 | 1 |
| 538 | `"3"` | 18 | 18 | 1 |
| 539 | `"}.Ċ"` | 27275 | 27275 | 1 |
| 540 | `"\\"` | 59 | 59 | 1 |
| 541 | `"]"` | 60 | 60 | 1 |
| 542 | `"<\|im_end\|>"` | 151645 | 151645 | 1 |
| 543 | `"Ċ"` | 198 | -100 | 1 |

### 参与监督的 token 解码结果

以下由 `labels != -100` 的 token 实际解码得到。脚本另行验证只解码正文区间时与完整原始 `solution` 逐字符相等。此候选在正文后再监督一个 `<|im_end|>`。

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
\]<|im_end|>
```

**自回归位移。** 传入未手工位移的 `labels`。对使用 Transformers Causal LM loss 的后续实现，位置 73 的 logits 预测 `labels[74]`（正文首 token），位置 541 的 logits 预测 `labels[542]`（assistant EOS）。值 `-100` 的目标不进入交叉熵。这个实验验证了数组和对齐关系，未运行模型前向、反向或更新。 [Transformers 4.56.2 Causal LM loss 源码](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/loss/loss_utils.py#L41-L63)

## 6. 动态 Padding 实验

用两条不同题目的真实 principle 对话，调用 tokenizer 的 `pad(padding=True)` 动态右填充至该批最大长度。`attention_mask` 由 tokenizer 生成，候选 `labels` 在追加的 padding 位置补 `-100`。脚本断言非 padding 区域 ID 不变，并逐位置核对所有 padding。 [Padding 实验代码](tokenization_experiment.py#L178)

| 样本 ID | 原长度 | 批内长度 | Padding 数 |
| --- | ---: | ---: | ---: |
| `train/counting_and_probability/446` | 544 | 576 | 32 |
| `train/counting_and_probability/354` | 576 | 576 | 0 |

**`train/counting_and_probability/446` 的末尾。**

| 位置 | Token | ID | Label | Attention Mask |
| ---: | --- | ---: | ---: | ---: |
| 541 | `"]"` | 60 | 60 | 1 |
| 542 | `"<\|im_end\|>"` | 151645 | 151645 | 1 |
| 543 | `"Ċ"` | 198 | -100 | 1 |
| 544 | `"<\|endoftext\|>"` | 151643 | -100 | 0 |
| 545 | `"<\|endoftext\|>"` | 151643 | -100 | 0 |
| 546 | `"<\|endoftext\|>"` | 151643 | -100 | 0 |

**`train/counting_and_probability/354` 的末尾。**

| 位置 | Token | ID | Label | Attention Mask |
| ---: | --- | ---: | ---: | ---: |
| 573 | `"]"` | 60 | 60 | 1 |
| 574 | `"<\|im_end\|>"` | 151645 | 151645 | 1 |
| 575 | `"Ċ"` | 198 | -100 | 1 |

## 7. 与原始 baseline 的兼容性

**仓库事实。** `baseline.py` 从本地模型目录加载 tokenizer/模型，构造单条 `user` 消息，在题面后附加两次换行及 `Solve the problem step by step. Put your final answer in \boxed{}.`。它没有传 system 消息，并向 vLLM `LLM.chat` 传 `enable_thinking=False`。vLLM 0.10.2 的 `LLM.chat` 默认 `add_generation_prompt=True`。旧 MLX 路径显式设置 `add_generation_prompt=True`，thinking 由命令行开关控制，默认关闭。 [baseline.py:19,58–75](../baseline.py#L71) · [baseline_mlx.py:98–125](../baseline_mlx.py#L98) · [vLLM 0.10.2 的 LLM.chat 实现](https://docs.vllm.ai/en/v0.10.2/api/vllm/entrypoints/llm.html)

**实测。** 只读取 `baseline.py` 的指令常量，使用固定 Qwen3 tokenizer 按同样参数渲染该题。以下是实际结果，无模型推理。模块 1 的训练候选消息仅使用原始题面，故两者在用户内容上存在指令差异。非 thinking 的 baseline 生成前缀与本实验完整训练对话的空 thinking 块结构相容。

```text
<|im_start|>user
A sequence of ten $0$s and/or $1$s is randomly generated. If the probability that the sequence does not contain two consecutive $1$s can be written in the form $\dfrac{m}{n}$, where $m,n$ are relatively prime positive integers, find $m+n$.


Solve the problem step by step. Put your final answer in \boxed{}.<|im_end|>
<|im_start|>assistant
<think>

</think>

```

## 8. 推荐的 Module 2 实现方案

**候选设计。** 使用固定 revision 的 fast tokenizer，在完整 user + assistant 消息上设置 `add_generation_prompt=False`。保留模板生成的角色控制标记，仅一次编码完整字符串，并用字符偏移验证监督区间。若以后用前缀长度优化，保留对整个 token 前缀、正文起点和 EOS 的一致性断言。输入不二次添加 special tokens。此 revision 的原生 assistant mask 返回全零，因此当前候选不使用它。

**候选标签。** 把用户、助手头和空 thinking 块作为条件上下文，对完整解答正文及助手 EOS 计算监督 loss，最后的模板换行和 Padding 设为 `-100`。监督 EOS 可教模型在完成解答时停止。若正式推理始终预填空 thinking 块，把这些标记只作为上下文可避免把模式切换本身纳入监督目标。最终是否监督 EOS 或显式 reasoning 仍需组内决定。

## 9. 待确认的设计选项

- **用户模板。** 保持当前原题面，或在所有训练组加与 baseline 一致的解题指令。若加入，重新统计长度并复核 token 边界，确保三组规范一致。
- **结束与 thinking。** 决定是否在监督中包含 EOS、是否允许显式 reasoning，并和推理是否预填空 thinking 块对齐。当前结果覆盖的是无显式 reasoning trace 的单轮教学样本。
- **序列上限。** 本轮全部保留，最大序列来自 human（2,652 token）。阈值统计可用于讨论未来显存预算；在确定截断、长样本管理策略前，不改变题目清单或解答。
- **Padding 与实现。** 候选是按 batch 右侧动态 padding。后续若采用 packing、额外 system 消息或新 revision，还需要重新验证标签与注意力边界。

## 10. 实际命令、测试结果和文件

**已执行。** 使用默认 Python 建立临时 venv，再用 uv 将依赖装到该 venv。以下是同一操作的可复现写法，`$experimentDir` 由调用者指定为临时目录。

```powershell
python -B -m venv --without-pip (Join-Path $experimentDir 'venv')
$experimentPython = Join-Path $experimentDir 'venv/Scripts/python.exe'
uv --no-cache pip install --python $experimentPython 'transformers==4.56.2' 'tokenizers==0.22.0' 'jinja2==3.1.6'
```

通过 `huggingface_hub.snapshot_download` 指定 revision，并以白名单仅下载 6 个文件。复现该步骤时可在临时 venv 内执行以下代码，给 `STUDENT_TOKENIZER_ASSETS` 指定临时的 tokenizer 目录。实验加载时使用离线模式。

```python
import os
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen3-0.6B",
    revision="c1899de289a04d12100db370d81485cdf75e47ca",
    allow_patterns=[
        "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "vocab.json", "merges.txt",
    ],
    local_dir=os.environ["STUDENT_TOKENIZER_ASSETS"],
)
```

```powershell
$env:HF_HUB_OFFLINE = '1'
& $experimentPython -B personal_notes/tokenization_experiment.py (Join-Path $experimentDir 'tokenizer')
python -B -m unittest discover -s tests -p test_data.py -v
```

脚本运行成功，完成了四组全量编码、模板组合、原生 mask 检测、正文解码和动态 Padding 的断言。原生 mask 不支持的警告是本次实测的一部分。Module 1 原有 11 项测试全部通过。仓库内新增 [tokenization_experiment.py](tokenization_experiment.py) 和本报告；没有新增训练模块或保存重复数据集。

## 11. 官方 Assistant Mask 补充验证

本节延续第 5 节的监督范围，以 `cd5a87c` 的 `train_ready` 数据和固定 Qwen3-0.6B revision 为准。**原生模型模板返回全零的原因是没有 generation 标记。TRL 的 `qwen3_training.jinja` 是与此 revision 匹配的官方修正模板。** 它保留了相同的模型输入，不过原始 Mask 会额外监督 EOS 后的一枚模板换行。排除该换行后，两种提示方案下的 labels 都与此前的自定义边界方法完全一致。

### 11.1 原生 Mask 失败原因与来源核验

- **依赖。** 在同一个隔离环境中成功导入 `Transformers 4.56.2`、`Tokenizers 0.22.0`、`Jinja2 3.1.6`。`uv --no-cache pip check` 检查了 20 个包，未发现依赖不兼容。未安装 TRL 或升级任何依赖。默认 uv 缓存曾出现访问限制，改用 `--no-cache` 后检查通过。该限制不影响已下载 tokenizer 的读、渲染或编码。
- **revision 与完整性。** 从 Hugging Face 使用固定 revision `c1899de289a04d12100db370d81485cdf75e47ca` 获取的 6 个文件，各自的官方 commit、文件大小和 ETag 内容摘要均与本地一致。普通 Git 文件按 blob SHA-1 核对，LFS 文件按 SHA-256 核对。未发现未完成下载文件，六个文件在离线运行时均可读取。另从该 revision 独立获取 `tokenizer_config.json`，与当前本地副本逐字节一致，解析所得 `chat_template` 也与实际加载的模板字符串完全一致。模板 SHA-256 为 `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`。 [Qwen 固定 revision 的文件列表](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [固定 tokenizer 配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json)
- **机制。** 原始模板的可执行模板中既没有 `{% generation %}`，也没有 `{% endgeneration %}`。Transformers 4.56.2 的实现先把 Mask 初始化为 0，再根据 Jinja 跟踪的生成字符区间将覆盖的 token 置 1。实际检查原模板得到的区间为 `[]`，因而 544 个位置都为 0。相同 tokenizer、依赖和 Transformers 版本下，带这对标记的最小对话得到了字符区间 `[54, 68)`，12 个 token 中 3 个置 1，解码为 `Pong<|im_end|>`。这排除了自动 Mask 本身不可用、依赖缺失或文件损坏的解释。 [本地对照实验](tokenization_experiment.py#L221) · [Transformers 4.56.2 Mask 实现](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/tokenization_utils_base.py#L1485-L1528)

### 11.2 官方模板归属与使用方式

| 模板 | 官方对照源与本地核对 | 运行结论 |
| --- | --- | --- |
| `qwen3_training.jinja` | 它对应的原始 `qwen3.jinja` 与本地实际加载模板逐字相同。TRL 的选择逻辑也会用该对应关系选择训练模板。 | 是当前固定 revision 的官方修正。 |
| `qwen3_v2_training.jinja` | 对应较早的 `qwen3_v2.jinja`，该基础模板与本地不相同，例如较早版没有新版对消息内容类型的部分判断。 | 在当前单轮纯文本数据上实测等价，但不是固定 revision 的模板谱系配对。 |

两份训练模板均从 Hugging Face 官方 TRL 源码提交 `fda88f8c5c614a996f5c55d7f71dadb9814c892b` 获取。测试时将 Jinja 文本作为 `chat_template=...` 参数显式传给 `apply_chat_template()`，保留原始 tokenizer。两份模板都固定生成助手的 thinking 块以保留工具消息场景的前缀一致性；在 `enable_thinking=False` 下，把助手头和预填的空 thinking 块放在生成区间之外。它们把正文、EOS **以及 EOS 后的模板换行**放在生成区间之内。 [TRL Chat Templates 文档](https://huggingface.co/docs/trl/chat_templates#qwen3_trainingjinja) · [官方选择逻辑](https://github.com/huggingface/trl/blob/fda88f8c5c614a996f5c55d7f71dadb9814c892b/trl/chat_template_utils.py#L1966-L1970) · [qwen3_training.jinja](https://github.com/huggingface/trl/blob/fda88f8c5c614a996f5c55d7f71dadb9814c892b/trl/chat_templates/qwen3_training.jinja) · [qwen3_v2_training.jinja](https://github.com/huggingface/trl/blob/fda88f8c5c614a996f5c55d7f71dadb9814c892b/trl/chat_templates/qwen3_v2_training.jinja)

文件内容 SHA-256：

- `qwen3_training.jinja`：`1907918feb7afcf18fac8db1a419985b4773ac434e353cfae91b1949dcbf592b`
- `qwen3_v2_training.jinja`：`5f64d1ba04f37fd1b9f38d853c90da8c914661e46bac57d29d8d3e347f784492`

### 11.3 A/B 提示与两题先行验证

两种配置均使用 `enable_thinking=False`，训练使用 `add_generation_prompt=False`，独立推理仅给用户消息并使用 `add_generation_prompt=True`。

- **A（默认）**：`add_instruction=False`，保留原始题面。
- **B**：`add_instruction=True`，按 baseline 的拼接方式将两个换行及完整指令 `Solve the problem step by step. Put your final answer in \boxed{}.` 追加到原始题面。验证脚本从 `baseline.py` 的 AST 读取常量，未导入运行 baseline。 [baseline.py:19,71–75](../baseline.py#L71) · [实验脚本](tokenization_experiment.py#L244)

对两条真实 principle 样本，官方模板的完整渲染文本、完整 `input_ids` 和独立推理前缀，都与同一提示配置下的原始模板逐项相同。A 的 `446` 渲染全文仍是第 2 节的实际结果。B 仅对用户内容追加原指令；其推理渲染与第 7 节的 baseline 文本完全一致。A 的推理前缀使用同样的角色和空 thinking 边界，用户内容有意省略指令。两份官方模板在此两题上的结果相同。表中位置从 0 开始，区间含两端。

| 配置 | 题目末段 ID | 完整 input_ids 长度 | 独立推理前缀 tokens | 正文位置 | EOS 位置 | 原始官方 Mask 为 1 的位置 | 唯一多监督位置 |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| A | `446` | 544 | 74 | `74–541` | `542` | `74–543` (470 个) | `543` |
| A | `354` | 576 | 183 | `183–573` | `574` | `183–575` (393 个) | `575` |
| B | `446` | 560 | 90 | `90–557` | `558` | `90–559` (470 个) | `559` |
| B | `354` | 592 | 199 | `199–589` | `590` | `199–591` (393 个) | `591` |

两题的用户段、助手头、空 thinking 块均为 Mask 0，助手 EOS 为 1。最后一列均是换行 token ID `198`，自定义边界法在该位置设 `-100`。官方 Mask 去掉这一位后，解码逐字等于完整真实解答加 `<|im_end|>`。另对两题执行批内动态右 Padding：A 和 B、两份模板均分别补 32 和 0 个 pad；新增位置的 `attention_mask` 与 `assistant_masks` 都为 0，按候选规则换成 labels 后均为 `-100`。 [比较与 Padding 断言](tokenization_experiment.py#L244)

### 11.4 四种来源的全量逐条对比

先行验证通过后，对每种策略的相同 1,884 个 ID 运行了 A、B 两套提示和两个官方模板。为避免混淆，表中每一列均表示**每份官方模板**相对自定义边界方案的匹配数，两份官方模板的计数完全相同。每份官方模板比较 15,072 条配置后样本，两份合计 30,144 次比较。

| 配置 | 来源 | 比较数 | 渲染相同 / input_ids 相同 | 推理前缀相同 | 原始 labels 相同 | 只多监督了末尾换行 | 去除换行后 labels 相同 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | `mathOnly` | 1,884 | 1,884/1,884 | 1,884 | 0 | 1,884 | 1,884 |
| A | `principle` | 1,884 | 1,884/1,884 | 1,884 | 0 | 1,884 | 1,884 |
| A | `mistake` | 1,884 | 1,884/1,884 | 1,884 | 0 | 1,884 | 1,884 |
| A | `human` | 1,884 | 1,884/1,884 | 1,884 | 0 | 1,884 | 1,884 |
| B | `mathOnly` | 1,884 | 1,884/1,884 | 1,884 | 0 | 1,884 | 1,884 |
| B | `principle` | 1,884 | 1,884/1,884 | 1,884 | 0 | 1,884 | 1,884 |
| B | `mistake` | 1,884 | 1,884/1,884 | 1,884 | 0 | 1,884 | 1,884 |
| B | `human` | 1,884 | 1,884/1,884 | 1,884 | 0 | 1,884 | 1,884 |

唯一的差异位置是每条完整训练序列的最后一位，即 assistant EOS 后的换行。直接使用官方原始 Mask 会为每条样本增加一个“EOS 后预测换行”的目标；本轮候选目标在 EOS 停止。移除额外标签时保留原始的最后一个 token 和 `attention_mask`，仅将该标签置为 `-100`。未发现题面、空 thinking 块或正文其他位置的新增或缺失监督。 [逐条比较实现](tokenization_experiment.py#L244) · [两份官方模板的生成块](https://huggingface.co/docs/trl/chat_templates#qwen3_trainingjinja)

### 11.5 正式模块建议与实际运行

**建议。** 正式 Encoding 使用固定 TRL 源码版本的 `qwen3_training.jinja`，按需作为显式模板传入，采用其 assistant mask，并验证最后的被监督内容是完整正文和 assistant EOS、模板尾换行及 padding 不被监督。若继续沿用当前冻结的 Qwen 原模板，自定义偏移法可得到同一结果。建议把本次偏移法对照保留为回归验证，换 revision、引入工具消息或显式 reasoning 时重新核对。当前指定的接口仍保持 `enable_thinking=False` 和默认 `add_instruction=False`，显式打开指令时使用 baseline 的完整常量。

在已有 Module 2 临时虚拟环境执行以下命令。`$tokenizerDir` 为上次下载的本地 tokenizer 目录，`$officialTemplateDir` 为包含独立下载的 `official_tokenizer_config.json` 及上述四个 TRL Jinja 文件的临时目录。两个原始对照文件是同一提交的 `qwen3.jinja` 和 `qwen3_v2.jinja`。

```powershell
uv --no-cache pip check --python $experimentPython
$env:HF_HUB_OFFLINE = '1'
& $experimentPython -B personal_notes/tokenization_experiment.py $tokenizerDir --official-template-dir $officialTemplateDir
& $experimentPython -B personal_notes/tokenization_experiment.py $tokenizerDir
python -B -m unittest discover -s tests -p test_data.py -v
```

已通过依赖检查、官方 Mask 实验、原实验路径的回归运行，以及 Module 1 的 11 项测试。仓库内本次修改为 [tokenization_experiment.py](tokenization_experiment.py) 中的可选验证入口和本报告补充章节。外部模板、核验元数据和实验输出保存在临时目录。未修改原始 tokenizer 文件、Module 1、baseline 或数据，也未下载模型权重或创建 `student/encode.py`。
