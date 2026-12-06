# Student Training Module 2 编码实现

`student/encode.py` 将 Module 1 的单轮 `messages` 变为 Qwen3-0.6B 的 `input_ids`、`labels` 和 `attention_mask`。本次在 `cd5a87c` 的 `train_ready` 全量数据上用 A/B 两种提示分别验证了四种来源。每种来源各 1,884 条，合计逐条比较 15,072 条编码结果。教师完整解答与 assistant EOS 构成监督目标。 [student/encode.py:77–151](../student/encode.py#L77) · [此前官方模板验证](tokenization_review.md#11-官方-assistant-mask-补充验证)

## 文件与目录

```text
student/
├── data.py
├── encode.py
└── templates/
    ├── .gitattributes
    ├── LICENSE
    ├── README.md
    └── qwen3_training.jinja
tests/
├── test_data.py
└── test_encode.py
personal_notes/
└── encode_module.md
```

- 新增 [student/encode.py](../student/encode.py) 和 [tests/test_encode.py](../tests/test_encode.py)。`student/data.py`、`tests/test_data.py` 为 Module 1 既有文件，此次复用。
- 模板资源逐字节复制自 Hugging Face TRL 提交 `fda88f8c5c614a996f5c55d7f71dadb9814c892b`，SHA-256 为 `1907918feb7afcf18fac8db1a419985b4773ac434e353cfae91b1949dcbf592b`。夹带同一提交的 Apache 2.0 许可证，来源和归属在 README 中。目录内的 `.gitattributes` 防止 Windows checkout 改变模板的换行字节。 [模板与许可证来源](../student/templates/README.md) · [版权及许可原文](../student/templates/LICENSE)
- 本文档是个人说明。模型资源、实验记录和统计结果未复制到仓库中。

## 函数与调用方式

| 函数 | 参数与返回值 |
| --- | --- |
| `load_tokenizer(tokenizer_dir=None, *, local_files_only=False)` | 默认从 `Qwen/Qwen3-0.6B` 的固定 revision `c1899de289a04d12100db370d81485cdf75e47ca` 加载 fast tokenizer。提供目录时校验 tokenizer JSON 和配置的内容哈希，并检查实际加载模板的哈希。返回 tokenizer 对象。 |
| `build_prompt(question, *, add_instruction=False)` | 返回原始题面（A），或者保留原始题面、附两个换行和 baseline 的完整指令（B）。指令在编码模块中集中维护，测试读取 `baseline.py` 的 AST 防止两者偏离。 |
| `encode_sample(tokenizer, sample, *, add_instruction=False, max_length=3072)` | 编码单条 Module 1 样本，返回包含三个模型字段的字典。 |
| `encode_samples(tokenizer, samples, *, add_instruction=False, max_length=3072)` | 按输入顺序编码给定样本集合，返回上述字典列表。输入由调用者通过 Module 1 选取，样本内容保持原样。 |
| `pad_batch(tokenizer, samples)` | 动态右填充至该 batch 的最长序列，返回三个二维 Python 列表。调用者可在后续 collator 将列表转换为张量。 |
| `encode_prompt(tokenizer, question, *, add_instruction=False)` | 仅接受用户题面，通过原始 Qwen 模板，设置 `add_generation_prompt=True` 和 `enable_thinking=False`。返回 `input_ids`、`attention_mask`，不需要教师答案。 |
| `token_counts(features)` | 接受一条已编码训练样本或填充后的 batch。返回 `sequence_tokens`（实际非 pad）、`solution_tokens`（纯解答正文）、`supervised_tokens`（正文和 EOS）、`padding_tokens`、`positions`（非 pad 加 pad）。 |

函数位置见 [tokenizer 与提示](../student/encode.py#L35)、[训练编码](../student/encode.py#L98)、[右填充](../student/encode.py#L154)、[推理输入](../student/encode.py#L173)、[长度统计](../student/encode.py#L183)。

```python
from student.data import load_samples
from student.encode import encode_prompt, encode_samples, load_tokenizer, pad_batch, token_counts

tokenizer = load_tokenizer(local_files_only=True)
samples = load_samples(
    "principle",
    question_ids=["train/counting_and_probability/446", "train/counting_and_probability/354"],
)
encoded = encode_samples(tokenizer, samples, add_instruction=True, max_length=3072)
batch = pad_batch(tokenizer, encoded)
counts = token_counts(batch)
inference_input = encode_prompt(
    tokenizer, samples[0]["messages"][0]["content"], add_instruction=True,
)
```

若使用准备好的独立 tokenizer 目录，改为 `load_tokenizer("路径")`。当前编码返回值只包含模型字段，不传 ID 或统计给模型。调用者可用原始样本顺序关联 ID。 [student/encode.py:35–55,98–195](../student/encode.py#L35)

## 监督检查

训练显式传入已校验的 TRL 模板，设置 `enable_thinking=False`、`add_generation_prompt=False`、`padding=False`、`truncation=False`。使用官方助手 Mask，要求其与输入长度相同、二值、连续、非空且覆盖 assistant EOS。正文加 EOS 的解码必须与完整原始解答加 EOS 逐字符一致。该断言式检查在正式路径通过显式异常实现，能拦截将用户、助手头或 thinking 块纳入标签的错误。 [student/encode.py:77–145](../student/encode.py#L77)

若最后一个 token 实际解码为换行，且前一个为 tokenizer 的 EOS，才把这个换行的标签排除。若序列直接以 EOS 结束，EOS 继续被监督。Padding 位置的 attention 为 0、标签为 `-100`。标签在原位置保存，下一 token 位移由将来的 Causal LM 负责。超过长度上限时抛出包含题目 ID、实际长度和上限的 `ValueError`，没有自动裁剪、回退或丢弃。 [student/encode.py:84–95,130–170](../student/encode.py#L84) · [Transformers Causal LM 标签位移源码](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/loss/loss_utils.py#L41-L63)

## 方案 B 实际长度统计

四种来源各使用相同的 1,884 个 ID。表中完整长度含用户提示、助手前缀、正文、EOS 和模板换行，排除 Padding。百分位按排序后 `(n−1)×p` 位置做线性插值。数据由正式 `encode_samples(..., add_instruction=True)` 实际编码。阈值列按严格大于计数。

| 来源 | 样本数 | 完整长度平均 | 完整 token 总数 | P95 | P99 | 最大 | >2,048 | >3,072 | 正文总 token | 监督总 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mathOnly` | 1,884 | 570.11 | 1,074,087 | 1,055.65 | 1,374.17 | 2,127 | 1 | 0 | 886,586 | 888,470 |
| `principle` | 1,884 | 606.25 | 1,142,180 | 996.4 | 1,234.87 | 1,572 | 0 | 0 | 954,679 | 956,563 |
| `mistake` | 1,884 | 597.74 | 1,126,140 | 993.7 | 1,242.17 | 1,550 | 0 | 0 | 938,639 | 940,523 |
| `human` | 1,884 | 425.48 | 801,606 | 882.85 | 1,299.78 | 2,668 | 3 | 0 | 614,105 | 615,989 |

正文和监督 token 数用于理解实际训练目标。Padding 会增大批次矩形张量的总位置数，但不会增加有效监督。实测 A 下将 principle 的 `446` 和 `354` 放入同一批，非 Padding 1,120，正文字段 859，含 EOS 的监督 861，Padding 32，张量总位置 1,152。 [student/encode.py:183](../student/encode.py#L183)

复算上述 B 完整长度可在设置好本地 tokenizer 路径后运行以下 Python 代码。正文和监督汇总可对同一批 `encoded` 逐条调用 `token_counts`。本次统计没有将编码结果写到仓库。

```python
import math
import os
from statistics import mean
from student.data import load_samples
from student.encode import encode_samples, load_tokenizer

tok = load_tokenizer(os.environ["STUDENT_TOKENIZER_DIR"], local_files_only=True)
for name in ("mathOnly", "principle", "mistake", "human"):
    encoded = encode_samples(tok, load_samples(name), add_instruction=True)
    lengths = sorted(len(row["input_ids"]) for row in encoded)

    def percentile(p):
        rank = (len(lengths) - 1) * p
        lower, upper = math.floor(rank), math.ceil(rank)
        return lengths[lower] + (lengths[upper] - lengths[lower]) * (rank - lower)

    print(name, len(lengths), mean(lengths), sum(lengths), percentile(.95),
          percentile(.99), max(lengths), sum(n > 2048 for n in lengths),
          sum(n > 3072 for n in lengths))
```

## 运行与验收

实际复用 Module 2 的临时隔离环境，Python 3.12.5、Transformers 4.56.2、Tokenizers 0.22.0、Jinja2 3.1.6、huggingface-hub 0.36.2。本次未安装或升级软件。脚本与测试都可在 Windows、Linux 使用，无须 PyTorch、TRL 或模型权重。使用独立环境时可按这些版本准备依赖，并按固定 revision 只获取 tokenizer 及其配置。 [Tokenizer 下载白名单和环境步骤](tokenization_review.md#10-实际命令测试结果和文件)

实际运行的测试命令如下，其中 `$experimentPython` 是该临时环境的解释器，`STUDENT_TOKENIZER_DIR` 指向本地 tokenizer-only 快照。

```powershell
$env:STUDENT_TOKENIZER_DIR = $tokenizerDir
$env:HF_HUB_OFFLINE = '1'
& $experimentPython -B -m unittest discover -s tests -v
& $experimentPython -B -O -m unittest discover -s tests -p test_encode.py -k 'bad_mask' -v
```

Linux 用法等价，例如在隔离环境激活后执行：

```bash
STUDENT_TOKENIZER_DIR="$tokenizer_dir" HF_HUB_OFFLINE=1 python -B -m unittest discover -s tests -v
```

- **16 项测试全部通过**，包括 Module 1 原有 11 项。全量回归用原始模板与字符偏移构造独立参考标签，对四种来源、A/B 两套提示逐条核对输入 ID、labels、注意力、完整监督解码、样本顺序和源记录未变。少一条、边界偏一位、监督截断或掺入用户文本都会使测试失败。 [全量回归](../tests/test_encode.py#L46)
- 另外在 Python `-O` 下运行坏 Mask 和无尾换行的 EOS 检查，1 项通过。普通测试还涵盖真实样本动态 Padding、上限报错、推理无教师答案和 B 指令字面一致性。 [其他编码测试](../tests/test_encode.py#L91)
- 对仓库跟踪文件执行 `git diff --exit-code HEAD` 和 `git diff --check`，并用 `git check-attr text -- student/templates/qwen3_training.jinja` 核对模板的字节保留配置。

## 待定项与共享提交范围

`max_length=3072` 是现有数据全部通过的候选上限，训练时的显存容量、微批及是否需要额外长度策略仍待 GPU 预实验。编码按当前单轮纯文本输入验证，新的多轮对话、显式 reasoning 或模型 revision 要重新验证 Mask 与正文边界。本次全量运行使用经过哈希验证的本地快照，线上默认加载入口未单独联网执行。模型权重加载、框架张量转换、LoRA 和训练入口留在后续模块。

建议共享提交包含 `student/encode.py`、`student/templates/.gitattributes`、`student/templates/LICENSE`、`student/templates/README.md`、`student/templates/qwen3_training.jinja` 和 `tests/test_encode.py`。当前本地 `student/data.py`、`tests/test_data.py` 仍未跟踪。如果 Module 1 尚未先入共享分支，应先提交对应两个文件，或随编码模块一并纳入，保证真实数据测试和接口在他人 checkout 后可运行。个人报告、实验脚本、临时环境、模型权重和缓存留在共享提交之外。
