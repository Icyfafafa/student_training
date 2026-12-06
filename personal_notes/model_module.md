# Student Training Module 3 学生模型与 LoRA 管理

`student.model` 管理一个单设备、非量化的 Causal LM 和至多一个 LoRA adapter。独立策略实验各自调用 `create_student()`。未来 Controller 在同一内存对象上切换教学数据和继续更新。模块本身没有策略选择、训练循环、tokenization 或评估流程。 [student/model.py:88–97](../student/model.py#L88) · [此前编码接口](encode_module.md)

## 接口与默认配置

| 接口 | 用途 |
| --- | --- |
| `BaseModelConfig(...)` | 默认 `Qwen/Qwen3-0.6B`，revision `c1899de289a04d12100db370d81485cdf75e47ca`，CPU/FP32，关闭梯度检查点。`local_dir` 可指定已准备的本地基座，Hub 加载支持 `local_files_only`。本地路径与 canonical ID、revision 分别记录。 |
| `LoRAConfig(...)` | 默认 rank 4、alpha 8、dropout 0、`q_proj/v_proj`、所有层、标准初始化、`bias="none"`、FP32 adapter。关闭 rsLoRA，基座非量化。 |
| `load_base_model(config, training=False)` | 从指定 snapshot 加载一个冻结的基座，返回含 `.model` 的 `Student`。加载不涉及 tokenizer。 |
| `attach_lora(student, config, seed=0, training=True)` | 在已加载的基座上附加首个 adapter。若已有 adapter，明确报错。 |
| `create_student(base, lora, seed=0, training=True)` | 为独立实验加载新基座并初始化新 adapter。只作用于初始化的 seed，退出后恢复本函数涉及的 CPU 和目标 CUDA 设备 RNG。 |
| `set_mode(student, training=...)` | 原地切换训练或推理，控制可训练参数、梯度检查点及 KV cache。训练禁用 KV cache，推理恢复基座配置值。 |
| `diagnostics(student)` | 报告总参数、基座及 adapter 参数、可训练比例和名称、冻结策略是否满足、dtype、设备和解析后的 LoRA 层，以及 `max_position_embeddings`。 |
| `save_adapter(student, destination)` | 保存到一个新的目录，输出 adapter safetensors、PEFT 配置和 `student_adapter.json`。使用同文件系统的暂存目录，写完才发布；已有目标会报错。 |
| `load_adapter(source, base=None, training=False)` | 读本模块的 checkpoint，在新基座上恢复 adapter。默认推理模式。传 `training=True` 可继续更新；传自定义 `base` 可指定另一本地目录或设备。 |

见 [配置](../student/model.py#L25)、[基座加载、切换模式](../student/model.py#L109)、[创建与统计](../student/model.py#L203)、[保存与恢复](../student/model.py#L277)。

支持改 rank、alpha、dropout、目标 projection 和零基层号。可用初始化为 `standard`、`gaussian`、`random`。前两者由 PEFT 预设以零 B 开始。显式选择 `random` 时初始输出可变化。支持 `none` 和 `all` 两种 bias 策略，后者也训练基座 bias。`lora_only` 会明确退出，因为目标 PEFT 版本的保存逻辑按 LoRA 前缀查找 bias，无法保证包装后的 `base_layer.bias` 随 checkpoint 往返。设备支持 CPU 与单张 CUDA GPU。ECI 传 `bfloat16`，Kaggle T4 传 `float16`。 [LoRA 配置校验](../student/model.py#L48) · [PEFT 0.18.0 保存权重源码](https://github.com/huggingface/peft/blob/v0.18.0/src/peft/utils/save_and_load.py#L85-L104)

## 独立实验与后续 Controller

```python
from student.model import BaseModelConfig, LoRAConfig, create_student, load_adapter, save_adapter, set_mode

base = BaseModelConfig(local_dir=model_dir, device="cuda:0", dtype="bfloat16")
lora = LoRAConfig(rank=4, alpha=8)
fixed_math = create_student(base, lora, seed=42)
# 固定 principle 组从同一基座和 seed 再创建独立对象。
# 在显存受限时按组依次运行，只在需要时保留一份模型。

student = create_student(base, lora, seed=42)
# 以后 Controller 每轮将新的编码数据交给训练模块，复用 student.model。
set_mode(student, training=False)
set_mode(student, training=True)
save_adapter(student, adapter_dir)
student = load_adapter(adapter_dir, base=base, training=True)
```

保存 metadata 记录 canonical model ID、revision、LoRA 配置、实际目标层、保存时及训练模式下可训练参数数、基座和 adapter dtype、seed 与软件版本。恢复会核对基座声明、LoRA 配置、tensor 名称、形状与 adapter dtype，在复制权重前先设定 adapter dtype，避免 FP32 adapter 在 FP16 或 BF16 基座上先被降精度。加载会拒绝缺少参数的基座。可迁移目录由调用者确保是同一 base revision 的完整权重，当前模块不会对本地整个基座文件做权重级哈希。 [基座检查](../student/model.py#L126) · [保存与恢复实现](../student/model.py#L277)

Adapter 恢复仅恢复可保存的权重与配置。Optimizer、scheduler、RNG 进度、数据游标以及完整重现训练轨迹留给后续训练模块。Markdown 示例中的 `model_dir` 和 `adapter_dir` 由调用者指定。

## 实际执行与结果

本机单独建立了临时 CPU venv。实际环境为 Python 3.12.5、PyTorch 2.6.0+cpu、Transformers 4.56.2、PEFT 0.18.0、Accelerate 1.10.1、safetensors 0.8.0。未改变系统 Python；验证期间设置 `HF_HUB_OFFLINE=1`，未下载完整 Qwen3 权重。合成的两层 Qwen3 仅用测试临时构造的短序列。

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:STUDENT_TOKENIZER_DIR = $tokenizerDir
& $experimentPython -B -m unittest discover -s tests -v
& $experimentPython -B -m unittest discover -s tests -p test_model.py -v
uv --no-cache pip check --python $experimentPython
```

`$experimentPython` 指临时 CPU 环境解释器，`$tokenizerDir` 指 Module 2 已验证的 tokenizer-only 目录。全量测试最终运行 **25 项，24 项通过，1 项真实 GPU 集成测试按配置跳过**，Module 1 和 2 共 16 项全通过。单独运行模型测试为 8 项通过，1 项跳过。依赖检查通过。首次 CPU 测试的两处逐位比较混用了训练和推理模式，出现小于 `9×10⁻⁸` 的差异。改为比较相同推理模式后，合成模型初始 logits 和恢复 logits 的逐位检查通过。

本地模型测试实际覆盖：

- 合成模型的 Q/V rank 2、4、8 计数分别为 448、896、1,792。注意力全部投影单层 rank 2 为 448。注意力加 MLP 两层 rank 2 为 2,048。
- 标准初始化前后的同模式 logits 相等。第一步 A 梯度为零、B 存在有限非零梯度，冻结基座无梯度，更新后 adapter 权重变化。
- BF16 合成基座的 FP32 adapter 保存后从另一目录恢复，权重与 logits 均逐位一致。推理恢复冻结所有权重，训练恢复可继续更新。另验证了 `bias="all"` 的往返、可选梯度检查点和独立 seed 初始化。 [本地测试](../tests/test_model.py#L46)

用户提供的 ECI 记录包含真实基座 596,049,920 参数、默认 LoRA 573,440 可训练参数、约 1.178 GiB 短序列峰值，以及恢复后继续更新的结果。这些记录来自此前实验。本轮实现的真实模型 GPU 集成未在本机执行，也没有数学能力实验结果。

## ECI 和 Kaggle 集成测试命令

在目标 Linux GPU 环境中，预先准备固定 revision 的完整基座目录。测试只读取显式指定的本地路径，需要该平台上已配置 PyTorch CUDA、Transformers、PEFT、Accelerate 和 safetensors。ECI 已知验证组合为 PyTorch 2.6.0+cu124、Transformers 4.56.2、PEFT 0.18.0、Accelerate 1.10.1。Kaggle 的 CUDA PyTorch 版本由当前镜像确认。 [GPU 测试入口](../tests/test_model.py#L225)

**ECI A100 MIG，BF16。** 在分配到 GPU 的 shell 中从仓库根目录执行。先让 `QWEN3_MODEL_DIR` 指向已有快照。

```bash
HF_HUB_OFFLINE=1 STUDENT_GPU_TEST=1 STUDENT_MODEL_DIR="$QWEN3_MODEL_DIR" \
  STUDENT_GPU_DEVICE=cuda:0 STUDENT_MODEL_DTYPE=bfloat16 \
  python -B -m unittest discover -s tests -p test_model.py -k test_real_qwen -v
```

**Kaggle T4，FP16。** 在可见 GPU 的 Notebook Linux shell 中从仓库根目录执行，将 `QWEN3_MODEL_DIR` 设为已挂载的同一快照路径。

```bash
HF_HUB_OFFLINE=1 STUDENT_GPU_TEST=1 STUDENT_MODEL_DIR="$QWEN3_MODEL_DIR" \
  STUDENT_GPU_DEVICE=cuda:0 STUDENT_MODEL_DTYPE=float16 \
  python -B -m unittest discover -s tests -p test_model.py -k test_real_qwen -v
```

测试使用短的合成 token 输入，验证默认参数数、初始输出、有限梯度、冻结基座、adapter 往返和恢复后更新。不会调度 Slurm，也不会下载模型。

## 留待后续模块的决策

- 模型的 `max_position_embeddings` 取自实际加载配置。当前固定 Qwen3 snapshot 的配置给出 40,960，Module 2 仍按其独立的候选 3,072 编码上限行事。模型管理不改题面、thinking、mask 或长度，GPU 可用上下文规模仍需实测。 [固定版本 Qwen 配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [Module 2 编码报告](encode_module.md)
- 当前每个对象管理一个 adapter。LoRA 针对具有 `layers.<index>` 的 decoder 线性投影，无法匹配时会报错。跨平台精度改变后的精确 logits 等价性未做承诺。
- 正式 optimizer、学习率、batch 和序列长度的显存验证、训练状态 checkpoint 及 Controller 数据调度仍未确定。默认 LoRA 是工程起点。

本次新增 [student/model.py](../student/model.py)、[tests/test_model.py](../tests/test_model.py) 和本报告。没有修改 Module 1、Module 2、Baseline 或数据，没有创建 Git commit。
