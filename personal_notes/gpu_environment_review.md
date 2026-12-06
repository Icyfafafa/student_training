# 学生模型 GPU 环境与远程平台准备

适用仓库版本 `6690fcb`。当前已有一套面向 **V100 的 Slurm 推理配置**，可作为复建零样本 baseline 的起点。学生微调的训练入口、依赖锁定和资源配置仍待确定。选择 UCSB ECI 或 GPU 云平台时，可以沿用代码、题目划分与模型快照，在目标平台准备对应的软件环境和作业入口。项目全貌见 [project_overview.md](project_overview.md#8-环境和本地远程边界)。

## 仓库里已经确定的配置

仓库没有根目录 `README.md`，也未发现 `requirements.txt`、`environment.yml`、`pyproject.toml`、`Dockerfile` 或依赖锁文件。环境说明集中在 `CLAUDE.md` 和 `HANDOFF.md`。历史交接提到 Mac 上的 MLX 路径和 Python `venv`。当前 `baseline.py` 已使用 vLLM，原 Apple Silicon 入口保存在 `baseline_mlx.py`。集群文档用 Conda 在项目目录下创建前缀环境，作业脚本负责激活 `.venv`。 [当前环境说明](../CLAUDE.md#L26) · [历史环境说明](../HANDOFF.md#L22) · [当前 vLLM 入口](../baseline.py#L15) · [历史 MLX 入口](../baseline_mlx.py#L16)

### Slurm 脚本的实际设置

| 项目 | 仓库里的设置及影响 |
| --- | --- |
| 调度资源 | 分区 `gpu`、GRES `gpu:v100:1`、8 个 CPU、64 GB 系统内存、6 小时时限。换集群时按实际分区、GPU 名称或 MIG 规格、内存和时限调整。 |
| 工作目录和 Conda | 固定进入 `/home/vigyan/robotlearning291Kproj`，加载 `/sw/miniconda/miniconda-3.13/etc/profile.d/conda.sh` 并激活 `./.venv`。这些路径依赖原运行环境，仓库没有可导入的共享环境定义。 |
| 模型、离线和日志 | 从 `models/$MODEL` 加载。`HF_HUB_OFFLINE=1` 要求模型等资产事先准备在作业可见的路径上。设有 `OUT` 和 `MODELS` 两个覆盖项，默认结果按 `SLURM_JOB_ID` 写入 `results/math_full/`，调度和分片日志写到 `logs/`。 |
| GPU 执行方式 | 从 `CUDA_VISIBLE_DEVICES` 读取分配资源。每张 GPU 上启动一个完整模型进程，分片处理不同题目。文档记录 V100 上 V1/FlexAttention 吞吐较低，因此默认 `VLLM_USE_V1=0`。baseline 加载模型固定为 FP16。 |

依据见 [Slurm 资源和路径，run_baseline.sbatch:11–29](../run_baseline.sbatch#L11)、[进程分片与汇总，run_baseline.sbatch:31–43](../run_baseline.sbatch#L31)、[FP16 加载，baseline.py:58–66](../baseline.py#L58)、[V100 环境记录，CLAUDE.md:26–39](../CLAUDE.md#L26)。

当前唯一的 GPU 作业脚本是 `run_baseline.sbatch`，用途是零样本推理和结果汇总。仓库没有学生微调作业脚本，也没有专门的 ECI、Pod 或云厂商启动配置。`.venv/`、模型、原始数据、大部分日志、逐作业结果和 `.env` 均在 Git 忽略范围内，因此克隆项目后这些资产仍需单独准备。 [作业入口](../run_baseline.sbatch#L31) · [Git 忽略规则](../.gitignore#L1)

## 依赖与版本依据

| 组件 | 版本及用途 | 依据 |
| --- | --- | --- |
| Python | **集群文档指定 3.12**，未锁补丁版本。 | [CLAUDE.md:31](../CLAUDE.md#L31) |
| vLLM、Transformers | **集群推理明确指定** `vllm==0.10.2`、`transformers==4.56.2`。历史 Mac 的 Transformers 5.24.1 只对应旧环境记录。 | [CLAUDE.md:31–34](../CLAUDE.md#L31) · [HANDOFF.md:27–34](../HANDOFF.md#L27) |
| PyTorch、CUDA、驱动 | **上游约束**是 vLLM 0.10.2 的 NVIDIA 依赖指定 `torch==2.8.0`。**组内待确认**的是历史作业实际用的 wheel、CUDA runtime 和 NVIDIA 驱动，以及未来训练环境的对应版本。 | [vLLM v0.10.2 NVIDIA 依赖文件](https://github.com/vllm-project/vllm/blob/v0.10.2/requirements/cuda.txt#L5) · [vLLM 0.10.2 GPU 安装文档](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html#requirements) |
| PEFT、Accelerate、Datasets | **交接建议**列出三者用于准备 LoRA 环境，无版本锁定，当前无学生训练实现可验证组合。 | [HANDOFF.md:25–34](../HANDOFF.md#L25) |
| PyArrow、math-verify、Hugging Face Hub | **代码确认**前两者供数据读取和评分，`huggingface_hub` 用于获取模型与数据。集群说明写了 `math-verify[antlr4_13_2]`，三个包的集群版本未锁。Mac 记录的 PyArrow 26.0.1 和 math-verify 0.9.0 仅供参考。 | [math_utils.py:4–5](../math_utils.py#L4) · [CLAUDE.md:31–34](../CLAUDE.md#L31) · [HANDOFF.md:34–46](../HANDOFF.md#L34) |
| OpenAI SDK、python-dotenv、MLX | **代码确认**教师生成需要前两者及数学评分依赖，版本未锁。`mlx-lm` 由旧 Mac 入口使用。现有 JSONL 的抽检可只用 Python 标准库。 | [teacher.py:19–22](../teacher.py#L19) · [baseline_mlx.py:16–20](../baseline_mlx.py#L16) · [spot_check.py:5–8](../spot_check.py#L5) |

**vLLM 官方页面的部署要求。** 0.10.2 的 NVIDIA GPU 安装指南列出 Linux、Python 3.9–3.12 和 NVIDIA compute capability 至少 7.0，并说明原生 Windows 不在官方支持范围内。文档提供 CUDA 版本对应的 wheel 安装方式，选包时需核对目标节点的驱动与 PyTorch/CUDA 构建。仓库当前面向 V100 的包版本可用作历史 baseline 的复现起点，是否用于学生训练需随训练入口验证。 [vLLM 0.10.2 官方 GPU 安装指南](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html#requirements)

## UCSB ECI 与其他 GPU 平台

| 平台 | 官方页面或当前已知内容 | 对本项目的影响 |
| --- | --- | --- |
| UCSB ECI 教学集群 | ECI 官网列出 6 张 80 GB A100，经 Multi-Instance GPU（MIG）划分为 42 个教学计算单元。每个单元提供 10 GB GPU 显存和 48 GB 系统内存，通过 Slurm 调度。页面说明需由授课方登记课程。 | **推断**若你的课程分到此类单元，资源预算应以 10 GB 显存为准。现有脚本的 V100 GRES 和 64 GB 系统内存请求需要按实际分配调整。 |
| UCSB CSC Pod | CSC 的 Pod GPU 指南描述 V100 环境，示例用 `--gres=gpu:1`。仓库文档只写 UCSB cluster 和 V100 32 GB，历史作业具体集群待组员确认。 | Pod 指南用于了解其调度方式。实际 GRES、显存和权限依目标队列验证。 |
| 其他 GPU 云平台 | 供应商、机型和调度方式尚未确定。 | **推断**若平台提供 Slurm，可适配现有 baseline wrapper。若平台提供 GPU 虚拟机或容器，可直接从项目目录调用 `baseline.py`，由平台配置 GPU、工作目录、日志与持久化存储。 |

官方页面见 [UCSB ECI GPU Server Support，教学集群资源和访问方式](https://eci.ucsb.edu/services/gpu-server-support)、[UCSB CSC Running GPU Jobs on Pod，Slurm 示例与 GPU 说明](https://csc.cnsi.ucsb.edu/docs/running-gpu-jobs-pod)。仓库记录见 [CLAUDE.md:26–35](../CLAUDE.md#L26)。

## 换平台时需要准备的资产

1. **代码与环境。** 使用组内确认的代码提交，带上 `splits/`、Prompt 和评分代码。按 GPU、驱动和 CUDA 构建在目标平台重建环境，或使用组内已验证的镜像。让计算进程可读模型与数据、可写日志与 checkpoint，并在作业之间保留产物。 [目录与环境说明](../CLAUDE.md#L8) · [启动和工作目录](../run_baseline.sbatch#L17)
2. **初始模型与 tokenizer。** 从组内存储复制完整快照，或按下表的 revision 获取。三种教学策略应从同一模型与 tokenizer 快照独立启动。 [交接中的模型下载说明](../HANDOFF.md#L36)
3. **划分、原始 MATH 与教师输出。** 现有 `splits/` 已在仓库中。复跑全量 baseline、重建划分或使用 MATH 完整参考解时，再准备 `data/hendrycks_math/` 下的原始 Parquet。交接示例使用 `main`，历史 MATH commit 未记录，优先接收组内原快照并核对行号 ID。训练所用的三套教师 JSONL 需另行交接，并按题目 ID 对齐。只有负责实际教师生成的环境才需要 API 访问与密钥。 [MATH 文件布局和 ID 规则](../math_utils.py#L37) · [数据版本记录](../HANDOFF.md#L45) · [教师生成输入与输出](../teacher.py#L39)

| 模型 | 项目路径 | 记录的 revision |
| --- | --- | --- |
| `Qwen/Qwen3-0.6B` | `models/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` |
| `Qwen/Qwen3-1.7B` | `models/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |

对应版本的官方模型卡列出 0.6B 和 1.7B 参数量，均为支持聊天模板的 Qwen3 causal LM，上下文为 32,768 tokens。仓库推理运行时加载的是本地模型路径，作业脚本没有校验目录 revision。跨平台对比时应保留实际模型和 tokenizer 的版本记录。 [0.6B 官方模型卡](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/README.md) · [1.7B 官方模型卡](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/README.md) · [脚本传入本地模型路径](../run_baseline.sbatch#L31)

## GPU 精度与 Kaggle T4 兼容性

**结论。** 在 Kaggle 提供 NVIDIA T4 16 GB、且 Python、驱动及 CUDA 二进制依赖兼容的前提下，现有 `baseline.py` 在架构上可用 FP16 和 vLLM 0.10.2 的 V0/xFormers 路径，适合先验证单卡 0.6B 零样本推理。1.7B 也没有发现同类架构阻碍，默认长输出、高采样数和全量运行的显存与耗时仍需实测。仓库目前没有学生微调入口，因此无法验证当前项目在 T4 上的训练显存、吞吐或端到端训练结果。 [baseline.py:1–6,58–66](../baseline.py#L58) · [HANDOFF.md:6–13](../HANDOFF.md#L6) · [NVIDIA T4 规格](https://www.nvidia.com/en-us/data-center/tesla-t4/) · [NVIDIA CUDA Compute Capability 列表](https://developer.nvidia.com/cuda/gpus) · [vLLM 0.10.2 GPU 要求](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html#requirements)

### 当前代码使用的精度与 attention

| 功能 | 当前代码位置与行为 | T4 的影响 |
| --- | --- | --- |
| **FP16** | `baseline.py` 在 `LLM(...)` 中显式传入 `dtype="half"`，当前 CLI 没有精度参数。这是推理模型的 dtype。 [baseline.py:22–37,58–66](../baseline.py#L58) | T4 是 Turing、compute capability 7.5，支持 FP16。因此现有精度可保留。 |
| **BF16、TF32** | BF16 只出现在 V100 兼容性说明中。现有推理代码没有启用 BF16 或 TF32，当前也无训练配置启用两者。 [baseline.py:58–66](../baseline.py#L58) · [CLAUDE.md:26–32](../CLAUDE.md#L26) | T4 没有原生 BF16 或 TF32 Tensor Core 支持。vLLM 0.10.2 的 CUDA 平台在 Turing 上只列 FP16 和 FP32。 |
| **FlashAttention-2、xFormers、FlexAttention** | `baseline.py` 未指定 attention 后端。Slurm wrapper 默认设 `VLLM_USE_V1=0`。V1/FlexAttention 只在仓库中作为 V100 的历史性能记录。 [baseline.py:62–75](../baseline.py#L62) · [run_baseline.sbatch:9–10,19–23](../run_baseline.sbatch#L19) | vLLM 0.10.2 的 CUDA V0 选择逻辑会在 Volta/Turing 上使用 xFormers。标准 CUDA FlashAttention-2 路径不支持 T4，无需额外安装或强制启用它。 |
| **其他 GPU 功能** | 未发现项目代码强制启用 FP8、量化、专用 attention kernel 或跨 GPU 模型并行。Slurm 用 `CUDA_VISIBLE_DEVICES` 给各推理进程分卡。旧 `baseline_mlx.py` 使用 Apple Silicon 的 MLX。 [baseline.py:58–80](../baseline.py#L58) · [run_baseline.sbatch:25–39](../run_baseline.sbatch#L25) · [baseline_mlx.py:16–20](../baseline_mlx.py#L16) | 使用 CUDA/vLLM 的 `baseline.py`。若平台分配两张 T4，现有仓库方式会将两张卡用于不同题目分片，每个模型实例仍受单卡显存限制。 |

硬件和后端依据见 [NVIDIA Ampere 调优指南中的 Tensor Core 精度对照](https://docs.nvidia.com/cuda/ampere-tuning-guide/#tensor-core-operations)、[vLLM 0.10.2 CUDA 平台的 dtype 和后端实现](https://docs.vllm.ai/en/v0.10.2/api/vllm/platforms/cuda.html)、[FlashAttention 官方 CUDA 支持范围](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support)。

### Kaggle 运行设置

1. **选择 GPU 并确认镜像。** 在 Notebook 的 Accelerator 设置选可用 T4，确认实际 GPU、每卡可用显存、驱动、Python 和 CUDA/PyTorch 构建。项目的历史推理组合是 Python 3.12、vLLM 0.10.2、Transformers 4.56.2；vLLM 0.10.2 的发布文档支持 Python 3.9–3.12，上游 CUDA 依赖还指定 PyTorch 2.8.0 及 Linux x86-64 的 xFormers 0.0.32.post1。Kaggle 镜像中的预装版本需实际核对，尤其是这几个包的二进制兼容性以及所选 wheel 是否支持 T4。 [Kaggle Notebook 文档](https://www.kaggle.com/docs/notebooks) · [NVIDIA Kaggle GPU 操作说明](https://docs.nvidia.com/datascience/deployment/26.10/platforms/kaggle/) · [vLLM 0.10.2 上游 CUDA 依赖](https://github.com/vllm-project/vllm/blob/v0.10.2/requirements/cuda.txt#L5) · [CLAUDE.md:26–34](../CLAUDE.md#L26)
2. **直接用 Python 入口。** Kaggle Notebook 不使用项目的 UCSB Slurm wrapper。将当前目录切到项目根目录，在启动 Python 进程前设置 `VLLM_USE_V1=0`，保留代码内的 FP16。V0 会在 T4 上自动选择 xFormers。若镜像带有 attention 后端覆盖设置，应清除强制 FlashAttention 的设置；需要显式固定时，可在该版本 V0 下使用 `VLLM_ATTENTION_BACKEND=XFORMERS`。 [run_baseline.sbatch:19–35](../run_baseline.sbatch#L19) · [vLLM 0.10.2 环境变量](https://docs.vllm.ai/en/v0.10.2/configuration/env_vars.html) · [vLLM 0.10.2 CUDA 后端实现](https://docs.vllm.ai/en/v0.10.2/api/vllm/platforms/cuda.html)
3. **准备正确的数据路径和可写输出。** `--model` 可以指向预置的模型与 tokenizer 快照。即使指定 `--limit`，脚本也会先读取七个学科的原始 train/test Parquet，因此仍需让 `data/hendrycks_math/` 可读。`splits/test.jsonl` 目前不能直接传给该入口。为测试指定单独的可写 `--out-dir`，防止续跑逻辑读到使用其他采样参数的旧结果。 [baseline.py:24–56](../baseline.py#L24) · [math_utils.py:37–47](../math_utils.py#L37)
4. **先验证小批量。** 首次验证可选 0.6B、少量题、每题一个回答、较短生成上限与较小的 `--chunk-size`。`--max-tokens` 从默认 4,096 调到 512 时，代码中的总上下文上限也会从 6,144 降到 2,560。`--chunk-size` 控制每次传给 `llm.chat` 的题数，显存占用还取决于引擎自身的缓存预算。当前 `gpu_memory_utilization=0.8` 写死且没有 CLI 覆盖，降低它需要将来调整 vLLM 初始化参数，也会减少可分给 KV cache 的显存。小规模通过后再按需要增加模型大小、输出长度或采样数。缩短生成上限仅用于验证，所得分数与历史基线的生成条件不同。 [baseline.py:24–36,58–80](../baseline.py#L24)

准备好兼容依赖与资产后，下面是单卡启动示例，本次未执行。

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_USE_V1=0 python baseline.py \
  --model models/Qwen3-0.6B --limit 8 --n-samples 1 \
  --max-tokens 512 --chunk-size 4 --out-dir results/kaggle_t4_smoke
```

### 未来微调的 T4 配置条件

若组员后续交付使用 Transformers/PEFT 的训练入口，先核对其训练精度与模型加载 dtype。若配置来自 A100 等平台并启用了 BF16 或 TF32，T4 版本应关闭这两个选项，再验证 FP16 混合精度，或在显存允许时走 FP32。若配置显式选 `flash_attention_2`，可改用 `sdpa` 或 `eager`，由所选 PyTorch/Transformers 组合验证可用内核。上述为迁移时的兼容条件，当前项目尚未确定训练框架与参数。单卡 16 GB 能否容纳选定配置取决于模型、序列长度、微批大小、激活和优化器等，不能从推理显存推断。 [HANDOFF.md:25–34](../HANDOFF.md#L25) · [Transformers 4.56.2 Attention Interface](https://huggingface.co/docs/transformers/v4.56.2/en/attention_interface) · [NVIDIA Tensor Core 精度对照](https://docs.nvidia.com/cuda/ampere-tuning-guide/#tensor-core-operations)

## 向组员确认的复现信息

- **复现历史 baseline**需要原作业的集群、GPU 和提交命令，实际环境的包清单或镜像标识，以及 PyTorch wheel、CUDA runtime、驱动、模型和 MATH 快照信息。
- **建立可复现的学生训练环境**需要训练代码提交和启动命令、验证过的依赖或镜像、三套教师材料及数据清单、统一的模型和 tokenizer revision，以及 checkpoint 存放路径。训练方法、配置和资源需求由组内确认。
- **选择平台**需要对照实际账号和 GPU 分配，确认 Slurm partition/GRES、显存、系统内存、时限与配额，以及共享存储和计算节点网络。ECI 官网公开的教学资源规格只适用于对应的分配，组内当前可用资源仍待确认。
