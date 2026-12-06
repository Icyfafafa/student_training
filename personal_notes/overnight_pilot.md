# Overnight Student Training Pilot

## 1. Windows → ECI

从仓库根目录执行。归档只包括启动器、已有模块、Stage 0 测试和 7 份 JSONL（29,804,106 字节）。使用新的远端源码目录。

```powershell
$pilotRemote = 'bingyu_yang@csil.cs.ucsb.edu'
$pilotStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$pilotBundle = Join-Path $env:TEMP "student-pilot-$pilotStamp.tar.gz"
$pilotFiles = @(
  'student/.gitattributes', 'student/data.py', 'student/encode.py', 'student/model.py',
  'student/train.py', 'student/evaluate.py', 'student/pilot.py', 'student/pilot.sbatch',
  'student/templates/.gitattributes', 'student/templates/LICENSE',
  'student/templates/README.md', 'student/templates/qwen3_training.jinja',
  'tests/test_model.py', 'math_utils.py',
  'splits/train_ready.jsonl', 'splits/train_pool.jsonl', 'splits/reward.jsonl', 'splits/test.jsonl',
  'teacher_outputs/mathOnly.jsonl', 'teacher_outputs/principle.jsonl', 'teacher_outputs/mistake.jsonl'
)
tar.exe -czf $pilotBundle @pilotFiles
if ($LASTEXITCODE -ne 0) { throw 'Pilot archive failed' }
ssh $pilotRemote 'mkdir -p ~/291k'
if ($LASTEXITCODE -ne 0) { throw 'Remote directory creation failed' }
scp $pilotBundle "${pilotRemote}:~/291k/"
if ($LASTEXITCODE -ne 0) { throw 'Pilot upload failed' }
ssh $pilotRemote "mkdir -p ~/291k/student-pilot-$pilotStamp && tar -xzf ~/291k/student-pilot-$pilotStamp.tar.gz -C ~/291k/student-pilot-$pilotStamp"
if ($LASTEXITCODE -ne 0) { throw 'Pilot extraction failed' }
Write-Output "Remote source: ~/291k/student-pilot-$pilotStamp"
ssh -t $pilotRemote "cd ~/291k/student-pilot-$pilotStamp && bash -l"
```

## 2. 登录节点检查及提交

```bash
pwd
sinfo -p a100 -o '%P %l %G %a'
scontrol show partition a100
quota -s
df -h "$HOME" /tmp
source /opt/conda/etc/profile.d/conda.sh
conda activate beta
python -B -c 'import torch, transformers, peft, accelerate; print(torch.__version__, transformers.__version__, peft.__version__, accelerate.__version__)'
bash -n student/pilot.sbatch
```

检查 partition 是否允许四小时。ECI 计算节点没有 `quota` 命令。提交前在登录节点查看 Home 的用量与 soft/hard limit，取适用的较低额度减去当前用量，并向下取整为 MiB。用 `PILOT_HOME_FREE_MIB` 传入这个**可用额度**。同时用 `df` 核对结果目录所在文件系统。

完整套件暂以 `PILOT_MIN_STORAGE_MIB=512` 为启动门槛。40 个计划 checkpoint 约 307 MiB，Stage 0 约 26 MiB，余量留给序列化开销、metadata、日志和中断保存。若启用开发集评估或计划多次重试，可按实际空间提高门槛。模型快照仍需另外预留至少 3 GiB 节点 scratch。

仓库 `CLAUDE.md` 记载计算节点曾在离线模式下运行。若目前仍禁止访问 Hugging Face，先在登录节点执行下面命令，使用 ECI 确认可供计算节点读取的**非 Home 共享存储**。实际位置需按 ECI 配置替换。作业内只复制一次快照到节点本地。计算节点可上网时可以直接提交，作业会在节点本地下载一次。

```bash
export PILOT_SHARED_ROOT=/replace/with/verified/shared/non-home/path
revision=c1899de289a04d12100db370d81485cdf75e47ca
export PILOT_STAGED_SNAPSHOT="$PILOT_SHARED_ROOT/$revision"
export HF_HOME="$PILOT_SHARED_ROOT/hf-cache"
export HF_HUB_DISABLE_XET=1
HF_HUB_OFFLINE=0 python -B -c 'import os; from huggingface_hub import snapshot_download; from student.encode import MODEL, REVISION; snapshot_download(MODEL, revision=REVISION, local_dir=os.environ["PILOT_STAGED_SNAPSHOT"])'
```

```bash
mkdir -p "$HOME/291k/runs"
quota -s
df -h "$HOME/291k/runs"
read -r -p 'Verified remaining Home quota in MiB: ' PILOT_HOME_FREE_MIB
export PILOT_HOME_FREE_MIB
export PILOT_MIN_STORAGE_MIB=512
jobid=$(sbatch --parsable --export=ALL student/pilot.sbatch)
jobid=${jobid%%;*}
printf 'Job ID %s\n' "$jobid"
squeue -j "$jobid" -o '%.18i %.9P %.20j %.2t %.10M %.10l %R'
```

提交成功后可关闭 PuTTY 或 SSH。脚本读取 Slurm 的实际 `EndTime` 并保留 300 秒用于停止并保存。节点型号、MIG 实际容量、quota、网络与 partition 上限需在 ECI 核实。本地没有连接 ECI、下载完整模型或提交作业。

每次启动独立实验前，启动器取文件系统实际可用空间与剩余 quota 估算中的较小值，再和该轮预算比较。预算含未保存的计划 checkpoint、一个额外的中断 checkpoint、序列化及日志余量，以及启用时的评估输出。剩余 quota 由已核实的额度扣除作业启动后结果目录及 Slurm 日志的实际增长估算。计算节点无法实时核对用户 quota，提交后应留意其他作业占用同一额度。空间不足时，启动器保留已有文件，在 `summary.json` 中记录原因和可用、所需空间，并停止启动后续轮次。

## 3. 状态、日志、结果及下载

重连后进入提交时的远端源码目录，将 `jobid` 设为记录的 Job ID。

```bash
squeue -j "$jobid"
sacct -j "$jobid" -o JobID,State,ExitCode,Elapsed,Timelimit,MaxRSS
tail -f "slurm-$jobid.out"
```

```bash
run="$HOME/291k/runs/pilot-$jobid"
cat "$run/comparison.md"
python -m json.tool "$run/summary.json"
find "$run" -name 'process-*.log' -o -name 'training_summary.json' -o -name 'answers.jsonl'
tail -n 10 "$run/E02/steps.jsonl"
ls -1 "$run/E02"/step-*
```

已结束的作业可在保持相同源码、数据、开发集设置的条件下续跑。程序保留已完成轮次，从最后一个原子保存的 optimizer step 恢复未完成轮次。重试日志保留；强制终止时，最后保存之后的步骤可能需要重做。GPU 浮点结果的逐位复现仍待验证。

```bash
quota -s
df -h "$run"
read -r -p 'Verified remaining Home quota in MiB: ' PILOT_HOME_FREE_MIB
export PILOT_HOME_FREE_MIB
export PILOT_MIN_STORAGE_MIB=512
PILOT_OUTPUT_DIR="$run" PILOT_RESUME=1 sbatch --parsable --export=ALL student/pilot.sbatch
```

续跑使用重新核实的可用额度，已有输出已计入登录节点的使用量。若只剩少量轮次，可根据待补 checkpoint 与日志预算调低启动门槛。每轮检查继续生效。

第二天在 Windows PowerShell 下载。

```powershell
$pilotRemote = 'bingyu_yang@csil.cs.ucsb.edu'
$pilotJobId = Read-Host 'Slurm Job ID'
$pilotDestination = Join-Path (Get-Location) 'pilot_downloads'
New-Item -ItemType Directory -Force $pilotDestination | Out-Null
scp -r "${pilotRemote}:~/291k/runs/pilot-$pilotJobId" $pilotDestination
```

## 4. 实验设置与验证边界

`student/pilot.py` 按顺序执行 GPU integration、10 步 principle smoke、三种策略的最长样本测试、E01–E10。每轮使用单独进程，固定模型 `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`、BF16 base、FP32 adapter、seed 42。E01–E10 共用固定顺序的 100 个题目。Prompt A 默认，E10 使用 B。基于已完成训练时间和可选评估时间决定是否启动后续实验。时间或显存不足时，保留状态和输出。

`suite.json` 保存实验矩阵和数据哈希，`plan.json` 保存题目顺序和开发集选择。启动时逐项核对 `load_samples()` 返回的 ID 与计划一致，再把实际返回顺序写入各轮 `config.json` 及步日志。`config.json` 也保存实际版本、设备、AdamW 参数和 tokenizer 来源。`steps.jsonl` 按步记录 loss、梯度范数、冻结及更新检查、token 与 GPU 内存。`train_seconds` 为同步逐步时间总和，`wall_seconds` 还包含模型加载、编码、保存和适用的评估。`step-*/adapter/` 可用于评估；`training.pt` 含 optimizer、RNG 与数据位置，只从可信文件恢复。

当前没有已落盘并验证的独立开发集，默认跳过评估。若明确提供 `PILOT_DEV_FILE`，程序检查与 `train_pool`、`train_ready`、`reward`、`test` 的 ID 及规范化题面重叠；开发集需有至少 32 个独立的 `id`、`question`、`gold`。使用固定 32 题、Prompt B、4096 new tokens，复用 `math_utils.is_correct`。可选评估需要 `pyarrow`、`math_verify` 和 grader 使用的 ANTLR runtime，以 Transformers `generate()` 运行。完整响应、token IDs 和配置均保留。可给已完成 adapter 补跑评估。比较时需考虑策略训练 token 数不同，仅按训练 loss 或 32 题准确率无法判断策略优劣。

本地使用已有 tokenizer-only 缓存验证真实数据。固定 seed 选得 100 个不同 ID，三种策略共同顺序一致，Prompt B 的 100 条 principle 样本也通过编码。Prompt A 最长完整序列如下。

| 策略 | 题目 ID | Tokens |
| --- | --- | ---: |
| mathOnly | `train/precalculus/134` | 2111 |
| principle | `train/intermediate_algebra/837` | 1556 |
| mistake | `train/number_theory/612` | 1534 |

实际执行 `python -B -m unittest discover -s tests -v`，29 项通过，真实 GPU integration 1 项跳过。测试覆盖真实题目顺序、返回顺序异常、文件系统和 quota 不足时的启动拦截，以及 CPU 小型 Qwen3 从 step 1 恢复。使用本地 Git Bash 执行 `bash -n student/pilot.sbatch` 通过，确认脚本为 LF，并模拟验证计算节点缺少 `quota` 时的五种预检情形。

[Slurm sbatch 参数](https://slurm.schedmd.com/sbatch.html) · [Hugging Face 固定 revision 快照](https://huggingface.co/docs/huggingface_hub/en/guides/download)
