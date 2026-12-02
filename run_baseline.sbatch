#!/bin/bash
# Uses however many GPUs Slurm gives the job (1-4). Submit with e.g.
#   sbatch --gres=gpu:v100:2 run_baseline.sbatch
# Extra args go to baseline.py, e.g. a quick test:
#   sbatch --gres=gpu:v100:1 --time=00:30:00 run_baseline.sbatch --limit 200
# Optional env vars: MODELS="Qwen3-0.6B" (default: both), OUT=<results folder> (default: one per job; reuse a
# folder, with the same GPU count, to resume a job that timed out), e.g. pass@16 for one model:
#   MODELS=Qwen3-0.6B sbatch --gres=gpu:v100:4 --time=08:00:00 run_baseline.sbatch --n-samples 16 --chunk-size 250
# On V100, vLLM 0.10.2's V1 engine falls back to FlexAttention, which ran at ~5 tok/s (unusable), so
# default to the older V0 engine (xformers). To try V1 anyway: VLLM_USE_V1=1 sbatch ...
#SBATCH --job-name=math-baseline
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

cd /home/vigyan/robotlearning291Kproj
source /sw/miniconda/miniconda-3.13/etc/profile.d/conda.sh
conda activate ./.venv
export HF_HUB_OFFLINE=1
export VLLM_USE_V1=${VLLM_USE_V1:-0}

# Slurm sets CUDA_VISIBLE_DEVICES to the allocated GPUs, e.g. "0,1,2".
IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
N=${#GPUS[@]}
OUT=${OUT:-results/math_full/$SLURM_JOB_ID}   # one folder per job so shards from different runs never mix
echo "Running on $(hostname) with $N GPU(s): $CUDA_VISIBLE_DEVICES, VLLM_USE_V1=$VLLM_USE_V1"

for MODEL in ${MODELS:-Qwen3-0.6B Qwen3-1.7B}; do
    PIDS=()
    for i in "${!GPUS[@]}"; do
        CUDA_VISIBLE_DEVICES=${GPUS[$i]} python baseline.py --model models/$MODEL --out-dir $OUT \
            --shard $i --num-shards $N "$@" > logs/${SLURM_JOB_ID}_${MODEL}_shard$i.log 2>&1 &
        PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do
        wait $pid || { echo "$MODEL: a shard failed, see logs/${SLURM_JOB_ID}_${MODEL}_shard*.log"; exit 1; }
    done
done

python summarize.py $OUT
