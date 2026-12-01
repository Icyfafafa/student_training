#!/bin/bash
# Uses however many GPUs Slurm gives the job (1-4). Submit with e.g.
#   sbatch --gres=gpu:v100:2 run_baseline.sbatch
# Extra args go to baseline.py, e.g. a quick test:
#   sbatch --gres=gpu:v100:1 --time=00:30:00 run_baseline.sbatch --limit 200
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

# Slurm sets CUDA_VISIBLE_DEVICES to the allocated GPUs, e.g. "0,1,2".
IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
N=${#GPUS[@]}
echo "Running on $(hostname) with $N GPU(s): $CUDA_VISIBLE_DEVICES"

for MODEL in Qwen3-0.6B Qwen3-1.7B; do
    for i in "${!GPUS[@]}"; do
        CUDA_VISIBLE_DEVICES=${GPUS[$i]} python baseline.py --model models/$MODEL \
            --shard $i --num-shards $N "$@" > logs/${SLURM_JOB_ID}_${MODEL}_shard$i.log 2>&1 &
    done
    wait
done

python summarize.py
