#!/usr/bin/env bash
#SBATCH --job-name=student-pilot
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=slurm-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
output="${PILOT_OUTPUT_DIR:-$HOME/291k/runs/pilot-$SLURM_JOB_ID}"
mkdir -p "$output"
exec > >(tee -a "$output/bootstrap.log") 2>&1
trap 'echo "Slurm requested shutdown during initialization"; exit 1' USR1 TERM
echo "Job $SLURM_JOB_ID on $(hostname); durable output $output"

# ECI compute nodes can use the headroom verified on the login node.
min_storage=${PILOT_MIN_STORAGE_MIB:-512}
[[ "$min_storage" =~ ^[1-9][0-9]*$ ]] || { echo "PILOT_MIN_STORAGE_MIB must be a positive integer"; exit 1; }
home_fs=$(df -Pk "$output" | awk 'END {print $1}')
home_free=$(df -Pk "$output" | awk 'END {print $4}')
quota_free=
if command -v quota >/dev/null 2>&1; then
    quota_text=$(quota -w 2>&1 || true)
    printf '%s\n' "$quota_text"
    quota_free=$(awk -v fs="$home_fs" '$1 == fs && NF >= 4 {
    used=$2; gsub(/\*/, "", used);
    if (used ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && $4 ~ /^[0-9]+$/) {
        cap=($3 > 0 ? $3 : $4); if (cap > 0) print cap-used;
    }
    }' <<<"$quota_text")
fi
if [[ -n "${PILOT_HOME_FREE_MIB:-}" ]]; then
    [[ "$PILOT_HOME_FREE_MIB" =~ ^[0-9]+$ ]] || { echo "Invalid PILOT_HOME_FREE_MIB"; exit 1; }
    verified_quota=$((10#$PILOT_HOME_FREE_MIB * 1024))
    if [[ -z "$quota_free" ]] || (( verified_quota < quota_free )); then
        quota_free=$verified_quota
    fi
fi
if [[ -z "$quota_free" ]] || (( quota_free < min_storage * 1024 || home_free < min_storage * 1024 )); then
    echo "Need at least $min_storage MiB of quota and filesystem headroom."
    echo "Run quota -s on the login node and set PILOT_HOME_FREE_MIB to the verified available MiB."
    exit 1
fi
echo "Storage preflight: minimum ${min_storage} MiB; quota ${quota_free} KiB; filesystem ${home_free} KiB"

node_parent=$(realpath "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}")
case "$node_parent/" in
    "$(realpath "$HOME")/"*) echo "Temporary model storage must be outside Home"; exit 1 ;;
esac
node_free=$(df -Pk "$node_parent" | awk 'END {print $4}')
if (( node_free < 3 * 1024 * 1024 )); then
    echo "Need at least 3 GiB of node scratch for model and cache"; exit 1
fi
scratch=$(mktemp -d "$node_parent/student-pilot-${SLURM_JOB_ID}.XXXXXX")
echo "Node-local workspace $scratch"
findmnt -T "$scratch" -o TARGET,SOURCE,FSTYPE
case "$(findmnt -T "$scratch" -n -o FSTYPE)" in
    nfs*|lustre|gpfs|cifs|smb*|ceph|beegfs) echo "Select a node-local SLURM_TMPDIR"; exit 1 ;;
esac
export TMPDIR="$scratch" HF_HOME="$scratch/hf" HF_HUB_CACHE="$scratch/hf/hub" HF_XET_CACHE="$scratch/hf/xet"
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE

set +u
source /opt/conda/etc/profile.d/conda.sh
conda activate "${PILOT_CONDA_ENV:-beta}"
set -u
end=$(scontrol show job -o "$SLURM_JOB_ID" | sed -n 's/.* EndTime=\([^ ]*\).*/\1/p')
deadline=$(date -d "${end:?Slurm EndTime unavailable}" +%s)

export PILOT_MODEL_DIR="$scratch/model"
python -B - <<'PY'
import os
from pathlib import Path

from student.encode import MODEL, REVISION

target = Path(os.environ["PILOT_MODEL_DIR"])
staged = os.environ.get("PILOT_STAGED_SNAPSHOT")
if staged:
    import shutil

    staging = Path(staged).resolve()
    if staging.is_relative_to(Path.home().resolve()) or staging.name != REVISION:
        raise ValueError("Staging must be outside Home in the directory named by the pinned revision")
    shutil.copytree(staging, target)
else:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(MODEL, revision=REVISION, local_dir=target)
    except Exception:
        print("If the compute node is offline, stage the pinned snapshot on non-Home shared storage on the login node.")
        print("Set PILOT_STAGED_SNAPSHOT to that revision directory before submitting a new job.")
        raise
if not (target / "config.json").is_file() or not any(target.glob("*.safetensors")):
    raise ValueError("No complete model snapshot found at the staged path")
print(f"Prepared {MODEL}@{REVISION} in {target}")
PY

args=(--model-dir "$PILOT_MODEL_DIR" --output "$output" --deadline "$deadline"
      --home-free-kib "$quota_free" --slurm-log "$PWD/slurm-$SLURM_JOB_ID.out")
[[ -z "${PILOT_DEV_FILE:-}" ]] || args+=(--dev-file "$PILOT_DEV_FILE")
[[ "${PILOT_RESUME:-0}" != 1 ]] || args+=(--resume)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python -B -m student.pilot "${args[@]}"
