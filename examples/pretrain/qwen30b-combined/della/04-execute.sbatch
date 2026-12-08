#!/bin/bash
#SBATCH --job-name=qwen30b-combined-execute
#SBATCH --output=artifacts/logs/execute-%j.log
#SBATCH --partition=pli-c
#SBATCH --account=pli
#SBATCH --qos=pli-short
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=950G
#SBATCH --gres=gpu:h100:8
#SBATCH --time=00:35:00

set -euo pipefail
example_dir="${SLURM_SUBMIT_DIR:?Submit the job from the example directory}"
source "$example_dir/della/environment.sh"
artifacts=${QWEN_RUN_DIR:-artifacts}
[[ "$artifacts" = /* ]] || artifacts="$example_dir/$artifacts"
output="$artifacts/execution/nsys"
if [[ ! -e "$output" && ! -L "$output" ]]; then
    storage="$HOME/storage/training/examples/pretrain/$(basename "$example_dir")/nsys"
    if [[ -n "${QWEN_RUN_DIR:-}" ]]; then
        storage="$HOME/storage/training/examples/pretrain/$(basename "$example_dir")/$SLURM_JOB_ID/nsys"
    fi
    mkdir -p -- "$storage" "$(dirname "$output")"
    ln -s -- "$storage" "$output"
fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv
srun --nodes=1 --ntasks=1 --cpus-per-task=96 --gres=gpu:h100:8 python -u "$example_dir/train.py"
