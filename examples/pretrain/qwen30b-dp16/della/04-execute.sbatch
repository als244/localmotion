#!/bin/bash
#SBATCH --job-name=qwen16-execute
#SBATCH --output=artifacts/execution/execute-%j.log
#SBATCH --partition=pli-c
#SBATCH --account=pli
#SBATCH --qos=pli-short
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=950G
#SBATCH --gres=gpu:h100:8
#SBATCH --exclusive
#SBATCH --time=00:35:00

set -euo pipefail
layout=${1:?Choose dp16 or two-replicas}
case "$layout" in
    dp16|two-replicas) ;;
    *) echo "Choose dp16 or two-replicas" >&2; exit 2 ;;
esac
artifacts=${QWEN_RUN_DIR:-artifacts}
[[ "$artifacts" = /* ]] || artifacts="$SLURM_SUBMIT_DIR/$artifacts"
output="$artifacts/execution/$layout/nsys"
if [[ ! -e "$output" && ! -L "$output" ]]; then
    storage="$HOME/storage/training/examples/pretrain/qwen30b-dp16/$layout/nsys"
    if [[ -n "${QWEN_RUN_DIR:-}" ]]; then
        storage="$HOME/storage/training/examples/pretrain/qwen30b-dp16/$layout/$SLURM_JOB_ID/nsys"
    fi
    mkdir -p -- "$storage" "$(dirname "$output")"
    ln -s -- "$storage" "$output"
fi
exec bash "$SLURM_SUBMIT_DIR/della/run-phase.sh" train.py "$layout"
