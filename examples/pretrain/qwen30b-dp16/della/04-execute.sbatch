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
exec bash "$SLURM_SUBMIT_DIR/della/run-phase.sh" train.py "${1:?Choose dp16 or two-replicas}"
