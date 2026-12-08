#!/bin/bash
#SBATCH --job-name=glm53-execute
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
#SBATCH --time=00:30:00

set -euo pipefail
example_dir="${SLURM_SUBMIT_DIR:?Submit from the example directory}"
source "$example_dir/della/environment.sh"
srun --nodes=1 --ntasks=1 --cpus-per-task=96 --gres=gpu:h100:8 python -u train.py
