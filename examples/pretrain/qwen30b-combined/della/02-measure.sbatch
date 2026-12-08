#!/bin/bash
#SBATCH --job-name=qwen30b-combined-measure
#SBATCH --output=artifacts/logs/measure-%j.log
#SBATCH --partition=pli-c
#SBATCH --account=pli
#SBATCH --qos=pli-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=950G
#SBATCH --gres=gpu:h100:8
#SBATCH --time=00:45:00

set -euo pipefail
example_dir="${SLURM_SUBMIT_DIR:?Submit the job from the example directory}"
source "$example_dir/della/environment.sh"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
srun --nodes=1 --ntasks=1 --cpus-per-task=96 --gres=gpu:h100:8 python -u "$example_dir/measure_programs.py"
