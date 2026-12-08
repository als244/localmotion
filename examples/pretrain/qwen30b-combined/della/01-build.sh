#!/bin/bash
#SBATCH --job-name=qwen30b-combined-build
#SBATCH --output=artifacts/preperation/build-%j.log
#SBATCH --partition=pli-c
#SBATCH --account=pli
#SBATCH --qos=pli-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=00:25:00

set -euo pipefail
example_dir=${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
source "$example_dir/della/environment.sh"
# Use one compiler worker for the four sizes in each layout.
export TORCHINDUCTOR_COMPILE_THREADS=1
# Reuse validated captures when another example builds the same layout and shape.
export LOCALMOTION_BUILD_CACHE_DIR="${LOCALMOTION_BUILD_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/localmotion/build}"
python -u "$example_dir/build_programs.py"
