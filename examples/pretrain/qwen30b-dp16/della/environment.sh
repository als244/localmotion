# Shared Della toolchain, run directory and temporary caches.
cd -- "$example_dir"
export QWEN_DATA="${QWEN_DATA:-/scratch/gpfs/LI/as1669/shadowspill/qwen_moe_ep8_1007/data/qwen30b}"
if [[ -n "${QWEN_DATA:-}" && "$QWEN_DATA" != /* ]]; then
    export QWEN_DATA="$example_dir/$QWEN_DATA"
fi
mkdir -p -- artifacts/preperation artifacts/execution
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$HOME/.conda/envs/localmotion/bin:$CUDA_HOME/bin:$PATH"
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    export PATH="$VIRTUAL_ENV/bin:$PATH"
fi
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
phase_tmp=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/qwen30b-${SLURM_JOB_ID:-head}-XXXXXXXX")
export TMPDIR="$phase_tmp"
export TORCHINDUCTOR_CACHE_DIR="$phase_tmp/inductor"
export TRITON_CACHE_DIR="$phase_tmp/triton"
trap 'rm -rf -- "$phase_tmp"' EXIT
date -u
hostname
python -V
