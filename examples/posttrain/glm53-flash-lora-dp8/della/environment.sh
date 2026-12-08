# Shared setup for head-node and Slurm phases. Reports and captures live on storage.
cd -- "$example_dir"
if [[ ! -e artifacts && ! -L artifacts ]]; then
    store="$HOME/storage/training/examples/posttrain/$(basename "$example_dir")/artifacts"
    mkdir -p -- "$store"
    ln -s -- "$store" artifacts
fi
mkdir -p -- artifacts/preperation artifacts/execution artifacts/logs
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$HOME/.conda/envs/localmotion/bin:$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
phase_tmp=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/glm53-${SLURM_JOB_ID:-head}-XXXXXXXX")
export TMPDIR="$phase_tmp"
export TORCHINDUCTOR_CACHE_DIR="$phase_tmp/inductor"
export TRITON_CACHE_DIR="$phase_tmp/triton"
trap 'rm -rf -- "$phase_tmp"' EXIT
