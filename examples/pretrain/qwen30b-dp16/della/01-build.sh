#!/bin/bash
set -euo pipefail
example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$example_dir/della/environment.sh"
# Keep compiler work in this head-node process.
export TORCHINDUCTOR_COMPILE_THREADS=1
# Reuse validated captures when another example builds the same layout and shape.
export LOCALMOTION_BUILD_CACHE_DIR="${LOCALMOTION_BUILD_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/localmotion/build}"
python -u "$example_dir/build_programs.py"
