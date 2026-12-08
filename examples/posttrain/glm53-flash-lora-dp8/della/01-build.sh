#!/bin/bash
set -euo pipefail
example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$example_dir/della/environment.sh"
export TORCHINDUCTOR_COMPILE_THREADS=1
export LOCALMOTION_BUILD_CACHE_DIR="${LOCALMOTION_BUILD_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/localmotion/build}"
python -u build_programs.py
