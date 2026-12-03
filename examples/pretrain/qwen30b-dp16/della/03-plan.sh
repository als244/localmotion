#!/bin/bash
set -euo pipefail
example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$example_dir/della/environment.sh"
export CUDA_VISIBLE_DEVICES=""
python -u "$example_dir/make_plans.py" "$@"
