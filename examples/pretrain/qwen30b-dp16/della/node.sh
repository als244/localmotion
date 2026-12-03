#!/bin/bash
set -euo pipefail
example_dir="${SLURM_SUBMIT_DIR:?}"
source "$example_dir/della/environment.sh"
python -u -m della.service
