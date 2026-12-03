#!/bin/bash
# Run a client on the first compute host and one GPU daemon on each host.
set -euo pipefail
umask 077
example_dir="${SLURM_SUBMIT_DIR:?Submit from the example directory}"
source "$example_dir/della/environment.sh"
export LM_JOB_DIR
LM_JOB_DIR=$(mktemp -d "$example_dir/.localmotion-job-${SLURM_JOB_ID}-XXXXXXXX")
export LM_JOB_KEY="$TMPDIR/server.key"
export LM_JOB_HOST
LM_JOB_HOST=$(hostname -f)
daemon_step_pid=
cleanup() {
    if [[ -n "$daemon_step_pid" ]]; then
        kill "$daemon_step_pid" 2>/dev/null || true
        wait "$daemon_step_pid" 2>/dev/null || true
    fi
    rm -rf -- "$LM_JOB_DIR" "$phase_tmp"
}
trap cleanup EXIT
openssl req -x509 -newkey rsa:2048 -noenc -days 1 -subj "/CN=$LM_JOB_HOST" \
    -addext "subjectAltName=DNS:$LM_JOB_HOST" -keyout "$LM_JOB_KEY" \
    -out "$LM_JOB_DIR/ca.crt" >/dev/null 2>&1
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=96 \
    --gres=gpu:h100:8 --kill-on-bad-exit=1 bash "$example_dir/della/node.sh" &
daemon_step_pid=$!
python -u "$@"
wait "$daemon_step_pid"
daemon_step_pid=
