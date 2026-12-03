#!/bin/bash
# Run a client on the first compute host and one GPU daemon on each host.
set -euo pipefail
umask 077
example_dir="${SLURM_SUBMIT_DIR:?Submit from the example directory}"
source "$example_dir/della/environment.sh"
if [[ "$1" == train.py ]]; then
    layout=${2:?Choose dp16 or two-replicas}
    case "$layout" in
        dp16|two-replicas) ;;
        *) echo "Unknown layout $layout" >&2; exit 2 ;;
    esac
    output="${QWEN_RUN_DIR:-artifacts}/execution/$layout/nsys"
    storage=$(realpath -e -- "$HOME/storage")
    if [[ ! -e "$output" && ! -L "$output" ]]; then
        if [[ "$(realpath -m -- "$output")" == "$storage/"* ]]; then
            mkdir -p -- "$output"
        else
            target="$storage/training/examples/pretrain/qwen30b-dp16/$layout"
            if [[ -n "${QWEN_RUN_DIR:-}" ]]; then
                target="$target/$SLURM_JOB_ID"
            fi
            mkdir -p -- "$target/nsys" "$(dirname -- "$output")"
            ln -sT -- "$target/nsys" "$output"
        fi
    fi
    destination=$(realpath -e -- "$output")
    if [[ ! -d "$destination" || ! -w "$destination" || "$destination" != "$storage/"* ]]; then
        echo "Point $output to a writable directory under $HOME/storage." >&2
        exit 1
    fi
    printf 'Nsight reports will be saved in %s\n' "$destination"
fi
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
