#!/usr/bin/env bash
# Fast remote execution on Ascend A3 using SSH ControlMaster multiplexing.
# Does NOT modify ~/.ssh/config; reuses /tmp/tp-a3-ssh-%r@%h:%p for <0.1s RTT.
#
# Usage:
#   ./tools/a3_run.sh "python -c 'import tensorplay_npu; print(tensorplay_npu.is_available())'"
#   ./tools/a3_run.sh --raw "nvidia-smi || npu-smi info"
#   ./tools/a3_run.sh --close   # tear down the persistent ControlMaster socket

set -euo pipefail

A3_HOST="${A3_HOST:?set A3_HOST to your remote Ascend A3 SSH host alias}"
CONTROL_PATH="${A3_SSH_CONTROL_PATH:-/tmp/tp-a3-ssh-%r@%h:%p}"
SSH_OPTS=(
    -o ControlMaster=auto
    -o ControlPersist=30m
    -o "ControlPath=${CONTROL_PATH}"
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=6
    -o LogLevel=ERROR
)

RAW_MODE=0
if [ "${1:-}" = "--close" ]; then
    exec ssh "${SSH_OPTS[@]}" -O exit "$A3_HOST"
elif [ "${1:-}" = "--check" ]; then
    exec ssh "${SSH_OPTS[@]}" -O check "$A3_HOST"
elif [ "${1:-}" = "--raw" ]; then
    RAW_MODE=1
    shift
fi

if [ "$#" -eq 0 ]; then
    exec ssh "${SSH_OPTS[@]}" "$A3_HOST"
fi

if [ "$#" -eq 1 ]; then
    CMD="$1"
else
    printf -v CMD '%q ' "$@"
fi

if [ "$RAW_MODE" -eq 1 ]; then
    exec ssh "${SSH_OPTS[@]}" "$A3_HOST" "$CMD"
fi

# Source /workspace/tp/a3_env.sh when present, with inline fallback so commands
# still work before the first sync.
REMOTE_WRAPPER='
if [ -f /workspace/tp/a3_env.sh ]; then
    . /workspace/tp/a3_env.sh
else
    [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ] && . /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1 || true
    export PATH="/workspace/tp/venv/bin:/usr/local/python3.11.15/bin:/usr/local/llvm-install/bin:$PATH"
    export TMPDIR=/workspace/tmp XDG_CACHE_HOME=/workspace/cache PIP_CACHE_DIR=/workspace/cache/pip
    export TENSORPLAY_EXTENSIONS_DIR=/workspace/cache/tp_ext TRITON_CACHE_DIR=/workspace/cache/triton
    export CCACHE_DIR=/workspace/cache/ccache CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime
    export CCACHE_COMPRESS=1 CCACHE_COMPRESSLEVEL=1 CCACHE_NOHASHDIR=1 MAX_JOBS=128 CMAKE_GENERATOR=Ninja
fi
'

exec ssh "${SSH_OPTS[@]}" "$A3_HOST" "${REMOTE_WRAPPER}${CMD}"
