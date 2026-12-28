#!/usr/bin/env bash
# Sub-second rsync of local TensorPlay repos to Ascend A3 over a persistent
# SSH ControlMaster socket (preserves mtimes so depfile incremental builds
# never invalidate unchanged headers/objects!).
#
# Usage:
#   ./tools/a3_sync.sh            # sync tensorplay-npu + a3_env.sh (default)
#   ./tools/a3_sync.sh npu        # sync tensorplay-npu + a3_env.sh
#   ./tools/a3_sync.sh main       # sync tensorplay-main (protects remote build/)
#   ./tools/a3_sync.sh all        # sync both main and npu

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NPU_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${NPU_DIR}/.." && pwd)"
MAIN_DIR="${TP_MAIN_DIR:-${ROOT_DIR}/tensorplay-main}"

A3_HOST="${A3_HOST:?set A3_HOST to your remote Ascend A3 SSH host alias}"
REMOTE_ROOT="${A3_REMOTE_ROOT:-/workspace/tp}"
CONTROL_PATH="${A3_SSH_CONTROL_PATH:-/tmp/tp-a3-ssh-%r@%h:%p}"
SSH_CMD="ssh -o ControlMaster=auto -o ControlPersist=30m -o ControlPath=${CONTROL_PATH} -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o LogLevel=ERROR"

TARGET="${1:-npu}"

sync_env() {
    rsync -az -e "$SSH_CMD" \
        "${SCRIPT_DIR}/a3_env.sh" \
        "${A3_HOST}:${REMOTE_ROOT}/a3_env.sh"
}

sync_npu() {
    rsync -az --delete \
        --rsync-path="mkdir -p '${REMOTE_ROOT}/tensorplay-npu' && rsync" \
        -e "$SSH_CMD" \
        --exclude='.git/' \
        --exclude='build/' \
        --exclude='*.egg-info/' \
        --exclude='__pycache__/' \
        --exclude='*.pyc' \
        --exclude='.pytest_cache/' \
        --exclude='.ruff_cache/' \
        --exclude='.atomcode/' \
        --exclude='tmp/' \
        --exclude='refs/' \
        "${NPU_DIR}/" \
        "${A3_HOST}:${REMOTE_ROOT}/tensorplay-npu/"
    sync_env
}

sync_main() {
    if [ ! -d "$MAIN_DIR" ]; then
        echo "ERROR: tensorplay-main not found at $MAIN_DIR" >&2
        exit 1
    fi
    # Note: --exclude='build/' (without --delete-excluded) preserves remote build/
    rsync -az --delete \
        --rsync-path="mkdir -p '${REMOTE_ROOT}/tensorplay-main' && rsync" \
        -e "$SSH_CMD" \
        --exclude='.git/' \
        --exclude='build/' \
        --exclude='*.egg-info/' \
        --exclude='__pycache__/' \
        --exclude='*.pyc' \
        --exclude='.pytest_cache/' \
        --exclude='.ruff_cache/' \
        --exclude='third_party/*/.git/' \
        "${MAIN_DIR}/" \
        "${A3_HOST}:${REMOTE_ROOT}/tensorplay-main/"
    sync_env
}

case "$TARGET" in
    npu)
        sync_npu
        ;;
    main)
        sync_main
        ;;
    all)
        sync_main
        sync_npu
        ;;
    env)
        sync_env
        ;;
    *)
        echo "Usage: $0 [npu|main|all|env]" >&2
        exit 2
        ;;
esac
