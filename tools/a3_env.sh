#!/usr/bin/env bash
# Remote Ascend A3 build & runtime environment.
# Source on A3: `source /workspace/tp/a3_env.sh` (or via `tools/a3_run.sh`).
# Keeps ALL caches, temp files, and build outputs under /workspace.

if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    # shellcheck disable=SC1091
    . /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1 || true
fi

# Put venv FIRST, then Python 3.11.15 (ninja 1.13.2, pytest, torch_npu,
# triton_ascend), then LLVM 20 (ld.lld 20.0.0) on PATH so `python` resolves to
# /workspace/tp/venv/bin/python while CMake/cpp_extension find ninja & ld.lld.
for _tp_bin in \
    /usr/local/llvm-install/bin \
    /usr/local/python3.11.15/bin \
    /workspace/tp/venv/bin
do
    if [ -d "$_tp_bin" ]; then
        case ":$PATH:" in
            *":$_tp_bin:"*) ;;
            *) export PATH="$_tp_bin:$PATH" ;;
        esac
    fi
done
unset _tp_bin

# Storage & cache roots (all under /workspace, never /)
export TMPDIR="${TMPDIR:-/workspace/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/workspace/cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/workspace/cache/pip}"
export TENSORPLAY_EXTENSIONS_DIR="${TENSORPLAY_EXTENSIONS_DIR:-/workspace/cache/tp_ext}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/workspace/cache/triton}"

# ccache 4.9.1 turbo settings (50G cache under /workspace/cache/ccache)
export CCACHE_DIR="${CCACHE_DIR:-/workspace/cache/ccache}"
export CCACHE_SLOPPINESS="${CCACHE_SLOPPINESS:-pch_defines,time_macros,include_file_mtime}"
export CCACHE_COMPRESS="${CCACHE_COMPRESS:-1}"
export CCACHE_COMPRESSLEVEL="${CCACHE_COMPRESSLEVEL:-1}"
export CCACHE_NOHASHDIR="${CCACHE_NOHASHDIR:-1}"

# Parallelism & build generator defaults for the 640-core A3 host
export MAX_JOBS="${MAX_JOBS:-128}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$MAX_JOBS}"
export CMAKE_GENERATOR="${CMAKE_GENERATOR:-Ninja}"

# GCC 13 monolithic .gch slows 43-way cold builds and breaks ccache across
# build-dir wipes; keep PCH off by default for g++ (1.16s warm ccache rebuilds)
# and on for clang++ (lazy AST PCH: 20.8s cold, 5.7s/10.2s 1-file incremental).
if [ -z "${TP_NPU_USE_PCH+x}" ]; then
    case "${CXX:-g++}" in
        *clang*) export TP_NPU_USE_PCH=1 ;;
        *) export TP_NPU_USE_PCH=0 ;;
    esac
fi

# Ascend A3 (910C / Ascend910_9382) defaults
export ASCEND_SOC_VERSION="${ASCEND_SOC_VERSION:-Ascend910_9382}"
export TP_NPU_ARCH="${TP_NPU_ARCH:-dav-2201}"

mkdir -p \
    "$TMPDIR" \
    "$XDG_CACHE_HOME" \
    "$PIP_CACHE_DIR" \
    "$TENSORPLAY_EXTENSIONS_DIR" \
    "$TRITON_CACHE_DIR" \
    "$CCACHE_DIR" 2>/dev/null || true
