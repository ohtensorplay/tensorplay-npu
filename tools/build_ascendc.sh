#!/usr/bin/env bash
# Build the fused Ascend C kernels into tensorplay_npu/lib/libtp_ascendc.so.
#
# The library is optional at run time: without it every fused operator falls
# back to the operator-library composition, which costs one launch per step.
# Nothing in the Python package notices the fallback, so this script is the
# only place that says out loud whether the fused kernels are actually there.
#
#   tools/build_ascendc.sh                 # detect the toolkit and the card
#   SOC_VERSION=ascend910b3 tools/build_ascendc.sh
#   tools/build_ascendc.sh --check         # only report what is loaded
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
lib="${root}/tensorplay_npu/lib/libtp_ascendc.so"

load_check() {
    python3 - "$lib" <<'PY'
import ctypes
import sys

path = sys.argv[1]
try:
    handle = ctypes.CDLL(path)
except OSError as exc:  # pragma: no cover - depends on the toolkit
    print(f"cannot load {path}: {exc}")
    raise SystemExit(1)
expected = (
    "tp_prelu_bwd_launch",
    "tp_chunked_fused_ce_online_launch",
    "tp_mhc_residual_fused_launch",
    "tp_mhc_residual_bf16_fused_launch",
)
missing = [
    symbol
    for symbol in expected
    if not hasattr(handle, symbol)
]
if missing:
    print(f"{path} does not export {', '.join(missing)}")
    raise SystemExit(1)
print(f"{path} exports {len(expected)} fused entry point(s)")
PY
}

if [[ ${1:-} == "--check" ]]; then
    if [[ ! -f ${lib} ]]; then
        echo "missing ${lib}; run tools/build_ascendc.sh on a machine with CANN" >&2
        exit 1
    fi
    load_check
    exit 0
fi

toolkit=${ASCEND_HOME_PATH:-}
if [[ -z ${toolkit} ]]; then
    for candidate in "${ASCEND_TOOLKIT_HOME:-}" /usr/local/Ascend/ascend-toolkit/latest \
                     "${HOME}/Ascend/ascend-toolkit/latest" "${HOME}/Ascend/cann-"*; do
        if [[ -n ${candidate} && -f ${candidate}/bin/set_env.sh || -f ${candidate}/../set_env.sh ]]; then
            toolkit=$(cd "${candidate}" && pwd)
            break
        fi
    done
fi
if [[ -z ${toolkit} ]]; then
    echo "CANN toolkit not found; set ASCEND_HOME_PATH or ASCEND_TOOLKIT_HOME" >&2
    exit 1
fi
# shellcheck disable=SC1090,SC1091
source "${toolkit}/set_env.sh" >/dev/null 2>&1 || true

# The kernel makefiles read the soc specifications from the package root, and a
# split install keeps them in the architecture package beside it.  A missing
# copy is answered with a link rather than an edit to the toolkit.
if [[ ! -d ${ASCEND_HOME_PATH}/data/platform_config ]]; then
    for arch in "${ASCEND_HOME_PATH}"/{aarch64,x86_64}-linux; do
        if [[ -d ${arch}/data/platform_config ]]; then
            ln -sfn "${arch}/data" "${ASCEND_HOME_PATH}/data"
            echo "linked ${ASCEND_HOME_PATH}/data -> ${arch}/data"
            break
        fi
    done
fi

if [[ -z ${SOC_VERSION:-} ]]; then
    # The card reports a marketing name, not the compilation target, so the two
    # are mapped here.  An unknown card is an error rather than a guess: a
    # kernel built for the wrong soc fails at launch, not at build time.
    board=$(npu-smi info -t board -i "${ASCEND_RT_VISIBLE_DEVICES:-0}" 2>/dev/null || true)
    chip=$(npu-smi info 2>/dev/null | awk '/Ascend9/ {print $3; exit}')
    case "${board}${chip}" in
        *910B3*|*910_9362*) SOC_VERSION=ascend910b3 ;;
        *910B4*|*910_9392*) SOC_VERSION=ascend910b4 ;;
        *910B2*|*910_9382*) SOC_VERSION=ascend910b2 ;;
        *910B1*|*910_9391*) SOC_VERSION=ascend910b1 ;;
    esac
    if [[ -z ${SOC_VERSION:-} ]]; then
        echo "cannot tell the compilation target from this card;" >&2
        echo "run 'npu-smi info' and pass SOC_VERSION=ascend910b<N>" >&2
        exit 1
    fi
fi

mkdir -p "${root}/ascendc/build"
cmake -S "${root}/ascendc" -B "${root}/ascendc/build" \
      -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION="${SOC_VERSION}" >/dev/null
cmake --build "${root}/ascendc/build" -j "$(nproc)"

load_check
echo "fused kernels built for ${SOC_VERSION}"
