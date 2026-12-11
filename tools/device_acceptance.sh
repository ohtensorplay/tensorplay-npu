#!/usr/bin/env bash
# Run the acceptance gate on a machine that has an Ascend card.
#
# GitHub has no Ascend runner and this repository does not pretend otherwise:
# the hosted lanes check structure, the numeric lanes run here, and the report
# this script writes is the artifact a pull request or a release attaches. Run
# it before opening a PR that touches a kernel, and before tagging a release.
#
#   tools/device_acceptance.sh                  # suite, fused kernels checked
#   tools/device_acceptance.sh --build-kernels  # build libtp_ascendc.so first
#   tools/device_acceptance.sh --bench 60       # also run the paired benchmark
#
# Exit status is non-zero when a step fails, so it can be used as a gate.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out="${root}/device-acceptance"
mkdir -p "${out}"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
report="${out}/report-${stamp}.md"
json="${out}/report-${stamp}.json"
bench_iters=0
build_kernels=0

while [[ $# -gt 0 ]]; do
    case $1 in
        --bench) bench_iters=${2:-60}; shift 2 ;;
        --build-kernels) build_kernels=1; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

failures=0
notes=()

record() { notes+=("$1"); }

# -- preflight ---------------------------------------------------------------
if [[ -z ${ASCEND_HOME_PATH:-} && -z ${ASCEND_TOOLKIT_HOME:-} ]]; then
    echo "no CANN toolkit in the environment; source set_env.sh first" >&2
    exit 1
fi
card=$(npu-smi info 2>/dev/null | awk '/Ascend9/ {print $3; exit}' || true)
python_version=$(python3 -V 2>&1)
tp_version=$(python3 -c "import importlib.metadata as m; print(m.version('tensorplay-npu'))" 2>/dev/null || echo "source tree")
cann_version=$(cat "${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME}}/version.cfg" 2>/dev/null | head -1 || true)

# -- fused kernels -----------------------------------------------------------
if (( build_kernels )); then
    if tools/build_ascendc.sh; then
        record "fused kernels: built"
    else
        record "fused kernels: build failed"
        failures=$((failures + 1))
    fi
fi
if tools/build_ascendc.sh --check; then
    record "fused kernels: loaded"
else
    record "fused kernels: not loaded (every fused operator takes the composition fallback)"
    failures=$((failures + 1))
fi

# -- the suite ---------------------------------------------------------------
suite_log="${out}/pytest-${stamp}.log"
if (cd "${root}" && python3 -m pytest tests/ -q >"${suite_log}" 2>&1); then
    summary=$(tail -1 "${suite_log}")
    record "suite: ${summary}"
else
    summary=$(tail -5 "${suite_log}" | tr '\n' ' ')
    record "suite: FAILED -- ${summary}"
    failures=$((failures + 1))
fi

# -- optional paired benchmark ----------------------------------------------
if (( bench_iters > 0 )); then
    bench_log="${out}/bench-${stamp}.log"
    bench_out="${out}/bench-${stamp}"
    if (cd "${root}" && python3 tests/bench_npu_all.py --device npu --no-fork \
            --iters "${bench_iters}" --samples 5 --warmup 12 --out "${bench_out}" >"${bench_log}" 2>&1); then
        record "bench: $(tail -3 "${bench_log}" | tr '\n' ' ')"
    else
        record "bench: FAILED -- $(tail -3 "${bench_log}" | tr '\n' ' ')"
        failures=$((failures + 1))
    fi
fi

# -- report ------------------------------------------------------------------
{
    echo "# Device acceptance ${stamp}"
    echo
    echo "| field | value |"
    echo "| --- | --- |"
    echo "| card | ${card:-unknown} |"
    echo "| CANN | ${cann_version:-unknown} |"
    echo "| python | ${python_version} |"
    echo "| tensorplay-npu | ${tp_version} |"
    echo "| commit | $(git -C "${root}" rev-parse --short HEAD 2>/dev/null || echo unknown) |"
    echo
    echo "## Steps"
    echo
    for note in "${notes[@]}"; do
        echo "- ${note}"
    done
    echo
    echo "Failures: ${failures}"
} >"${report}"

python3 - "${json}" "${failures}" "${card:-unknown}" "${cann_version:-unknown}" <<'PY'
import json
import sys

path, failures, card, cann = sys.argv[1:5]
json.dump(
    {"card": card, "cann": cann, "failures": int(failures)},
    open(path, "w"),
    indent=2,
)
PY

cat "${report}"
exit $(( failures > 0 ? 1 : 0 ))
