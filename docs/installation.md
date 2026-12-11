# Installation

## Requirements

- Linux (aarch64 or x86_64) with a Huawei Ascend card;
- the **CANN toolkit**, sourced so that `ASCEND_HOME_PATH` is set;
- Python 3.10 or newer;
- TensorPlay: `pip install tensorplay`.

## Install

```bash
pip install tensorplay-npu
```

The wheel carries the native sources, not a compiled object: the C++ half is
compiled against the toolkit installed on the machine that first loads the
backend, and the result is cached under `~/.cache/tensorplay_extensions`. That
keeps the wheel platform-independent and means a `pip install -U` picks up new
kernels without rebuilding TensorPlay.

## Environment variables

| Variable | Effect |
| --- | --- |
| `ASCEND_TOOLKIT_HOME` | toolkit root, when it is not at the default `/usr/local/Ascend/ascend-toolkit/latest` |
| `TENSORPLAY_EXTENSIONS_DIR` | where the compiled extension is cached |
| `TENSORPLAY_NPU_ASCENDC_LIB` | an explicit `libtp_ascendc.so`, for a fused-kernel build kept outside the package |
| `TENSORPLAY_DEVICE_BACKEND_AUTOLOAD=0` | do not let `import tensorplay` load this backend; load it by hand with `tensorplay_npu.load()` |

## Verify

```bash
python - <<'PY'
import tensorplay as tp
import tensorplay_npu

x = tp.randn(4, 4, device="npu")
print((x + x).device)          # npu:0
print(tp.npu.memory_allocated())
PY
```

A wrong result here is almost always a toolkit mismatch rather than a kernel
bug: compare the card and the toolkit version with the compatibility table in
the README first.

## Building the fused kernels

Optional, and worth a measurable amount on the operators it covers:

```bash
tools/build_ascendc.sh
tools/build_ascendc.sh --check
```

Details, including the two toolkit-layout problems the script solves, are on
the [Fused kernels](ascendc.md) page.
