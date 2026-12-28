# Installation

## Requirements

- Linux (aarch64 or x86_64) with a Huawei Ascend NPU (Ascend A3 / 910C, 910B, or 950);
- the **CANN toolkit** (9.2.0+ recommended; auto-detected from `ASCEND_TOOLKIT_HOME`, `ASCEND_HOME_PATH`, `/usr/local/Ascend/ascend-toolkit/latest`, or `/usr/local/Ascend/cann`);
- Python 3.10 or newer;
- TensorPlay (`pip install tensorplay`).

Optional:
- `triton` + `triton-ascend` 3.6+ for Stax Gen-3 Triton kernel fusion in `tp.compile(..., backend="npu")` and `backend="stax"` (no `pyACL` or `atc` required!).

## Install

```bash
pip install tensorplay-npu
```

The wheel carries the native C++ sources, not a prebuilt binary: on first load,
`tensorplay-npu` compiles against the installed CANN toolkit (using `ccache`,
fast `lld`/`gold` linking, and up to 128 parallel jobs) and caches the result
under `~/.cache/tensorplay_extensions`.

## Environment variables

| Variable | Effect |
| --- | --- |
| `ASCEND_TOOLKIT_HOME` | explicit CANN toolkit root when installed outside standard `/usr/local/Ascend` paths |
| `TENSORPLAY_EXTENSIONS_DIR` | cache directory for the compiled native extension |
| `TP_NPU_ALLOC_CONF` | allocator tuning, e.g. `expandable_segments:True` to enable CANN VMM expandable segments |
| `TP_NPU_ARCH` | explicit AscendC `--npu-arch` override (auto-detected from live device SoC when unset) |
| `TP_NPU_FAST_BUILD=1` | use `-O1` for rapid dev rebuilds (default `-O3` for release/benchmarks) |
| `TP_NPU_USE_PCH` | override PCH auto-selection (defaults to ON for `clang++`, OFF for `g++`) |
| `TENSORPLAY_NPU_ASCENDC_LIB` | explicit `libtp_ascendc.so` path for external Ascend C fused kernels |
| `TENSORPLAY_DEVICE_BACKEND_AUTOLOAD=0` | disable automatic loading on `import tensorplay`; load manually via `tensorplay_npu.load()` |

## Verify

```bash
python - <<'PY'
import tensorplay as tp
import tensorplay_npu

x = tp.randn(64, 64, device="npu", dtype=tp.bfloat16)
print((x @ x).device, tp.npu.get_device_name(0))
print("allocated:", tp.npu.memory_allocated())
PY
```

## Building optional Ascend C fused kernels

```bash
tools/build_ascendc.sh
tools/build_ascendc.sh --check
```

See [Fused kernels](ascendc.md) for details.
