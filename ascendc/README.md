# Fused Ascend C kernels

The operators in this directory compute several steps of one operator in a
single device pass. They are optional: with the library absent, every operator
falls back to the operator-library composition, which costs one launch per
step and shows up as a constant offset in the benchmark.

The fallback is silent by design — no Python code changes behaviour, and the
suite passes either way. That silence is also why the library has to be
checked for explicitly: run `tools/build_ascendc.sh --check` after building, or
`tools/device_acceptance.sh` before a release.

## Building

```bash
tools/build_ascendc.sh                  # detects the toolkit and the card
SOC_VERSION=ascend910b3 tools/build_ascendc.sh
tools/build_ascendc.sh --check          # only report what is loaded
```

The script does three things that a plain `cmake ..` does not:

- sources the toolkit and passes `-DSOC_VERSION`, which the kernel makefiles
  require (they cannot infer the compilation target from the machine);
- makes `${ASCEND_HOME_PATH}/data/platform_config` reachable. A split install
  keeps the compiler tree in `compiler/tikcpp` and the soc specifications in
  `aarch64-linux/data`, so the package root has no `data` directory and the
  configure step stops at `SOC_VERSION value not set` for the wrong reason.
  The script links the architecture package's `data` into place;
- maps the card to a soc. The card reports a name (`Ascend910_9362`), not the
  target (`ascend910b3`), and a kernel built for the wrong soc launches with
  an AICore error rather than failing to build.

The output lands in `tensorplay_npu/lib/libtp_ascendc.so`, which is the first
directory `ascendc_kernel_library()` searches after the environment variable
and the plain library name.

## Layout

| Path | Role |
| --- | --- |
| `CMakeLists.txt` | builds `tpk_kernels` (device) and `tp_ascendc` (host) |
| `kernels/*.cpp` | one device image per operator, `extern "C" __global__ __aicore__` |
| `host/*.cpp` | plain C launch stubs, resolved through `dlopen` by the backend |

A fused kernel is reached only when its geometry holds: `prelu_bwd` covers a
dense float32 operand whose slope broadcasts along one axis, and the caller
keeps the operator-library composition for everything else. The kernel returns
the slope's gradient in the broadcast shape, which is the contract the entry
point documents — the reduction onto the slope shape stays with the caller.

## Contract check

`tools/check_ascendc_contract.py` runs without a device and without the
toolkit. It keeps the names on the two sides of the `dlopen` in step (host stub
symbol, kernel entry point, the string the backend looks up) and keeps the
build output directory where the loader searches. That combination is what
silently rotted before: the sources were in the tree, the library was never
built, and every fused operator quietly took the slow path.
