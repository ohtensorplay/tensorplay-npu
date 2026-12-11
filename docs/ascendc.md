# Fused kernels

The operators under `ascendc/` compute several steps of one operator in a single
device pass. They are **optional**: with the library absent, every operator falls
back to the operator-library composition, which is correct and costs one launch
per step.

The fallback is silent. No Python code changes behaviour, the suite passes
either way, and a benchmark diff shows up as a constant offset rather than an
error — which is how the library once sat in the tree unbuilt while every fused
operator quietly ran the slow path. Two things exist so that cannot happen
again: `tools/build_ascendc.sh --check`, which loads the library and looks for
its launch symbol, and `tools/check_ascendc_contract.py`, which keeps the
`dlopen` names on both sides in step without needing a card.

## Build

```bash
tools/build_ascendc.sh                  # detects the toolkit and the card
SOC_VERSION=ascend910b3 tools/build_ascendc.sh
tools/build_ascendc.sh --check          # only report what is loaded
```

The script does three things a plain `cmake ..` does not:

- sources the toolkit and passes `-DSOC_VERSION`, which the kernel makefiles
  require and cannot infer from the machine;
- makes `${ASCEND_HOME_PATH}/data/platform_config` reachable. A split install
  keeps the compiler tree in `compiler/tikcpp` and the soc specifications in
  `aarch64-linux/data`, so the package root has no `data` directory and the
  configure step stops at `SOC_VERSION value not set` for the wrong reason;
- maps the card to a soc. The card reports a name (`Ascend910_9362`), not the
  target (`ascend910b3`), and a kernel built for the wrong soc fails at launch
  with an AICore error instead of failing to build.

The output lands in `tensorplay_npu/lib/libtp_ascendc.so`, the first directory
the loader searches after the environment variable and the plain library name.

## What is fused today

| Kernel | Replaces | Geometry |
| --- | --- | --- |
| `tp_prelu_bwd` | `gt → where → mul → where` (5 launches) | dense float32 operand, slope broadcasting along one axis |

`_prelu_kernel_backward` in the paired benchmark: 69.2 µs before the library
was built, 54.1 µs after, against `torch_npu`'s 28.2 µs single
`aclnnPreluBackward` launch. The remaining gap is the launch wrapper rather than
the arithmetic — a single device pass is already happening.

## Why `aclnnPreluBackward` is not used instead

It wants a slope of one element or of the channel count, and answers the slope's
gradient over that reduced shape. This entry point owes the gradient in the
broadcast shape — the reduction onto the slope shape belongs to the caller — so
the operator cannot express it, and `aclnn` rejects a dense slope outright:

```
AclNN_Parameter_Error(EZ1001): the number of weight elements must be 1 or self channel size
```

## Adding a kernel

1. Write the device entry point in `ascendc/kernels/<op>.cpp` as
   `extern "C" __global__ __aicore__ void tp_<op>(...)`.
2. Write the launch stub in `ascendc/host/<op>.cpp` as
   `extern "C" int tp_<op>_launch(...)`, calling `aclrtlaunch_tp_<op>`.
3. Look the stub up in the backend with `dlsym(handle, "tp_<op>_launch")` behind
   a geometry check, keeping the composition as the fallback.
4. Run `python tools/check_ascendc_contract.py`, then
   `tools/device_acceptance.sh --build-kernels`.
