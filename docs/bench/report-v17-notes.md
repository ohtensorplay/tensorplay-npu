# NPU kernel optimizations, pass 17

Measurements: `report-cloud-v17.csv` (658 paired operators, 379 ahead, 279 behind,
geomean 1.140x).  The run was taken on a loaded machine, which makes the totals
incomparable with `report-cloud-v16` in absolute terms — see "Environment" below.
The per-operator effects below are normalised against the drift the reference
side shows over the same window, and those are the numbers to trust.

## The change: stop calling `Tensor::data_ptr()`

`Tensor::data_ptr()` costs **13.0 us** per call on this backend, against
**0.34 us** for a CPU tensor and **0.94 us** for the equivalent storage lookup
(`t.untyped_storage().data_ptr()` measured through Python, which includes the
binding).  The accessor is out of line in `libtp_p10` and, for a device tensor,
takes a path far heavier than the arithmetic it performs.

The copy family called it twice per operation, so `copy_`, `clone`,
`masked_fill`, `slice_scatter` and every host mirror paid ~26 us of pure
overhead before any ACL call.

`bytes_of()` in `AscendTensor.h` reads the storage base and adds the element
offset — the same result the accessor returns — and every hot call site in
`AscendTensor.cpp`, `CopyKernels.cpp`, `IndexKernels.cpp` and
`ActivationKernels.cpp` now uses it.

Measured on an otherwise idle chip, same process, before and after:

| operator | before | after |
|---|---|---|
| `copy_` | 31.1 us | **2.84 us** |
| `clone` | 53.3 us | **6.11 us** |
| `masked_fill` | 80.4 us | **40.8 us** |
| `item` | 46.8 us | **18.2 us** |

Through the paired harness, normalised to the reference drift (tp delta divided
by torch delta, so 1.0 means "no change of our own"):

| operator | v16 | v17 |
|---|---|---|
| `clone` | 0.35x | **1.70x** |
| `copy_` | 0.52x | **1.67x** |
| `masked_fill` | 0.34x | **1.54x** |
| `slice_scatter` | 0.39x | **2.11x** |
| `_foreach_copy` | 0.59x | **4.21x** |
| `_foreach_copy_` | 0.22x | **1.07x** |
| `to_sparse_csc` | 0.51x | **1.84x** |

## What the remaining gaps are made of

Two ACL behaviours dominate every operator that mixes a launch with a host read.
Both were measured directly with `ctypes` against `libascendcl`, and both are
worth knowing before the next pass.

1. **A device-to-host copy ordered behind queued work costs ~925 us, and that is
   the platform, not this backend.**  On an idle stream the same 64-byte copy
   takes 17 us; enqueue any kernel first and `aclrtMemcpyAsync` +
   `aclrtSynchronizeStream` costs 924 us, on a created stream and on the
   implicit one alike.  `aclrtSynchronizeDevice` behind the same kernel is
   465 us, `aclrtSynchronizeEvent` 950 us, a `aclrtStreamQuery` spin loop 466 us.
   `torch_npu` measures the same wall: `abs(x)` then `s.item()` is **923 us**,
   `x.add_(s_0d, 1.5)` is **922 us** against our 924 us.  The kernel-completion
   notification on this chip simply arrives on a ~1 ms timer, so no host read
   after a launch can be cheaper; the only way out is not to read.
2. **`aclrtMemcpy` (the synchronous entry point) does not order behind our
   stream.**  After launching `abs` on a 8192x8192 tensor it returns stale data
   (`0.0` instead of `1.486`), so it cannot replace the async form even though it
   is fast (30 us idle, 90 us after a launch).

Consequence: any operator that reads a scalar back to the host while work is
pending pays ~1 ms.  `item`/`_local_scalar_dense` only escape because their
inputs are usually quiescent, but `_foreach_add.Tensor` and
`_foreach_add_.Tensor` do not: the core's Python binding converts the 0-d NPU
argument to a `Scalar` through `Tensor::item()` before the operator is even
selected, so those two sit at 925 us (0.04x) instead of ~35 us.  Torch's own
`_foreach_add_` never takes that read (a 0-d NPU tensor stays a tensor operand),
which is the entire 26x gap: our `add_(0d, alpha)` costs exactly what torch's
`add_(0d, alpha)` costs, 922 us against 924 us.  So this is a core-side argument
conversion difference, out of reach of the backend; it needs the binding to stop
wrapping device 0-d tensors as scalars.

An experiment to move the whole runtime onto the implicit stream (so that copies
and launches share one queue) was measured and **reverted**: it leaves the copy
latency above unchanged and makes ordinary launches slower (`copy_` 2.84 us ->
11.4 us, `abs` 5.71 us -> 11.2 us).

A guard check on `scatter_reduce_` shows the native `aclnnScatter` path is in
fact selected (`native=1`, 176 us on a 6x8 operand), so its 925 us row in this
report comes from the host-read penalty above rather than a CPU fallback; the
amax/amin forms have no `aclnnScatterReduce` equivalent in CANN 9.1 (only
`ScatterMax`/`ScatterMin`, whose accumulate semantics differ) and stay on the
host until a kernel exists.  `_prelu_kernel_backward` (54 us against 28 us) does
run the fused Ascend C kernel; its cost is the launch plus two output
allocations, not a fallback.

## Pre-existing problems found while validating

All of these reproduce on the `candidate` build from before this pass, so they
are not caused by it:

- `_foreach_add.Tensor` / `_foreach_add_.Tensor` stall on the scalar conversion
  described above.
- `embedding_backward` returns zeros for f32 (candidate raises an ACL parameter
  error instead); `torch.testing.assert_close` then aborts the process.
- `max_pool3d_backward` returns values off by ~2.2x.
- `tests/test_npu.py::test_activations[dtype0]` misses its fp16 tolerance by
  14% (4.67e-4 against 4.10e-4).
- The full `tests/` sweep segfaults around `test_max_pool3d_backward` under the
  accumulated state of the earlier failures; the single test exits with an
  assertion instead.

## Environment

`uptime` load average was 6.1 (40 cores) during v17 against 2.3 during v16, and
the reference side shows the same drift: median torch time is 1.26x the v16
value, median tp time 1.82x.  Unrelated operator pairs move together
(`arctan`, `isfinite`, `ger`, `signbit` all land at ~2.9x on both sides), so the
headline geomean is dominated by machine load, not by code.  Compare sequence
numbers and normalised deltas, not raw microseconds, across runs.
