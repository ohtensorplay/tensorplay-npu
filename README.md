<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/npu-lockup-white.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/npu-lockup.png">
    <img src="docs/images/npu-lockup.png" alt="Ascend" width="420">
  </picture>
</p>

<h1 align="center">tensorplay-npu</h1>

**Huawei Ascend NPU backend for [TensorPlay]** — native Ascend accelerator
support in the [TensorPlay Mega](https://www.tensorplay.cn/) ecosystem
(*Travel light. Reach the frontier.*), built on the CANN runtime and Ascend
operator library.

```python
import tensorplay as tp
import tensorplay_npu            # compiles the native part on first load

x = tp.randn(64, 64, device="npu")
y = (x @ x).relu().sum()
print(y.item())
```

[![build_and_test](https://img.shields.io/github/actions/workflow/status/ohtensorplay/tensorplay-npu/build_and_test.yml?style=flat-square&label=build%20%26%20test)](https://github.com/ohtensorplay/tensorplay-npu/actions/workflows/build_and_test.yml)
[![lint](https://img.shields.io/github/actions/workflow/status/ohtensorplay/tensorplay-npu/lint.yml?style=flat-square&label=lint)](https://github.com/ohtensorplay/tensorplay-npu/actions/workflows/lint.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![TensorPlay](https://img.shields.io/badge/powered%20by-TensorPlay-orange)](https://github.com/bluemoon-o2/TensorPlay)

<p align="center">
  <a href="./README.md"><strong>English</strong></a> ·
  <a href="./README.zh.md">中文</a> ·
  <a href="https://www.tensorplay.cn/docs/backends/npu/">Backend Manual</a> ·
  <a href="https://www.tensorplay.cn/">Website</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a>
</p>

---

## What this is

TensorPlay reserves one out-of-tree device slot (`PrivateUse1`) for
accelerators that live outside the framework.  This package fills that slot
for Huawei Ascend NPUs:

- memory comes from the Ascend runtime through a **caching allocator**;
- operators run as **operator-library calls** (single-operator `aclnn`
  entries) on the device;
- every operator without an NPU kernel yet runs on the **host** through the
  generic fallback, so models work end to end from day one;
- the device is spelled `"npu"` in TensorPlay (`tp.ones(3, device="npu")`).

The same package ships a **graph backend**: `tensorplay.compile(fn,
backend="npu")` compiles a captured region into an offline model through the
Ascend Graph Engine and runs it on the NPU — see
[Graph compilation](#graph-compilation-ascend).

The native sources ship inside the wheel and are compiled against the
installed CANN toolkit the first time the backend is loaded, then cached
under `~/.cache/tensorplay_extensions`.

## Installation

### Requirements

- a Huawei Ascend NPU with the driver and firmware installed
  (`npu-smi info` lists the card)
- the **CANN toolkit** (runtime, compiler and operator library — see the
  Ascend documentation for your card); the `npu` graph backend additionally
  uses the toolkit's **ATC** converter and its AscendCL Python bindings
  (`import acl`)
- TensorPlay installed in the same environment (`pip install tensorplay`)

### Environment variables

```bash
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.0   # CANN install path
export LD_LIBRARY_PATH=$ASCEND_TOOLKIT_HOME/lib64:$LD_LIBRARY_PATH
```

### Install the package

```bash
git clone https://github.com/ohtensorplay/tensorplay-npu.git
cd tensorplay-npu
pip install .            # or: pip install -e .
```

`import tensorplay` auto-loads the backend through the `tensorplay.backends`
entry point when `$ASCEND_TOOLKIT_HOME` holds the toolkit.  You can also load
it explicitly:

```python
import tensorplay_npu
tensorplay_npu.load()
```

### Verify

```python
import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()
a = tp.randn(2, 3, device="npu")
print((a.abs().sum()).cpu().item())   # needs an Ascend NPU
```

## Quick start

```python
import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()
tp.manual_seed(0)

x = tp.randn(256, 256, device="npu")
w = tp.randn(256, 256, device="npu")

y = x @ w                # native matrix product
z = y.relu().softmax(-1) # activations and reductions
loss = z.sum()
loss.backward()          # autograd works through the backend

print(z.cpu().shape, float(loss.cpu()))
```

## Supported operations

The backend implements the hot paths natively on the device:

| Area | Operators |
| --- | --- |
| Memory | `empty`, `*_like`, `empty.memory_format`, `zeros`/`ones`/`full` and their `*_like` forms, `eye`, `arange`, `linspace`, `logspace`, `copy_` (host/device, casts, broadcasting), `fill_`, `zero_`, `clone`, `contiguous`, `item` |
| Layout | `dim`, `numel`, `size` and `size.int`, `stride` and `stride.int`, `is_contiguous` with its memory-format form, `is_complex`, `is_floating_point`, `is_signed`, `is_quantized`, `is_distributed`, `is_pinned`, `is_coalesced`, `_version` |
| Random | `rand`, `randn`, `randint`, `randperm`, `multinomial`, `bernoulli` with the probability tensor or a scalar probability, `bernoulli_` in the scalar and tensor-probability forms, `normal_`, `uniform_`, `random_`, `exponential_`, `native_dropout` with its mask and its gradient, plus the double backward, `rand_like` and `randn_like` |
| Foreach | `_foreach_add`/`sub`/`mul`/`div` in scalar, list and tensor forms with writing forms, `_foreach_addcmul`/`addcdiv` in the scalar, list and packed-constant forms (the in-place spellings included), `_foreach_sqrt`/`neg`/`zero_`, `_foreach_maximum`/`minimum` and `_foreach_pow` in scalar, list and scalar-base-tensor forms, each with its writing form, the unary group (`_foreach_abs`/`acos`/`asin`/`ceil`/`cos`/`cosh`/`erf`/`erfc`/`exp`/`expm1`/`floor`/`frac`/`lgamma`/`log`/`log1p`/`log10`/`log2`/`reciprocal`/`round`/`rsqrt`/`sigmoid`/`sign`/`sin`/`sinh`/`tan`/`tanh`/`trunc`, all with writing forms) the `_foreach_clamp_min`/`clamp_max` spellings, `_foreach_lerp` in the scalar, list and constant-list forms with its writing form, `_foreach_norm`/`powsum` over every axis, `_foreach_mm` and `_foreach_clone`/`_foreach_copy` in the owning and writing forms, the mixed-precision `_amp_foreach_non_finite_check_and_unscale_` scan, plus the per-tensor maximum `_foreach_max` |
| Binary | `add`/`sub`/`mul`/`div` with broadcasting, in-place and scalar forms, `pow` (tensor-scalar), `fused_mul_add` in the tensor and scalar forms, `float_power_` with a scalar or tensor exponent, `maximum`/`minimum`, `fmax`/`fmin`, the clamp family, `logaddexp`/`logaddexp2`, `xlog1py`, `xlogy` in the tensor, scalar-first, scalar-second and writing forms, `copysign` in the tensor and scalar forms, `squared_difference`, `addr`, `heaviside` with its writing form, `rsub` in the tensor and scalar forms, division with a rounding mode (`trunc` or `floor`), the legacy spellings `divide`/`true_divide`/`multiply`/`subtract`/`arctan2` with their writing forms, and the writing form of the bound family under its `clip_` spelling |
| Unary | `exp`, `log`, `sqrt`, `rsqrt`, `neg`, `abs`, `relu`, `sigmoid`, `tanh`, `silu`/`swish`, `gelu` and their backward kernels, plus `exp2`/`frac`/`reciprocal`/`erfinv`/`sgn`, `square`, `lgamma`, `digamma`, `signbit`, `ndtri`, `ndtr` and `angle`, `sec`/`csc`/`cot`, `entr`, `negative`/`absolute`, the inverse circular and hyperbolic spellings (`arccos`, `arcsin`, `arctan`, `arccosh`, `arcsinh`, `arctanh`) and `deg2rad`/`rad2deg`, the writing form of every elementwise operator, `logit` with its backward, and `nan_to_num` with its writing form |
| Activation | `elu`, `celu`, `leaky_relu`, `mish`, `selu`, `relu6`, `hardsigmoid`, `hardswish`, `hardtanh`, `threshold`, `softplus`, `softshrink`, `hardshrink`, `prelu` with its slope gradient, `rrelu_with_noise` with its backward, `silu_mul`/`fused_swiglu`/`silu_and_mul` with their backward, their writing forms and the `rrelu` composite that draws through it |
| Logical | `logical_and`/`or`/`xor`/`not` with writing forms, `bitwise_and`/`or`/`xor` and the left/right shifts in the tensor, scalar and scalar-by-tensor forms with their writing spellings, `bitwise_not`, `isfinite`, `isnan`, `isinf`, `isposinf`/`isneginf`, `isclose`, `isreal`, `all`/`any`, `where` in the tensor form and with a scalar partner, `masked_fill` with a constant or tensor value and its writing form, `masked_scatter` with its writing form, and `equal` over the elementwise comparison and the reducing all |
| Contraction | `einsum` as a device-agnostic composition of permutation, reshape, matrix product and reduction, and `grouped_mm` as one group-split matrix product over cumulative row offsets |
| Quantization | `quantize_per_tensor` and `quantize_per_channel`, the affine spellings that read the scale and zero point per tensor or along one axis, and the legacy `quantized_*` family (`add`/`sub`/`mul`/`div`, `clamp` and the activations, `cat`, the pooling, convolution and linear forms, and the normalization operators) answered from a real-valued view of the integer codes; the pseudo-quantization family (`fake_quantize_per_tensor_affine` with scalar or tensor parameters, `fake_quantize_per_channel_affine`, their cached-mask forms and the mask backward) runs the shift-and-round operator directly, `fused_moving_avg_obs_fake_quant`/`_fused_moving_avg_obs_fq_helper` keep the running extremes on the device and derive the affine parameters from them, `quantize_affine`/`dequantize_affine`/`choose_scale_float8` fold the per-block parameters over the block grid, and `_amp_update_scale_` runs the loss-scale state machine |
| Spectral | `fft_rfft` over any axis with the three normalisations, and `stft` with the centring pad, the window (shorter than the transform included), the hop, and the complex or split real output |
| Sparse | `sparse_coo_tensor`, `to_dense`, `to_sparse` with the explicit sparse dimension, `to_sparse_csr`, `to_sparse_csc`/`bsr`/`bsc`, `_nnz`, `coalesce`, `sparse_mm`, `smm`, `sparse_sum` with its partial-dimension and dtype forms, `sparse_add`, `sparse_mul` (against a sparse or dense operand) and its scalar form, `sparse_sampled_addmm` with the writing form, `_sparse_addmm`, `sparse_mask`, `_sparse_sum_backward` and `spdiags`; duplicate folding runs on the device through the sparse coalesce operator, the rest reads the stored pieces through the shared implementation |
| Blas | `mm`, `addmm`, `bmm`, `matmul`, `linear` (transposed operands read in place), `mv`, `addmv`, `addmm`/`addbmm`/`baddbmm` with writing forms, `dot`, `vdot`, `ger`, `inverse`, `slogdet`/`linalg_slogdet`, `linalg_cholesky` and `cholesky` with both triangles, `linalg_cholesky_ex` with the raising check, `cholesky_solve` (and its internal helper spelling) and `cholesky_inverse` over the factor, `matrix_power`/`linalg_matrix_power` over both signs of the exponent, `linalg_qr` in the reduced, complete and factor-only modes, `svd` with and without the orthonormal factors, `_linalg_svd` and its buffer form, `linalg_svd`/`linalg_svdvals`, `nuclear_norm`, `linalg_matrix_norm` in the spectral, Frobenius, nuclear and sum-extreme orders, `linalg_cond` for the same orders, `linalg_matrix_rank` across its tolerance forms, `triangular_solve` with the transpose and unit-triangle flags, `linalg_solve_triangular` for either side and either triangle, `linalg_multi_dot` over the cheapest chain association, `linalg_cross` and the implicit-axis `cross`, `outer`, `inner` and `kron`, `matmul_backward_self`/`matmul_backward_other`, `inner_backward_self`/`inner_backward_other`, `_compute_linear_combination`, and `linalg_matrix_sqrth` rebuilt from the singular value decomposition |
| Convolution and sampling | `conv1d`, `conv2d`, the fused `conv2d_relu`, `deform_conv2d` with its bilinear sampling offsets and its backward, `conv3d`, `_conv_depthwise2d` and the rank-agnostic `convolution` and its `convolution_overrideable` spelling with the input, weight and bias gradients of each, the backward entry point that takes no separate bias shape, their transposed forms with the input, weight and bias gradients, max/average/adaptive pooling in 1-D, 2-D and 3-D, the max and adaptive-max forms with their window indices and their gradients, the max backward that recomputes the winners without saved indices, max unpooling in 2-D and 3-D, and all of their backward kernels, upsampling in 1-D, 2-D and 3-D (nearest, exact nearest, linear, trilinear, bicubic) with their gradients, `embedding` and its backward, `grid_sample` in 2-D and 3-D with its gradients, `im2col`/`col2im` with their adjoints, `cartesian_prod`, `unfold_backward`, `roi_align` with its sampling density and endpoint convention, and `embedding_bag` in the sum, mean and max modes with its three look-up side tables |
| Geometry | `box_iou` over every pair of axis-aligned boxes |
| Loss | `smooth_l1_loss`, `l1_loss`, `soft_margin_loss`, `huber_loss` with its gradient, `margin_ranking_loss`, `multi_margin_loss` with its gradient, `hinge_embedding_loss`, `poisson_nll_loss` with its gradient, `multilabel_soft_margin_loss` with the gradients for either operand, `triplet_margin_loss` across the distance orders and its swapping mode, `cosine_embedding_loss` with its gradient, `kl_div`, `binary_cross_entropy` (plain, weighted and logit-fused), the gradients of the logit-fused form with respect to either operand, the smooth-L1 and mean-squared backward, `multilabel_margin_loss_forward`, the cross-entropy / `nll_loss` family, `ctc_loss` with the sequence lengths as a list or a tensor and the none/mean/sum reductions, and the matching gradients of every loss above |
| Forward mode | the directional-derivative rules `forward_neg`/`exp`/`log`/`sin`/`cos`/`sqrt`/`tanh`/`sigmoid`/`relu`, `forward_add`/`sub`/`mul`/`div`/`pow` and `forward_mm`, each returning the primal value and its tangent |
| Attention | `scaled_dot_product_attention` (plain, causal, boolean or additive mask, grouped query heads, and the scale override), its math form and backward, `rotary_embedding` with its backward, `fused_rope`, and the `_transform_bias_rescale_qkv` preprocessing |
| Recurrent | `gru` and `lstm` across layers and directions, with the initial states, the per-layer biases and the inter-layer dropout, built from the device matrix products and gate formulas |
| Normalization | `rms_norm` (with `_fused_rms_norm` and its backward), `layer_norm`, `layer_norm_backward`, `native_layer_norm` (with backward), `instance_norm` (with backward), `batch_norm` / `native_batch_norm` and `batch_norm_backward`, plus the training surface (`batch_norm_stats`, `batch_norm_elemt`, `batch_norm_gather_stats_with_counts`, `native_batch_norm_backward`, `batch_norm_backward_reduce`, `batch_norm_backward_elemt`), `group_norm` / `native_group_norm` (with backward), `nll_loss` / `nll_loss_forward` / `nll_loss_backward` over channel-first 1-D–5-D input, `renorm` with its writing form, `embedding_renorm_` |
| Indexing | `argmax`/`argmin`, `gather`, `index_select`, `scatter.src`/`.value` with their writing forms, `scatter_add`, `scatter_reduce` with its writing form (`sum`/`prod` on device, `amin`/`amax` on the host), `cumsum`/`cumprod` (with writing forms), `cummax`/`cummin` with the allocating helper forms, `logcumsumexp` with an output type, `sort`/`argsort`/`topk`, `searchsorted` in the tensor and scalar forms, `bucketize` in the tensor and scalar forms, `repeat_interleave` in the repeats-tensor form, `take`, `index_copy`, `index_put` with its writing form and the unchecked `_index_put_impl_`, `_convert_indices_from_coo_to_csr`, `gcd`, `lcm`, `median`/`nanmedian`, `kthvalue`, `unique_dim`/`unique_dim_consecutive` |
| Shape | `expand`, `broadcast_tensors`, `diagonal`, `diag`/`diag_embed`/`diagflat`, `trace`, `tril`/`triu` with writing forms, `roll`, `repeat`, `constant_pad_nd` with its gradient, replication and reflection padding in both their fixed-rank and any-rank spellings, circular padding, and the gradients of each, `flip`, `diff`, `rot90`, `permute` as a metadata view, `permute_backward`, `squeeze_backward`, `select_backward`, `slice_backward`, `channel_shuffle`, `pixel_shuffle`/`pixel_unshuffle`, `stack`, `concat`/`concatenate`, `_chunk_cat`, `fill_diagonal_`, `vander`/`linalg_vander`, `select_scatter`/`slice_scatter`/`diagonal_scatter`, `block_diag` |
| Reduce | `sum`, `mean`, `softmax`/`log_softmax` with backward, `max`/`min`/`prod`/`var`/`std`/`var_mean`/`std_mean`/`amax`/`amin`/`aminmax` (all at once or per axis), `norm` / `linalg_vector_norm` / `linalg_norm` / `native_norm` (both the plain and the axis-and-type spellings) / `dist`, `frobenius_norm`, `pdist`, `pairwise_distance`, `sum_squared_error`/`sum_abs_error`, `trapezoid`/`cumulative_trapezoid` with the gradient of each (including the internal adjoint spelling), `nansum`, `nanmean`, `mean_dim_backward` and `_sum_dim_backward`, `linalg__powsum` |
| Statistics | `cov` over the unweighted observation matrix with its degrees-of-freedom correction, and `corrcoef` rescaled from the same covariance |
| Profiling | per-operation device time, device memory events |

The device computes in `float32`, `float16` and `bfloat16`.  Everything else
runs on the host through `cpu_fallback::register_host_fallbacks`, so **every
model runs**; data types the device does not take (integers, `float64`,
`bool`) take the host path as well.

The operators a run still sends to the host are countable, which is how the
remaining gaps are found on machine:

```python
import tensorplay_npu

tensorplay_npu.set_host_call_counting()
tensorplay_npu.reset_host_call_counts()
run_your_model()
for name, count in tensorplay_npu.host_call_counts():
    print(f"{name:40s} {count}")
```

Each entry names an operator that has no native kernel yet, ordered by how
often it was called.  The counts persist until the next reset.

## Custom operators (Ascend C)

`tensorplay_npu.library` is the Python declaration layer: it wraps
`tensorplay.library` (`custom_op`, `register_kernel`, `register_fake`,
`register_autograd`, `register_vmap`, `register_autocast`) and canonicalises
`"npu"`, `"privateuseone"` and `"PrivateUse1"` to one slot. A portable body
and an NPU kernel can coexist on the same operator:

```python
import tensorplay as tp
from tensorplay_npu import library

@library.custom_op("acme::scaled_relu", mutates_args=())
def scaled_relu(x: tp.Tensor, scale: float) -> tp.Tensor:
    return (x * scale).relu()

@library.register_kernel("acme::scaled_relu")   # defaults to the NPU slot
def _scaled_relu_npu(x, scale):
    return (x * scale).relu()

@library.register_fake("acme::scaled_relu")
def _scaled_relu_meta(x, scale):
    return x.new_empty(x.shape)
```

Ascend has no "fatbin launched from the host" path: an operator is either an
`aclnn` entry point or a device image produced by `bisheng`.  That gives two
levels of entry.

**Write an AscendC kernel**: `tensorplay_npu.utils.cpp_extension` compiles
`.asc` (`bisheng -x asc --npu-arch=...`) and `.cpp` (host g++), and links the
result with `bisheng`.  JIT uses `load` / `load_inline`; AOT uses
`AscendExtension` + `BuildExtension`.  The SoC target must be explicit:
`npu_arch="dav-2201"`, `TP_NPU_ARCH`, or derived from `ASCEND_SOC_VERSION`
(910 -> `dav-2201`, 950 -> `dav-3510`); an unknown SoC is an error rather than
a possibly wrong binary.  `dlink=True` compiles `.asc` with `-dc` for
cross-translation-unit device symbols.

**Reuse a pre-built custom-op package**: register the `libcust_ops.so` produced
by the CANN custom-op project through `load_custom_ops` below.


Operators the toolkit does not ship can still run on the device as Ascend C
custom operators: shared libraries built with the CANN custom-op project that
export the same two `aclnn` entry points as the toolkit operator libraries.
Register them and their entry points join the operator-library lookup:

```python
import tensorplay_npu

tensorplay_npu.load()  # the backend must be loaded first
tensorplay_npu.load_custom_ops("libcust_ops.so")
# or a full path: tensorplay_npu.load_custom_ops("/opt/ops/libcust_myop.so")
```

`load_custom_ops` takes one or more library paths or bare names, and bare names
are searched like the toolkit libraries.  After loading, call the op through
TensorPlay's dispatch or a kernel wrapper that names `aclnn<Op>`: a wrapper
compiled against this backend resolves `aclnnMyOp` from the custom library the
same way it resolves `aclnnAdd` from the toolkit.  Libraries can also be seeded
through the `TENSORPLAY_NPU_CUSTOM_OPS` environment variable, a `:`-separated
list read on first use, and every load drops the resolved-symbol cache so names
that failed to resolve earlier are still satisfied afterwards.

## Graph compilation (Ascend)

`tensorplay.compile(fn, backend="npu")` lowers a captured region through the
Ascend **Graph Engine** and runs it on the NPU.  The region is exported to
ONNX, compiled into an offline model with the **ATC** converter, and cached
under `~/.cache/tensorplay-ascend`.  The cache key covers the graph, the
sample shapes and dtypes, the target SoC and the settings, so a rebuild only
happens when something that could change the binary changed.

```python
import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()

def region(x, w, bias):
    return tp.softmax(tp.relu(x @ w + bias), 1)

f = tp.compile(region, backend="npu")
x = tp.randn(8, 16, device="npu")
w = tp.randn(16, 32, device="npu")
b = tp.randn(32, device="npu")
print(f(x, w, b).device)          # npu
```

Options go through `options=` (or as flat keywords):

| Option | Meaning |
| --- | --- |
| `precision` | `"fp32"` (keep the exported precision, default), `"fp16"` (force half) or `"mix"` (let the converter mix precisions) |
| `soc_version` | SoC the model is built for, for example `"Ascend910B4"`; unset reads it back off the running device |
| `atc` | path to the ATC converter; unset discovers it under the toolkit |
| `cache_dir` | directory for compiled models; `None` disables the disk cache |
| `extra_atc_args` | extra `atc` arguments, appended verbatim |
| `pass_through_build_failures` | raise on a build failure instead of running the region uncompiled |

The Graph Engine, the ATC converter and the AscendCL Python bindings are part
of the CANN toolkit.  Without them the backend is reported as unavailable and
naming it in `tensorplay.compile` explains what to install.  A region the
converter cannot build stays on its interpreter, so a coverage gap never
fails the whole compile.

## Triton compilation (Stax)

`tensorplay.compile(fn, backend="stax")` lowers a captured region to Triton
programs and runs them on the NPU through the Ascend build of Triton; the
Graph Engine and the ATC converter above are not involved.  Pointwise,
broadcast, reduction, softmax and matrix-multiply regions are written as
device kernels, covering low-precision and integer element types, transposed
inputs, dynamic shapes and backward graphs.

```python
f = tp.compile(region, backend="stax", fullgraph=True, strict_native=True)
```

`strict_native=True` asks for a built kernel for every part of the region and
raises when one cannot be produced, rather than letting that part run through
the interpreter.  Without it, a region the compiler does not cover falls back
to the interpreter.  This path needs the Ascend build of Triton installed;
without it the registration is skipped and the Graph Engine stays the compiled
path for the device.

## Streams and memory

Every device has a default stream, created on first use.  Each thread selects
the stream its work is submitted to and starts on the default; operators,
copies and the allocator's reuse all follow the selected stream, so work
handed to a stream stays in program order with it.

```python
s = tp.npu.Stream()
with tp.npu.stream(s):
    y = (x @ w).relu()
s.synchronize()

ready = s.record_event()
tp.npu.default_stream().wait_event(ready)  # only future work waits
```

`Event.record` marks a point on a stream; `Event.wait` (or
`Stream.wait_event`) orders another stream behind it without a host wait;
`Event.query` asks whether the work before the record has finished and
`Event.synchronize` waits for it.  `tp.npu.current_stream()` returns the
calling thread's selected stream as a `Stream` (`int()` gives the raw
`aclrtStream` handle).

The allocator reports itself through `tp.npu.memory_stats(device)`, a flat map
of dotted keys such as `allocated_bytes.all.current` and
`reserved_bytes.small_pool.peak`; `memory_stats_as_nested_dict` returns the
same numbers grouped by metric, pool (`all`, `small_pool`, `large_pool`) and
field (`current`, `peak`, `allocated`, `freed`).  `memory_allocated`,
`memory_reserved`, `max_memory_allocated` and `max_memory_reserved` read the
`all` pool, and `reset_peak_memory_stats` / `reset_accumulated_memory_stats`
reset the corresponding fields.

Requests up to 1 MiB share 2 MiB segments, requests between 1 and 10 MiB share
20 MiB segments, and larger ones get a segment of their own rounded to 2 MiB.
A freed block coalesces with a free neighbour.  Blocks are reused per stream:
a block freed while one stream is current serves that stream again, so the
reuse stays ordered behind the work that read it.  `empty_cache` returns
whole free segments to the driver.

A CPU tensor can be moved to pinned host memory with `t.pin_memory()`;
`t.is_pinned()` reports whether its storage is pinned.  A pinned source or
destination lets `non_blocking=True` queue the copy without the host waiting:
`device_tensor = host.to("npu", non_blocking=True)`.  Any other host memory, or
a non-contiguous source, makes the copy wait, because those bytes may not
outlive the call.  Pinned blocks are cached like device segments, and a block
freed while a stream still copies through it returns to the cache only after
that stream drains; `tp.npu.empty_pinned_cache()` releases the cached blocks.

A tensor handed to work on a second stream must be recorded on that stream
first: `t.record_stream(s)` (or `tp.npu.record_stream(t, s)`).  The allocator
then keeps the block out of the free list until the stream's recorded work has
completed.

Pinned host memory and the automatic record on every data access come from
hooks in the out-of-tree device slot.  A wheel built before those hooks keeps
the older blocking behavior until it is rebuilt.

## Performance

`benchmark/bench_npu_vs_torch.py` in the TensorPlay repository runs this
backend against `torch + torch_npu` on the same card, one framework per
process, identical workloads.  The chart below shows the ratio on an Ascend
910B4 (CANN 8.5.0, median of 50 timed iterations); values below 1.00 mean
TensorPlay is faster:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-ratio-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/benchmark-ratio.png">
    <img src="docs/images/benchmark-ratio.png" alt="tensorplay-npu vs torch_npu benchmark ratio" width="720">
  </picture>
</p>

Representative numbers:

| Case | torch ms | tensorplay ms | tp/torch |
| --- | ---: | ---: | ---: |
| mm 4096 fp32 | 2.135 | 2.102 | 0.98 |
| mm 1024 fp32 | 0.093 | 0.068 | 0.74 |
| add 4096² fp32 | 0.378 | 0.352 | 0.93 |
| relu 4096² fp32 | 0.259 | 0.236 | 0.91 |
| gelu 4096² fp32 | 0.257 | 0.240 | 0.94 |
| exp 4096² fp32 | 0.257 | 0.240 | 0.94 |
| softmax 4096² fp32 | 0.266 | 0.246 | 0.92 |
| bmm 32×512×64×512 fp32 | 0.075 | 0.054 | 0.72 |
| mm 4096 fp16 | 0.621 | 0.589 | 0.95 |
| mlp fwd b256 1024-4096 fp16 | 0.217 | 0.153 | 0.71 |
| mlp train step fp16 | 1.260 | 0.963 | 0.76 |
| h2d 64 MiB | 2.998 | 2.903 | 0.97 |
| d2h 64 MiB | 10.354 | 2.841 | 0.27 |
| mlp train step fp32 | 1.238 | 1.800 | 1.45 |

Elementwise, matrix, reduction and copy operators are at or ahead of
`torch_npu`; device→host copies are about 3.6× faster and the fp16 training
step is about 24% faster.  The fp32 training step is the one case that still
trails.  Full results are reproducible with:

```bash
cd <tensorplay-repo>
python benchmark/bench_npu_vs_torch.py --per-case
```

### CANN-Bench case coverage

The `cann-bench` level-2 sets and `tasks/level3/top_k` — RmsNorm,
CrossEntropyLoss, ArgMax, Cummin, Gather, Gcd, Scatter and TopK — run on the
device.  158 of 160 golden cases agree exactly or within tolerance.  The two
Gcd exceptions are int16/int32 inputs where the benchmark's golden widens to
int64 to avoid overflow, so the result for the original dtype differs from
that reference.  Scatter `amin`/`amax` run on the host; the device has no
corresponding operator and the Gcd timing is not reported because the device
int16 kernel hangs.

## Profiling

```python
from tensorplay.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
    train_step()
print(prof.key_averages().table(sort_by="device_time_total", row_limit=10))
```

Each operation gets its NPU time from an event pair recorded around it on the
device's stream; the elapsed times are read when the profile stops, so the
dispatch path never waits on the device.  Device allocations show up in
`prof.mem_events`, and `profile(use_device="npu")` asks for the same device
timing.  Kernel-level activity records are not collected — the per-operation
event pairs are the device timeline.

## Repository layout

| Path | Role |
| --- | --- |
| `tensorplay_npu/csrc/AscendRuntime.*` | error checking, per-device stream, current device, byte copies |
| `tensorplay_npu/csrc/AscendAllocator.*` | caching allocator over `aclrtMalloc`, memory statistics |
| `tensorplay_npu/csrc/AscendPinnedAllocator.*` | caching allocator over pinned host memory for asynchronous transfers |
| `tensorplay_npu/csrc/AscendHooks.cpp` | device count, synchronization, byte copies, memory info |
| `tensorplay_npu/csrc/AscendTensor.*` | ACL tensor descriptors, dtype and layout rules |
| `tensorplay_npu/csrc/AscendOpApi.*` | operator-library lookup, workspaces, execution |
| `tensorplay_npu/csrc/CopyKernels.cpp` | `empty`, `*_like` factories, `copy_`, `fill_`, `clone` |
| `tensorplay_npu/csrc/BinaryKernels.cpp` | add/sub/mul/div with broadcasting, in-place and scalar forms, the fused multiply-add, clamp with its gradient |
| `tensorplay_npu/csrc/UnaryKernels.cpp` | exp/log/sqrt/..., activations and their backward kernels |
| `tensorplay_npu/csrc/ActivationKernels.cpp` | the parametric activation family, its slope gradient and the shrink/pooling-free activations |
| `tensorplay_npu/csrc/LogicalKernels.cpp` | where, masked_fill, the logical and bitwise operators, isfinite/isclose, all/any |
| `tensorplay_npu/csrc/LossKernels.cpp` | the regression, cross-entropy and CTC losses with their gradients |
| `tensorplay_npu/csrc/FusionKernels.cpp` | the fused add+normalization, add+activation and attention spellings |
| `tensorplay_npu/csrc/AttentionKernels.cpp` | the rotary position embeddings, the fused query/key rotation, the per-head bias-add-and-rescale preprocessing and the scaled dot-product attention with its backward |
| `tensorplay_npu/csrc/ConvPoolKernels.cpp` | convolution (including the deformable form), pooling and embedding in every rank, with their backward kernels |
| `tensorplay_npu/csrc/RandomKernels.cpp` | random draws: uniform, normal, integers, permutations, Bernoulli, exponential, dropout and the like-random creation forms |
| `tensorplay_npu/csrc/ForeachKernels.cpp` | the list operators, each entry dispatched like its plain counterpart |
| `tensorplay_npu/csrc/MatmulKernels.cpp` | `mm`, `addmm`, `bmm`, `matmul`, `linear`, `linalg_solve_triangular`, `linalg_multi_dot`, `grouped_mm`, `linalg_matrix_sqrth` |
| `tensorplay_npu/csrc/SelectKernels.cpp` | `masked_select`, `nonzero`, `bincount`, `unique`, the dimension-wise unique variants, median and kthvalue |
| `tensorplay_npu/csrc/MiscKernels.cpp` | MSE loss, `arange`/`eye`/`linspace`, trapezoid, its running sum and their gradients, box overlap, `cov`/`corrcoef` |
| `tensorplay_npu/csrc/ShapeKernels.cpp` | expand/diagonal/diag/tril, the permutation view, padding, im2col/col2im, the permutation/squeeze/select/slice adjoints |
| `tensorplay_npu/csrc/EinsumKernels.cpp` | `einsum` through the device-agnostic contraction composition |
| `tensorplay_npu/csrc/QuantizeKernels.cpp` | `quantize_per_tensor` and `quantize_per_channel` |
| `tensorplay_npu/csrc/QuantizerKernels.cpp` | the quantizer metadata and the raw-code allocation spellings |
| `tensorplay_npu/csrc/FakeQuantKernels.cpp` | the pseudo-quantization family, its cached mask and backward, and the fused moving-average observer |
| `tensorplay_npu/csrc/AffineQuantKernels.cpp` | block-wise affine quantization in both directions and the float8 scale selection |
| `tensorplay_npu/csrc/AmpKernels.cpp` | the loss-scale update |
| `tensorplay_npu/csrc/SnnKernels.cpp` | the spiking-neuron surrogate gradients and the LIF step and sequence forms |
| `tensorplay_npu/csrc/QuantizedKernels.cpp` | the `quantized_*` family through the real-valued composition |
| `tensorplay_npu/csrc/SpectralKernels.cpp` | `fft_rfft` and `stft` |
| `tensorplay_npu/csrc/RNNKernels.cpp` | `gru` and `lstm` through the device composition |
| `tensorplay_npu/csrc/SparseKernels.cpp` | the sparse family: layout conversion, coalescing, products, reductions, masking and diagonal construction |
| `tensorplay_npu/csrc/VisionKernels.cpp` | `roi_align` |
| `tensorplay_npu/csrc/EmbeddingKernels.cpp` | `embedding_bag` in both spellings |
| `tensorplay_npu/csrc/TpxOps.h` | the device-dispatch entry points the compositions call |
| `tensorplay_npu/csrc/ReduceKernels.cpp` | `sum`, `mean`, softmax/log-softmax with backward, the norms and their dimension-wise gradients |
| `tensorplay_npu/csrc/ForwardKernels.cpp` | forward-mode rules: primal and tangent of the elementwise and matrix products |
| `tensorplay_npu/csrc/NormalizationKernels.cpp` | RMSNorm, LayerNorm and NLLLoss forward/backward |
| `tensorplay_npu/csrc/IndexKernels.cpp` | argmax/argmin, scans, gather/scatter/index_select, sort/topk, searchsorted, repeat_interleave, gcd, lcm |
| `tensorplay_npu/csrc/NPUProfiler.cpp` | profiler device time: an event pair around each operation |
| `tensorplay_npu/csrc/Module.cpp` | C entry points: host fallbacks, memory statistics |
| `tensorplay_npu/compiler/` | graph backend: ONNX down-lowering, the ATC build, a content-addressed model cache, NPU execution |
| `tests/` | kernel-by-kernel comparison against the host |

## Versioning and compatibility

`tensorplay-npu` is versioned independently of TensorPlay (semver, see
`pyproject.toml`).  It targets the out-of-tree device slot TensorPlay
reserves for accelerators, so the two projects move at their own pace:

| Component | Version / branch |
| --- | --- |
| `tensorplay-npu` | `0.1.0` (this repository, `main`) |
| TensorPlay | any release that ships the `PrivateUse1` slot (`pip install tensorplay`) |
| CANN toolkit | `8.5.0` (the version this backend is tested against) |
| Tested card | Ascend 910B4 |

The native sources are compiled against the installed toolkit on first load
and cached under `~/.cache/tensorplay_extensions`, so a `pip install -U
tensorplay-npu` picks up new kernels without rebuilding TensorPlay.

## Development

The test suite compares every kernel against the host and needs an Ascend NPU
with the CANN toolkit:

```bash
pip install -e .[dev]
pre-commit install --hook-type pre-commit --hook-type commit-msg
pytest tests
```

Three tools carry the gates that CI cannot run on a hosted runner:

| Tool | What it answers |
| --- | --- |
| `tools/device_acceptance.sh` | does this tree pass the suite on a card, and with the fused kernels loaded? Writes a report to attach |
| `tools/build_ascendc.sh` | builds `libtp_ascendc.so` for the soc of the card in this machine, then loads it back to check the symbol |
| `tools/check_ascendc_contract.py` | do the `dlopen` names still agree, without needing a device |

`CONTRIBUTING.md` lists the rules and `RELEASE.md` the release steps. How the
out-of-tree slot works is documented in [Adding a device backend] in the
TensorPlay repository.

## License

[Apache License 2.0](LICENSE).

*Huawei and Ascend are trademarks of Huawei Technologies Co., Ltd.  This
project is not affiliated with or endorsed by Huawei.*

[TensorPlay]: https://github.com/bluemoon-o2/TensorPlay
[Adding a device backend]: https://github.com/bluemoon-o2/TensorPlay/blob/main/docs/source/notes/backends.md
