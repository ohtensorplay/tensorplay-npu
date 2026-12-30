# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **2×64 GB A3 27B Runtime, VMM & Multi-Thread Dispatch (`AscendAllocator.h/.cpp`, `AscendOpApi.h/.cpp`, `AscendRuntime.h/.cpp`, `CopyKernels.cpp`)**:
  `8 GiB` VMM large virtual reserve with interior chunk unmap/remap,
  `ForceDeviceGuard`, `DeferredReady` lifetime protection, per-device
  `empty_cache_device(index)` OOM recovery, clearable workspaces reclaiming
  `-4.74 GB/chip`, auto-detected multi-thread safe `run_atomic_mt` dispatch
  eliminating CANN 9.2 `OpExecCache` concurrent races, and true-async per-pair
  `P2PRelay` with `dst_ready_ev` ordering (**202.8 GB/s** dual-chip HCCS P2P).
- **Native Gated DeltaNet (GDN), Triton-Ascend 3.6 Fused GDN & `ACLGraphStaticBlock` Decode (`QuantFusedKernels.cpp`, `FusionKernels.cpp`, `compiler/triton_gdn.py`, `compiler/runtime.py`, `_stax_npu.py`, `mega_ops.py`)**:
  native C++ Masked Block Schur inverse + chunk-major GDN scan (**2.90× faster**,
  `-490 MB/layer`), 4 Triton-Ascend 3.6 fused GDN kernels with zero-torch
  specialize and unconditional multi-thread `_NpuDeviceGuard`, single-buffer
  in-place `fused_ce_fwd_npu` / `fused_ce_bwd_inplace_npu`, and state-persistent
  zero-copy `ACLGraphStaticBlock` auto-wired for eval GDN decode (**2.52×** at
  `B=1`, `0.00e+00` error).
- **Layer 0 `tensorplay.ops.mega` CANN 9.2 Native Primitives (`mega_ops.py`, `QuantFusedKernels.cpp`, `distributed.py`)**:
  native `tp_npu_paged_attention_fia_v5` (`aclnnFusedInferAttentionScoreV5`
  paged decode, **4.66× faster** than reference stack), `tp_npu_varlen_flash_attn`
  (`aclnnFlashAttentionVarLenScore` in `TND` layout), `tp_npu_cross_entropy_loss`
  (`aclnnCrossEntropyLoss`), native `aclnnQuantMatmulV5` (`int8` / `float8_e4m3fn`
  / `float8_e5m2`), zero-host-copy NF4 dequantization, direct headless
  `deform_conv2d`, and Ascend pinned-host `pinned_host_alloc`.
- **Native FP8, Rank>8, Integral/Bool Reduction, Shift, DivMod & Random Kernels (`AscendOpApi.cpp`, `CopyKernels.cpp`, `BinaryKernels.cpp`, `RandomKernels.cpp`, `ReduceKernels.cpp`, `MiscKernels.cpp`)**:
  mapped `ACL_FLOAT8_E5M2` / `ACL_FLOAT8_E4M3FN` with cached device LUT casts,
  rank>8 contiguous collapse + capture-safe `aclrtMemsetAsync` zero-fill,
  native `aclnnRightShift`/`aclnnLeftShift` scalar shifts, integral
  `aclnnDivMods`/`aclnnFloorDivides`, integral/bool `aclnnReduceSum`, native
  integral `randint`, and capture-safe `_assert_async` / `_assert_async.msg`.
- **`GraphRuntime` Conv+BN Folding & Single-Pass ACLGraph Replay (`compiler/backend.py`, `compiler/runtime.py`, `compiler/settings.py`, `_stax_npu.py`)**:
  non-mutating inference `conv{1,2,3}d + batch_norm` folding, dead-placeholder
  pruning, single-pass `replay_fast()` validation, and native `ACLGraph`
  fast-path for `tp.serve.GraphRuntime(backend="auto")` (**1.30×–3.14×** speedup
  on ResNet/Swin/ViT/Conv3dVisionTower with `0` host fallbacks).
- **Single-Kernel Multi-Tensor `aclnnFusedAdamw` & Optimizer Hooks (`FusionKernels.cpp`, `__init__.py`)**:
  native `_fused_adamw_` / `_fused_adam_` (with `kChunk=128`, 2-D `[1, numel]`
  view, `numel == 1` split for 100% CANN executor cache hits, and automatic NPU
  foreach/fused/capturable registration) — 184-param `AdamW.step()` sped up
  **9.0×** (`27.68 ms → 3.08 ms`, **1.81× faster** than `torch_npu`).
- **Native NPU `PhysicsKernels` (`FusionKernels.cpp`)**: native Cube/Vector
  implementations for `_physics_slice_aggregate`,
  `_physics_slice_aggregate_backward`, `_knn_search`, `_fused_ce_fwd`, and
  `_fused_ce_bwd_inplace` with zero CPU fallbacks.
- **Zero-Host-Fallback Runtime & On-Device `strided_copy` (`IndexKernels.cpp`, `ShapeKernels.cpp`, `LogicalKernels.cpp`, `BinaryKernels.cpp`, `AscendTensor.cpp`, `AscendOpApi.h`)**:
  native `aclnnIndex`, mixed-dtype `cat`/`stack` (including 0-D scalar `stack`
  used by `clip_grad_norm_`), broadcasted `masked_fill`, 0-D/integer/mixed-dtype
  binary & clamp ops, on-device `aclnnExpand` / `aclnnPermute` in `strided_copy`
  (unblocking ACLGraph capture), 256-bit executor-cache key digest (>3.8 KiB
  keys), and default workspace-op caching on CANN 9.2+.
- **Lazy Triton Registration & Adaptive Zero-Copy ACLGraph (`_stax_npu.py`, `compiler/runtime.py`, `utils/cpp_extension.py`)**:
  zero `triton`/`torch` leaks on `import tensorplay`, Ascend A3 192 KiB UB
  tiling/retry guards, parallel Triton compilation, and liveness-guarded
  zero-copy ACLGraph output aliasing.

### Fixed

- Added compatibility fallbacks for TensorPlay nightlies that predate the
  SwiftGMM tiling cache, chunked linear cross-entropy, or NPU serialization
  regex (`mega_ops.py`, `tests/test_npu_maturity_runtime.py`), and cleared
  Ruff lint violations across the runtime, distributed, and compiler modules.
- Fixed `aclnnRmsNormGrad` (`NormalizationKernels.cpp`) to always allocate
  `dgammaOut` / `rstd` in `Float32` per CANN 9.2 OpDef and registered `"npu"` in
  `tp.nn.functional._FUSED_RMS_NORM_DEVICES` (**3.71× faster** across 256
  RMSNorms/step on 64-layer 27B; Full-Attn layer **1.57× faster**).
- Fixed `aclnnForeachNorm` (`ForeachKernels.cpp`) to pass `ord` scalar as
  `Float32` per CANN 9.2 OpDef, enabling BF16/FP16 `clip_grad_norm_`.
- Fixed BF16/FP16 `max_pool2d_with_indices_backward` / `max_pool3d_with_indices_backward`
  via on-device Float32 upcast, arbitrary-rank (`3-D`/`4-D`+) `embedding`
  lookup & backward, and `deform_conv2d` CANN 9.2 parameter packing
  (`ConvPoolKernels.cpp`).
- Fixed `tp.utils.checkpoint` losing `"npu"` autocast state during backward
  replay (`__init__.py`) and unwrapped `tp.accelerator.Graph` inside
  `tp.npu.graph(...)` (`runtime.py`).
- Full AMP mixed-precision (`bf16`/`fp16` input with `fp32` params) and
  non-contiguous support across GroupNorm (with fwd→bwd `(mean, rstd)` cache),
  LayerNorm, RMSNorm, InstanceNorm, and BatchNorm (`NormalizationKernels.cpp`),
  plus fast `conv_grad_bias_fast` and AMP bias alignment (`ConvPoolKernels.cpp`).
- Fixed `tp.full(..., device="npu")` dtype inference when `dtype` is omitted
  (`CopyKernels.cpp`) and fixed `nullptr` tensor-address shift in
  `AscendOpApi` cached-workspace hits.

### Performance

Verified on physical dual-chip **Ascend A3 (`Ascend910_9382`, CANN 9.2.0)** with
cryptographically sealed `tp_observability` `evidence.lock.json`
(`host_fallbacks == []`, `geo_mean = 0.108 ms`):
- **Layer 0 `ops.mega` (BF16)**: **1.08×–4.66× faster** than reference Ascend
  stack (`rms_norm 1.17×`, `swiglu 1.11×`, `fused_rope 2.69×`,
  `paged_attention 4.66×`, `grouped_mm 1.32×`, `fused_ce 1.08×`,
  `fused_adamw 4.11×`), `max_abs_diff = 0.000e+00` (`1.49e-8` AdamW), `0` host
  fallbacks.
- **3-Mega + `GraphRuntime` Bring-Up**: **13/13 PASS**, `GraphRuntime`
  ACLGraph **1.30×–3.14×** (`vit_b_16 3.14×`, `Conv3dVisionTower 2.33×`,
  `swin_t 2.01×`, `resnet18 bf16 1.49×`), dual-chip HCCS P2P **`182.8 GB/s`**.
- **Papers 29–36 (39 end-to-end workloads)**: **0 training host fallbacks**,
  Papers 29–32 **17/17 eager wins (1.18×–2.14×)** & **13/13 `compile=1` wins
  (1.07×–3.05×)**; Papers 33–36 **22/22 PASS** with **`compile=1` speedups of
  1.49×–3.45×** (`gradaccum_ckpt fp16 3.45×`, `hybrid_dora bf16 3.06×`,
  `qlora fp32 2.75×`, `dllm bf16 2.65×`, `omni bf16 2.26×`), **20–72% lower peak
  HBM**.
- **Real 64-Layer 27.11B (`Qwen3.6-27B`) 2×64 GB A3 6-Section Saturation (`zero_torch=True`, `host_call_counts()==[]`)**:
  physical roofline **`677.21 TFLOPS`** (`1.000×` vs `torch_npu`), **`2,511.6 GB/s`**
  HBM copy, **`202.8 GB/s`** HCCS P2P; Stage-1 SFT 1F1B **`1,135.5 tok/s`**
  (`MFU(6N)=27.35%`, `1.318×`, `100%` peak AICore, `660.1 W` peak power); Stage-2
  APO-zero **`1.06 pairs/s`** (`1.536×`, finite loss); Stage-3 GSPO **`2.14 seq/s`
  (`1,093.1 tok/s`, `2.038×`, `113.46 / 128 GB` = 88.6% HBM)**; Batched KV-Cache
  decode with `ACLGraphStaticBlock` **`12.6 → 81.7 → 144.0 → 188.6 tok/s`**
  (`B=1,8,16,24`, **2.52×** at `B=1`).

## [0.2.0] - 2026-12-28

Next-generation Ascend A3 (`Ascend910_9382`) and CANN 9.2.0 release: purges
legacy ONNX/ATC and pre-StableABI baggage, adds native ACLGraph, VMM expandable
segments, direct dual-chip HCCS P2P, frontier CANN 9.2 LLM kernels, async
stream+event HCCL + MC2 collectives, and the Stax Gen-3 + Triton-Ascend 3.6 +
ACLGraph hybrid compiler.

### Added

- **Native ACLGraph (`AscendGraph.h/.cpp`, `tp.npu.NPUGraph`)**: CANN 9.2
  `aclmdlRI*` capture/replay, `tp.npu.graph(...)` context manager,
  `tp.npu.MemPool`, `tp.npu.use_mem_pool`, `tp.npu.graph_pool_handle`,
  `tp.npu.is_current_stream_capturing`, `debug_dump` JSON export, and full
  `tp.accelerator.Graph` interop (`Graph = NPUGraph`).
- **Next-Gen VMM Allocator & Direct Dual-Chip HCCS P2P**:
  `TP_NPU_ALLOC_CONF=expandable_segments:True` backed by CANN VMM
  (`aclrtReserveMemAddress` / `aclrtMallocPhysical` / `aclrtMapMem`), refcounted
  graph-private `MemPool` isolation, direct `caching_allocator_alloc`/`delete`
  C ABI (`tp_npu_raw_alloc`/`tp_npu_raw_delete`/`tp_npu_flush_launches`), and
  direct dual-chip P2P (`can_device_access_peer`, `copy_between_devices`) across
  both `AscendHooks` and `CopyKernels`.
- **Frontier CANN 9.2 LLM & MoE Kernels (`QuantFusedKernels.cpp`, `FusionKernels.cpp`, `AttentionKernels.cpp`, `MatmulKernels.cpp`)**:
  - `aclnnFlashAttentionScore` + `aclnnFlashAttentionScoreGrad` (causal, GQA,
    boolean/additive masks, zero-copy BSND, FP16/BF16/FP32) and
    `aclnnFusedInferAttentionScoreV5` decode fast path.
  - Native `aclnnRotaryPositionEmbedding` for `rotary_embedding` (fwd+bwd),
    `fused_rope`, and NeoX half-split `_fused_rope_neox` / `_fused_rope_neox_backward`.
  - Single-kernel `aclnnSwiGlu` / `aclnnSwiGluGrad`, `aclnnGroupedMatmulV5`,
    native `linear_backward`, and `tp.ops.npu.{add_rms_norm,add_layer_norm,dynamic_quant,quant_matmul}`.
- **Async Stream+Event HCCL & Native A3 MC2 (`Hccl.cpp`, `distributed.py`)**:
  dedicated per-group communication stream with pooled NPU events
  (`stream_wait_event` in `_HcclWork.wait()` — zero device-wide stalls),
  `all_gather_into_tensor`, `reduce_scatter_tensor`, `all_to_all_single`
  (equal and unequal splits), `barrier`, and MC2 `matmul_reduce_scatter`,
  `all_gather_matmul`, `matmul_all_reduce`.
- **Next-Gen Hybrid Compiler (`tensorplay_npu/compiler/`, `_stax_npu.py`)**:
  Stax Gen-3 + Triton-Ascend 3.6 async launch (`TRITON_ENABLE_TASKQUEUE=1`,
  zero `torch` imports) + multi-shape `ACLGraphManager` (`default`,
  `reduce-overhead`, `max-autotune`, `max-autotune-no-aclgraph`, `eager-graph`).
- **Build & Iteration Acceleration (`_build.py`, `utils/cpp_extension.py`, `tools/`)**:
  up to 128-way parallel compilation, `ccache`, `-pipe`, `lld`/`mold`/`gold`
  fast linking, Clang lazy AST PCH auto-selection, `TP_NPU_FAST_BUILD=1`, live
  SoC auto-detection (`resolve_npu_arch`), and A3 benchmark/test suites
  (`benchmarks/bench_a3_vs_torch_npu.py`, `tests/test_aclgraph.py`,
  `tests/test_vmm_and_p2p.py`, `tests/test_frontier_kernels.py`,
  `tests/test_hccl_a3.py`, `tests/test_compiler_next.py`).

### Changed

- Upgraded `AscendOpApi` to a lock-free SPSC ring-buffer `TaskQueue` with inline
  small-buffer storage, pooled inline `AclArgs`, `thread_local` pre-reserved
  cache keys, and capture-aware direct execution.
- Auto-detect CANN root cleanly (`ASCEND_TOOLKIT_HOME`, `ASCEND_HOME_PATH`,
  `/usr/local/Ascend/ascend-toolkit/latest`, `/usr/local/Ascend/cann`) and target
  StableABI v1.0 cleanly.
- Intra-device contiguous D2D copies >= 1 MiB use AI Core `aclnnInplaceCopy`
  (~1 TB/s HBM); large H2D/D2H transfers use 2 MiB THP-aligned interior + pinned
  edge staging + `malloc_trim(0)` in `empty_cache()`.

### Removed

- Purged legacy ONNX + ATC offline graph compiler (`tensorplay_npu/compiler/_acl.py`,
  `tests/test_ascend_graph.py`), pre-StableABI dead `#else` branches, hardcoded
  `cann-8.5.0` defaults, and stale 910B4/CANN 8.5 benchmark dumps (`docs/bench/`,
  `opdev/`, `tp_custom_smoke.py`).

### Fixed

- Fixed copy-paste fallback bug in `add_rms_norm_kernel` and
  `add_layer_norm_kernel` (previously fell back to `add_relu`) and fixed
  `rstd`/`mean`/`x_out` shapes and `additional_out` flag.
- Fixed GC / interpreter-exit `EE1017` stream-destruction ordering between
  `Stream`, `AscendAllocator`, `AscendPinnedAllocator`, and `ACLGraphManager`.
- Fixed `record_stream` passing explicit stream handles to `AscendAllocator`.

### Performance

Verified on Ascend A3 (`Ascend910_9382`, 2×64 GB HBM, CANN 9.2.0) vs
`torch_npu 2.10.0.post7` across 38 paired workloads
(`benchmarks/bench_a3_vs_torch_npu.py`): **24 wins**, 35/38 matching or
faster, **0 errors**, **1.168× geometric mean speedup** (RMSNorm 4.38×, SDPA
decode GQA 2.50×, Stax+ACLGraph compiler 2.03–2.32×, MLP train fp16/fp32
2.21×/2.14×, FlashAttention fwd/fwd+bwd/GQA 1.04–1.14×, Transformer fwd+bwd
1.08×).

## [0.1.0] - 2025-11-30

### Added

- Initial out-of-tree `PrivateUse1` Ascend NPU backend with caching allocators,
  single-operator `aclnn` kernels, profiler events, and host fallback.

[Unreleased]: https://github.com/ohtensorplay/tensorplay-npu/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/ohtensorplay/tensorplay-npu/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ohtensorplay/tensorplay-npu/releases/tag/v0.1.0
