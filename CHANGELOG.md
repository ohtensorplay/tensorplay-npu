# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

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
  native `aclnnIndex`, mixed-dtype `cat`/`stack`, broadcasted `masked_fill`,
  0-D/integer/mixed-dtype binary & clamp ops, on-device `aclnnExpand` /
  `aclnnPermute` in `strided_copy` (unblocking ACLGraph capture), 256-bit
  executor-cache key digest (>3.8 KiB keys), and default workspace-op caching
  on CANN 9.2+.
- **Lazy Triton Registration & Adaptive Zero-Copy ACLGraph (`_stax_npu.py`, `compiler/runtime.py`, `utils/cpp_extension.py`)**:
  zero `triton`/`torch` leaks on `import tensorplay`, Ascend A3 192 KiB UB
  tiling/retry guards, parallel Triton compilation, and liveness-guarded
  zero-copy ACLGraph output aliasing.

### Fixed

- Full AMP mixed-precision (`bf16`/`fp16` input with `fp32` params) and
  non-contiguous support across GroupNorm (with fwd→bwd `(mean, rstd)` cache),
  LayerNorm, RMSNorm, InstanceNorm, and BatchNorm (`NormalizationKernels.cpp`),
  plus fast `conv_grad_bias_fast` and AMP bias alignment (`ConvPoolKernels.cpp`).
- Fixed `tp.full(..., device="npu")` dtype inference when `dtype` is omitted
  (`CopyKernels.cpp`) and fixed `nullptr` tensor-address shift in
  `AscendOpApi` cached-workspace hits.

### Performance

Verified across **Papers 29–32** (17 end-to-end workloads) and the **Mega
ecosystem** (`megaTrain`, `megaInfer`, `megaRL`: 802 unit + 24/24 live A3 NPU +
17/17 zero-coupling tests PASS) on Ascend A3 (`Ascend910_9382`, CANN 9.2.0):
**17/17 eager wins (1.18×–2.14×)**, **13/13 `compile=1` wins (1.07×–3.05×)**,
**0 host fallbacks (`[]`)**, **20–70% lower peak HBM**, and **450× higher FP32
conv precision** than `torch_npu 2.10.0.post7`.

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
(`benchmarks/bench_a3_vs_torch_npu.py`): **24 wins**, 35/38 at parity or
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
