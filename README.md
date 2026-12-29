<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/npu-lockup-white.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/npu-lockup.png">
    <img src="docs/images/npu-lockup.png" alt="Ascend" width="420">
  </picture>
</p>

<h1 align="center">tensorplay-npu</h1>

**Next-generation Huawei Ascend NPU backend for [TensorPlay]** — native
`PrivateUse1` / StableABI v1.0 accelerator support in the
[TensorPlay Mega](https://www.tensorplay.cn/) ecosystem (*Travel light. Reach
the frontier.*), built for **CANN 9.2+** and **Ascend A3 (`Ascend910_9382` /
910C)**, 910B, and 950.

```python
import tensorplay as tp
import tensorplay_npu            # compiles & caches the native extension on first load

x = tp.randn(64, 64, device="npu", dtype=tp.bfloat16)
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

## Highlights (v0.2.0 — Next-Gen A3 / CANN 9.2)

- **Ultra-low-overhead runtime**: lock-free SPSC ring-buffer `AscendOpApi`
  launch queue, pooled inline `AclArgs`, and `thread_local` pre-reserved cache
  keys — beating `torch_npu 2.10.0.post7` on eager dispatch (`1.06×`).
- **Native ACLGraph (`aclmdlRI*`)**: first-class `tp.npu.NPUGraph`,
  `tp.npu.graph(...)`, `tp.npu.MemPool`, and device-agnostic
  `tp.accelerator.Graph()` with capture-aware `AscendOpApi` execution.
- **VMM expandable segments & direct dual-chip HCCS P2P**:
  `TP_NPU_ALLOC_CONF=expandable_segments:True` over CANN VMM
  (`aclrtReserveMemAddress` / `aclrtMallocPhysical` / `aclrtMapMem`), plus
  direct `npu:0 <-> npu:1` HCCS P2P transfers (~171 GB/s, zero CPU bounce).
- **Frontier CANN 9.2 LLM & MoE kernels**:
  - Single-kernel `aclnnFlashAttentionScore` + `aclnnFlashAttentionScoreGrad`
    (causal, GQA, boolean/additive masks, zero-copy BSND, FP16/BF16/FP32) and
    `aclnnFusedInferAttentionScoreV5` decode fast path (**2.50× faster** than
    `torch_npu`).
  - Native `aclnnRotaryPositionEmbedding` (`rotary_embedding` fwd+bwd,
    `fused_rope`, and NeoX `_fused_rope_neox`), `aclnnSwiGlu` / `aclnnSwiGluGrad`,
    `aclnnRmsNorm` (**4.38× faster** than `torch.nn.functional.rms_norm`),
    `aclnnGroupedMatmulV5`, native `PhysicsKernels` (`_physics_slice_aggregate`,
    `_knn_search`, `_fused_ce_*`), single-kernel multi-tensor
    **`aclnnFusedAdamw`** (**9.0× faster**, **1.81× faster than `torch_npu`**),
    and `tp.ops.npu.{add_rms_norm, add_layer_norm, dynamic_quant, quant_matmul}`.
- **Next-gen `backend="npu"` compiler (zero ONNX / ATC / pyACL & zero import leaks)**:
  two-stage **Stax Gen-3 + Triton-Ascend 3.6 + multi-shape ACLGraph** engine
  supporting inference, AOTAutograd training, dynamic shapes, adaptive
  zero-copy output aliasing, and lazy Triton loading (`import tensorplay` leaks
  zero `triton` or `torch` modules) — **1.07×–3.05× faster** than `torch_npu`
  across all frontier end-to-end models in `2.9–10.0 s` compile wall time.
- **Layer 0 Ecosystem Registration (`tensorplay_npu.mega_ops`)**:
  automatically registers all **13 canonical `tensorplay.ops.mega` primitives**
  (`paged_attention`, `varlen_flash_attn`, `rms_norm`, `fused_rope`, `swiglu`,
  `grouped_mm`, `w4a16_mm`, `fp8_mm`, `fused_ce`, `fused_adamw`,
  `deform_conv2d`, `pinned_host_alloc`, `dequantize_nf4`) backed by native
  CANN 9.2 `aclnn*` kernels, registers `ACLGraph` (`NPUGraph`) into
  `tp.accelerator.Graph()`, wires the CANN VMM probe into
  `tensorplay.nn.cache`, and registers `"npu"` into
  `tensorplay.serve.GraphRuntime` (`backend="auto"`).
- **Async stream+event HCCL & native A3 MC2**:
  dedicated per-group communication stream with pooled NPU events
  (`stream_wait_event`, zero device-wide stalls), full collective coverage, and
  fused MC2 `matmul_reduce_scatter`, `all_gather_matmul`, `matmul_all_reduce`.

## Installation

### Requirements

- Huawei Ascend NPU with driver and firmware (`npu-smi info` lists the card;
  verified on Ascend A3 / `Ascend910_9382` 2×64 GB HBM).
- **CANN toolkit 9.2.0+** (auto-detected from `ASCEND_TOOLKIT_HOME`,
  `ASCEND_HOME_PATH`, `/usr/local/Ascend/ascend-toolkit/latest`, or
  `/usr/local/Ascend/cann`).
- TensorPlay (`pip install tensorplay`).
- Optional: `triton` + `triton-ascend` 3.6+ for Triton kernel fusion in
  `tp.compile(..., backend="npu")` and `backend="stax"`.

### Environment variables

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Optional: enable CANN VMM expandable segments allocator
export TP_NPU_ALLOC_CONF=expandable_segments:True
```

### Install & verify

```bash
git clone https://github.com/ohtensorplay/tensorplay-npu.git
cd tensorplay-npu
pip install -e .
```

```python
import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()
a = tp.randn(64, 64, dtype=tp.bfloat16, device="npu")
print((a @ a).relu().sum().cpu().item(), tp.npu.get_device_name(0))
```

## Quick start: ACLGraph, Compiler & Distributed

### Native ACLGraph (`NPUGraph` & `tp.accelerator.Graph`)

```python
import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()
static_x = tp.randn(64, 512, dtype=tp.bfloat16, device="npu")
w = tp.randn(512, 512, dtype=tp.bfloat16, device="npu")

s = tp.npu.Stream()
with tp.npu.stream(s):
    _ = (static_x @ w).silu()
s.synchronize()

g = tp.npu.NPUGraph()          # also works via tp.accelerator.Graph()
with tp.npu.graph(g, stream=s):
    static_y = (static_x @ w).silu()

static_x.copy_(tp.randn(64, 512, dtype=tp.bfloat16, device="npu"))
g.replay()
tp.npu.synchronize()
```

### Next-gen compiler (`backend="npu"` & `backend="stax"`)

`tensorplay.compile(fn, backend="npu")` combines **Stax Gen-3 + Triton-Ascend
3.6** kernel fusion with a **multi-shape ACLGraph cache** sharing a `MemPool`
(no ONNX export, no ATC subprocesses, no `pyACL`):

```python
def block(x, w1, w2):
    return (tp.nn.functional.relu(x @ w1) @ w2) + x

compiled = tp.compile(block, backend="npu", mode="reduce-overhead")
out = compiled(x, w1, w2)
```

| Mode | Stage 1 (Stax + Triton-Ascend) | Stage 2 (ACLGraph) | Use case |
| --- | --- | --- | --- |
| `"default"` | On | On | Balanced fusion + graph capture |
| `"reduce-overhead"` | On | On | Lowest steady-state replay latency |
| `"max-autotune"` | On + autotune | On | Peak kernel throughput |
| `"max-autotune-no-aclgraph"` | On + autotune | Off | Dynamic control flow / no graph capture |
| `"eager-graph"` | Off (native `aclnn`) | On | Works even without Triton-Ascend |

### Frontier CANN 9.2 ops (`tp.ops.npu.*`) & 2-chip HCCL / MC2

```python
import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay_npu import distributed as npu_dist

# Fused CANN 9.2 ops (zero host fallbacks)
y, rstd, residual = tp.ops.npu.add_rms_norm(x, res, gamma, 1e-6)
q_x, x_scale = tp.ops.npu.dynamic_quant(x)
out = tp.ops.npu.quant_matmul(q_x, w_int8, w_scale, x_scale)

# Async stream+event HCCL overlap & native A3 MC2
dist.init_process_group("hccl")
work = dist.all_reduce(grad, async_op=True)
# ... overlapped compute on default stream ...
work.wait()

tp_out = npu_dist.matmul_reduce_scatter(x_shard, w_shard)
ag_out, gathered = npu_dist.all_gather_matmul(x_shard, w_shard)
```

## Streams, VMM allocator, P2P & profiling

- **Streams & Events**: `tp.npu.Stream`, `tp.npu.stream(s)`, `tp.npu.Event`,
  `t.record_stream(s)`, `tp.npu.is_current_stream_capturing()`.
- **VMM & Memory Pools**: enable expandable virtual-memory segments via
  `TP_NPU_ALLOC_CONF=expandable_segments:True`; inspect via
  `tp.npu.memory_stats()`, `memory_allocated()`, `memory_reserved()`,
  `mem_get_info()`; isolate graph allocations with `tp.npu.MemPool()` /
  `tp.npu.use_mem_pool()`.
- **Pinned Host & Dual-Chip P2P**: `t.pin_memory()` + `non_blocking=True` for
  async H2D/D2H; direct `npu:0 <-> npu:1` HCCS P2P via `t.to("npu:1")` /
  `dst.copy_(src)` (`tp.npu.can_device_access_peer(0, 1)`).
- **Host fallback counter**: `tensorplay_npu.set_host_call_counting()` and
  `tensorplay_npu.host_call_counts()` audit any op falling back to CPU.
- **Custom Ascend C ops**: `tensorplay_npu.library` (`@library.custom_op`,
  `triton_op`), `tensorplay_npu.utils.cpp_extension` (`load`, `load_inline`,
  `AscendExtension`, live A3 SoC auto-detection), and
  `tensorplay_npu.load_custom_ops("libcust_ops.so")`.

## Performance (Ascend A3 vs `torch_npu 2.10.0.post7`)

Measured on **Ascend A3 (`Ascend910_9382`, 2×64 GB HBM, CANN 9.2.0)** in
separate processes (`taskset -c 0-15 python benchmarks/bench_a3_vs_torch_npu.py --iters 30`),
**38 paired workloads — 24 wins, 35/38 matching or faster, 0 errors, 1.168×
geometric mean speedup** (`Speedup = torch_npu / tensorplay-npu`):

| Category | Workload | `torch_npu` (ms) | `tensorplay-npu` (ms) | Speedup |
| --- | --- | ---: | ---: | ---: |
| Eager Dispatch | `1000x add 16x16 fp32 (ms/1000)` | 11.066 | **10.442** | **1.06×** |
| Elementwise | `add 4096² fp32` | 0.0532 | **0.0487** | **1.09×** |
| Matmul | `mm 4096 bf16` / `bmm 32×512×64×512 bf16` | 0.426 / 0.0126 | **0.426 / 0.0117** | **1.00× / 1.07×** |
| LLM Kernels | `rmsnorm 4096×4096 bf16` | 0.2610 | **0.0596** | **4.38×** |
| LLM Kernels | `rope neox B2 S2048 H32 D128 bf16` | 0.0518 | 0.0519 | 1.00× |
| FlashAttention | `sdpa fwd B4 H32 S1024 D128 causal bf16` | 0.3822 | **0.3380** | **1.13×** |
| FlashAttention | `sdpa fwd+bwd B4 H32 S1024 D128 causal bf16` | 1.7739 | **1.7138** | **1.04×** |
| FlashAttention | `sdpa gqa fwd B4 Hq32 Hkv8 S1024 D128 bf16` | 0.3798 | **0.3338** | **1.14×** |
| FlashAttention | `sdpa decode GQA B4 Hq32 Hkv8 S2048 D128 bf16` | 0.1267 | **0.0507** | **2.50×** |
| MLP Training | `mlp train step b256 1024-4096 fp16` | 0.7764 | **0.3507** | **2.21×** |
| MLP Training | `mlp train step b256 1024-4096 fp32` | 0.7841 | **0.3671** | **2.14×** |
| Transformer | `transformer layer fwd+bwd B4 S512 D2048 bf16` | 3.9456 | **3.6533** | **1.08×** |
| ACLGraph | `graph replay 3x MLP block 64x512 bf16` | 0.0759 | **0.0749** | **1.01×** |
| Compiler | `compile mlp block 256x1024 bf16` | 0.2012 | **0.0992** | **2.03×** |
| Compiler | `compile chain50 256x256 bf16 (Stax+ACLGraph)` | 0.2028 | **0.0874** | **2.32×** |
| Memory / P2P | `d2d intra 64MiB` / `p2p 0->1 64MiB` | 0.0288 / 0.3615 | **0.0286** / 0.3653 | **1.01×** / 0.99× |
| HCCL 2-Chip | `hccl 2-chip all_reduce 64MiB bf16` | 0.6090 | **0.6060** | **1.00×** |

### End-to-End Frontier Models & Mega Ecosystem (Ascend A3)

Across **Papers 29–32** (Video-DiT + 3D Causal VAE, DreamerV3, E(3) EGNN,
MeshGraphNets DiffSim, Physics Operator, Embodied Pi0 Flow-VLA, Diffusion
Policy/ACT, CUA Grounding, RUA Multi-Sensor Agent) and the **Mega ecosystem**
(`megaTrain`, `megaInfer`, `megaRL` — **802 unit + 24/24 live A3 NPU + 17/17
zero-coupling tests PASS**):

- **17/17 (100%) Eager Clean Sweep**: **1.18×–2.14× faster** than `torch_npu 2.10.0.post7` with **`0` host fallbacks** across every model and **20–70% lower peak HBM**.
- **13/13 (100%) `compile=1` Clean Sweep**: **1.07×–3.05× faster** than `torch_npu` (`2.9–10.0 s` total wall time vs `torch.compile` timeouts/UB-overflow crashes).
- **Strict FP32 accuracy**: `conv2d fp32` max error vs CPU is **`1.53e-5`** (`KEEP_DTYPE=0`) vs `torch_npu`'s default HF32 **`6.88e-3`** (**450× more accurate**).

| Frontier Workload | `torch_npu` (ms) | `tp-npu` eager (ms) | `tp-npu` `compile=1` (ms) | Peak Speedup | Peak HBM (tp / ref) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Video-DiT + 3D VAE** (`fp32` / `bf16`) | 36.48 / 44.78 | **23.79 / 29.72** | **19.92 / 21.78** | **1.83× / 2.06×** | **100.3 / 121.6 MB** |
| **DreamerV3 World Model** (`fp32` / `bf16`) | 44.20 / 52.72 | **37.59 / 44.83** | **41.19** / — | **1.18× / 1.18×** | **18.9 / 34.3 MB** |
| **E(3) EGNN Force Field** (`fp32`) | 38.96 | **18.22** | **20.17** | **2.14×** | **139.9 / 150.1 MB** |
| **MeshGraphNets DiffSim** (`fp32` / `bf16`) | 75.08 / 85.13 | **51.34 / 48.69** | **34.75** / — | **2.16× / 1.75×** | 229.1 / 181.2 MB |
| **Physics Operator** (`fp32` / `bf16`) | 15.63 / 18.53 | **9.09 / 11.10** | **5.21** / — | **3.00× / 1.67×** | **31.9 / 47.6 MB** |
| **Embodied Pi0 Flow-VLA** (`fp32` / `bf16`) | 19.76 / 21.18 | **12.95 / 14.75** | **7.85 / 9.19** | **2.52× / 2.30×** | **73.6 / 92.0 MB** |
| **Diffusion Policy / ACT** (`fp32` / `bf16`) | 23.58 / 31.19 | **14.72 / 18.66** | **21.20** / — | **1.60× / 1.67×** | **30.8 / 48.6 MB** |
| **CUA Grounding Agent** (`fp32` / `bf16`) | 13.45 / 14.92 | **8.06 / 9.12** | **6.93 / 7.69** | **1.94× / 1.94×** | **95.2 / 132.1 MB** |
| **RUA Multi-Sensor Agent** (`fp32` / `bf16`) | 25.25 / 30.78 | **17.01 / 21.77** | **8.28 / 10.94** | **3.05× / 2.82×** | **17.9 / 35.4 MB** |

Full 38-workload operator table and all 17 frontier model rows live in [docs/bench.md](docs/bench.md).

## Repository layout

| Path | Role |
| --- | --- |
| `tensorplay_npu/csrc/AscendRuntime.*` | ACL runtime, per-device streams/events, direct HCCS P2P, THP-aligned H2D/D2H |
| `tensorplay_npu/csrc/AscendAllocator.*` | Caching allocator, CANN VMM expandable segments, `MemPool` isolation |
| `tensorplay_npu/csrc/AscendPinnedAllocator.*` | Pinned host memory pool for async H2D/D2H |
| `tensorplay_npu/csrc/AscendGraph.*` | Native CANN 9.2 ACLGraph (`aclmdlRI*`) capture, replay, and debug dump |
| `tensorplay_npu/csrc/AscendOpApi.*` | Lock-free SPSC `TaskQueue`, inline `AclArgs`, capture-aware `aclnn` dispatch |
| `tensorplay_npu/csrc/AscendHooks.cpp`, `Module.cpp` | StableABI v1.0 hooks & C ABI exports (incl. Triton-Ascend allocator bridge) |
| `tensorplay_npu/csrc/FusionKernels.cpp`, `AttentionKernels.cpp` | FlashAttention fwd+bwd, FIA V5 decode, RoPE/NeoX, SwiGLU, AddRMSNorm/AddLayerNorm |
| `tensorplay_npu/csrc/QuantFusedKernels.cpp` | CANN 9.2 `DynamicQuantV2`, `QuantMatmulV5`, and MC2 collectives |
| `tensorplay_npu/csrc/Hccl.cpp`, `tensorplay_npu/distributed.py` | Async stream+event HCCL process group, MC2 wrappers, `tp.ops.npu.*` ops |
| `tensorplay_npu/csrc/*Kernels.cpp` | Native `aclnn` kernels (matmul/grouped_mm, norm, conv/pool, reduce, loss, sparse, spectral, quant, etc.) |
| `tensorplay_npu/mega_ops.py` | Layer 0 registration for all 13 `tensorplay.ops.mega` ops, `ACLGraph` (`tp.accelerator.Graph`), CANN VMM probe, and `tensorplay.serve.GraphRuntime` `"npu"` auto-backend |
| `tensorplay_npu/_stax_npu.py`, `tensorplay_npu/compiler/` | Stax Gen-3 + Triton-Ascend 3.6 + multi-shape ACLGraph compiler backend |
| `tensorplay_npu/utils/cpp_extension.py` | AscendC `.asc`/`.cpp` JIT & AOT builder (`ccache`, `lld`, Clang PCH, live SoC auto-detect) |
| `tests/` | Next-gen A3 test suite (`test_aclgraph.py`, `test_vmm_and_p2p.py`, `test_frontier_kernels.py`, `test_hccl_a3.py`, `test_compiler_next.py`, `test_mega_ops.py`, and operator verification suite) |
| `benchmarks/bench_a3_vs_torch_npu.py` | Separate-process head-to-head Ascend A3 benchmark vs `torch_npu` |

## Versioning and compatibility

| Component | Version / branch |
| --- | --- |
| `tensorplay-npu` | `0.2.0` (this repository, `main`) |
| TensorPlay | StableABI v1.0 / `PrivateUse1` (`pip install tensorplay`) |
| CANN toolkit | `9.2.0` (auto-detected; supports 9.x) |
| Tested hardware | Ascend A3 / 910C (`Ascend910_9382`, 2×64 GB HBM), Ascend 910B |
| Optional Triton | `triton 3.6.0` + `triton-ascend 3.6.0` |

## Development

```bash
pip install -e .[dev]
ruff check tensorplay_npu tools benchmarks
python tools/check_ascendc_contract.py
python tools/check_release.py
pytest tests/test_aclgraph.py tests/test_vmm_and_p2p.py tests/test_frontier_kernels.py tests/test_hccl_a3.py tests/test_compiler_next.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [RELEASE.md](RELEASE.md).

## License

[Apache License 2.0](LICENSE).

*Huawei and Ascend are trademarks of Huawei Technologies Co., Ltd. This
project is not affiliated with or endorsed by Huawei.*

[TensorPlay]: https://github.com/bluemoon-o2/TensorPlay
