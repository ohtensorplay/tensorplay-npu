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
- **VMM expandable segments, multi-thread dispatch & direct dual-chip HCCS P2P**:
  `TP_NPU_ALLOC_CONF=expandable_segments:True` over CANN VMM (`8 GiB` large
  virtual ranges, interior unmap/remap, per-device OOM reclaim), multi-thread
  host dispatch (`run_atomic_mt` + clearable workspaces reclaiming `4.74 GB/chip`),
  and true-async per-pair `P2PRelay` direct `npu:0 <-> npu:1` HCCS P2P transfers
  (**202.8 GB/s**, zero CPU bounce).
- **Frontier CANN 9.2 LLM, Gated DeltaNet (GDN) & MoE kernels**:
  - Single-kernel `aclnnFlashAttentionScore` + `aclnnFlashAttentionScoreGrad`
    (causal, GQA, boolean/additive masks, zero-copy BSND, FP16/BF16/FP32) and
    `aclnnFusedInferAttentionScoreV5` decode fast path (**2.50× faster** than
    `torch_npu`).
  - Native C++ Masked Block Schur inverse + chunk-major GDN scan (**2.90× faster**,
    `-490 MB/layer`), 4 Triton-Ascend 3.6 fused GDN kernels (zero-torch specialize,
    multi-thread device-guard safe), in-place single-buffer fused chunked CE
    (`aclnnCrossEntropyLoss` / `_fused_ce_*`), native `aclnnRmsNorm` +
    `aclnnRmsNormGrad` (**3.71× faster** across 256 norms/step; **4.38×** single-op),
    `aclnnRotaryPositionEmbedding` (incl. NeoX `_fused_rope_neox`),
    `aclnnSwiGlu`/`Grad`, `aclnnGroupedMatmulV5`, native `PhysicsKernels`,
    single-kernel multi-tensor **`aclnnFusedAdamw`** (**9.0× faster**, **1.81×
    faster than `torch_npu`**), and `tp.ops.npu.{add_rms_norm, add_layer_norm,
    dynamic_quant, quant_matmul}`.
- **Next-gen `backend="npu"` compiler & `ACLGraphStaticBlock` decode (zero ONNX / ATC / pyACL & zero import leaks)**:
  two-stage **Stax Gen-3 + Triton-Ascend 3.6 + multi-shape ACLGraph** engine
  supporting inference, AOTAutograd training, dynamic shapes, adaptive
  zero-copy output aliasing, state-persistent `ACLGraphStaticBlock` batched
  decode (`2.52×` faster at `B=1`, `0.00e+00` error on 64-layer 27B), and lazy
  Triton loading (`import tensorplay` leaks zero `triton` or `torch` modules) —
  **1.07×–3.05× faster** than `torch_npu` across all frontier end-to-end models
  in `2.9–10.0 s` compile wall time.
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

### Layer 0 `ops.mega` Bring-Up, `GraphRuntime` & Frontier Models (Ascend A3)

Verified on physical **Ascend A3 (`Ascend910_9382`, 2×64 GB HBM, CANN 9.2.0)** with a
cryptographically sealed `tp_observability` `evidence.lock.json`
(`bench_mega_ops_bringup.py --device npu --dtype bf16 --warmup 10 --iters 50 --seal-lock`,
digest `c54943a2afaf302de0e93711b908d681dce5e3af2a66f76ce812bfe93d369302`):

- **Layer 0 `tensorplay.ops.mega` (13/13 native, `host_call_counts() == []`)**:
  beats the reference Ascend stack across every core BF16 primitive with
  `max_abs_diff = 0.000e+00` (`1.49e-8` AdamW): `rms_norm` **1.17×**, `swiglu`
  **1.11×**, `fused_rope` **2.69×**, `paged_attention` (CANN 9.2 FIA V5)
  **4.66×**, `grouped_mm` (`aclnnGroupedMatmulV5`) **1.32×**, `fused_ce`
  **1.08×**, `fused_adamw` (`aclnnFusedAdamw`) **4.11×**.
- **3-Mega + `GraphRuntime` Bring-Up (13/13 PASS, `0` host fallbacks)**:
  `GraphRuntime(backend="auto")` with Conv+BN folding and `tp.accelerator.Graph`
  ACLGraph replay reaches **1.30×–3.14×** speedup over eager (`vit_b_16`
  **3.14×**, `Conv3dVisionTower` **2.33×**, `swin_t` **2.01×**, `resnet18 bf16`
  **1.49×**), alongside full `megaTrain` Vision+LLM, `MegaInfer`, and `megaRL`
  execution; dual-chip HCCS P2P measures **182.8 GB/s** (`0.367 ms` / 64 MiB).
- **End-to-End Frontier Workloads (Papers 29–36, `0` training host fallbacks)**:
  - **Papers 29–32** (Video-DiT + 3D VAE, DreamerV3, EGNN, MeshGraphNets,
    Physics Operator, Pi0 Flow-VLA, Diffusion Policy/ACT, CUA, RUA): **17/17
    eager wins (1.18×–2.14×)**, **13/13 `compile=1` wins (1.07×–3.05×)**,
    **20–70% lower peak HBM**, and **450× higher FP32 conv accuracy**
    (`1.53e-5` vs `6.88e-3`).
  - **Papers 33–36** (Diffusion LLM `dllm`/`dflash`, Hybrid Qwen4+DoRA &
    MiniCPM4+QLoRA, Omni Multimodal + Distill, GradAccum+Checkpoint & Muon):
    **22/22 workloads PASS** with **`compile=1` speedups of 1.49×–3.45×**
    (`dllm bf16` **2.65×**, `qlora` **2.75×**, `hybrid_dora bf16` **3.06×**,
    `omni bf16` **2.26×**, `gradaccum_ckpt fp16` **3.45×**, `muon bf16`
    **1.75×**) and up to **3.6× lower peak HBM**.

| Frontier Workload | Ref Stack (ms) | `tp-npu` eager (ms) | `tp-npu` `compile=1` (ms) | Peak Speedup | Peak HBM (tp / ref) |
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
| **Diffusion LLM (`dllm` / `dflash`)** (`bf16` / `fp32`) | 15.82 / 14.64 | **10.61 / 10.55** | **5.96 / 7.72** | **2.65× / 1.90×** | **51.8 / 66.0 MB** |
| **Hybrid Qwen4+DoRA / MiniCPM4+QLoRA** (`bf16` / `fp32`) | 31.62 / 18.54 | 35.73 / **12.94** | **10.33 / 6.73** | **3.06× / 2.75×** | **15.4 / 36.6 MB** |
| **Omni Multimodal / Distill** (`bf16`) | 28.61 / 15.84 | **23.88 / 14.89** | **12.68 / 9.75** | **2.26× / 1.62×** | **97.9 / 123.5 MB** |
| **GradAccum+Checkpoint (`fp16`) / Muon (`bf16`)** | 108.14 / 26.26 | **81.75 / 19.19** | **31.34 / 15.04** | **3.45× / 1.75×** | **56.5 / 54.1 MB** |

### Real 64-Layer 27.11B Hybrid Model (`Qwen3.6-27B`) 2×64 GB A3 Saturation

Full 6-section hardware saturation on real 56 GB BF16 `Qwen3.6-27B` (64 layers,
3:1 Gated DeltaNet + Full Attention, `H=5120, I=17408, vocab=248320`, LoRA
`r=32`, `TP_NPU_ALLOC_CONF=expandable_segments:True`, **`zero_torch = True`**,
**`host_call_counts() == []`** across all 6 sections):

- **2×A3 Physical Roofline**: **`677.21 TFLOPS`** BF16 GEMM (**1.000×** vs
  `torch_npu 676.91 TF`), **`2,511.6 GB/s`** HBM copy, **`202.8 GB/s`** HCCS P2P.
- **Stage-1 SFT (`pack=2048/4096, ga=4`, 2-stage 1F1B)**: **`1,135.5 tok/s`**
  (`7.214 s/step`, **`MFU(6N)=27.35%`**, **`1.318×`** vs sequential, `100%` peak
  AICore / `660.1 W` peak power, `95.2 GB` / `128 GB` HBM).
- **Stage-2 APO-zero (`1F1B, gc=2`)**: `0.69 →` **`1.06 pairs/s`** (**1.536×**,
  finite `loss_mean=0.25717`, `94.98 GB` HBM).
- **Stage-3 GSPO (`mb=4, gc=2, fused_head`)**: `1.05 →` **`2.14 seq/s`**
  (**`1,093.1 tok/s`**, **`2.038×`**, bit-exact `loss=0.39998`, `113.46 / 128 GB`
  = **88.6% dual-chip HBM saturation**).
- **Batched KV-Cache Decode (`ACLGraphStaticBlock` auto-hook)**: `B=1`
  **`12.6 tok/s`** (`79.1 ms/step`, **2.52×** vs eager) → `B=8` **`81.7 tok/s`**
  → `B=16` **`144.0 tok/s`** → `B=24` **`188.6 tok/s`** (`83.64 GB` HBM).

Full 38-workload operator table, Layer 0 `ops.mega` sealed lock results, `GraphRuntime` CV bring-up, Papers 29–36 rows, and 64-layer 27B saturation breakdown live in [docs/bench.md](docs/bench.md).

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
