# Benchmarks

All numbers below come from [`benchmarks/bench_a3_vs_torch_npu.py`](https://github.com/ohtensorplay/tensorplay-npu/blob/main/benchmarks/bench_a3_vs_torch_npu.py),
which runs `tensorplay-npu` (`0.2.0`) and `torch_npu` (`2.10.0.post7` / `torch 2.10.0`)
in **separate processes** on identical workloads and lazily builds/releases each
workload's tensors to eliminate cross-case allocator or compiler interference.

## Hardware & reproduction

- **Hardware**: Huawei Ascend A3 / 910C (`Ascend910_9382`, 1 card × 2 chips × 64 GB HBM = 128 GB HBM), aarch64 host
- **Software**: CANN `9.2.0`, Triton `3.6.0` + `triton-ascend 3.6.0`, Python `3.11.15`
- **Command**:

```bash
taskset -c 0-15 python benchmarks/bench_a3_vs_torch_npu.py --iters 30
```

Pinning both sides identically to one local NUMA core cluster (`taskset -c 0-15`)
avoids cross-socket scheduler migration noise on multi-hundred-core aarch64 servers.

## Head-to-head results (`tensorplay-npu` vs `torch_npu 2.10.0.post7`)

Median latency per call (ms) over 5 repeats; `Speedup = torch_npu / tensorplay-npu`
(`> 1.00×` means `tensorplay-npu` is faster):

| Category | Workload | `torch_npu` (ms) | `tensorplay-npu` (ms) | Speedup (`torch/tp`) |
| --- | --- | ---: | ---: | ---: |
| Eager Dispatch | `eager dispatch 1000x add 16x16 fp32 (ms/1000)` | 11.0663 | **10.4422** | **1.06x** |
| Elementwise | `add 4096^2 fp32` | 0.0532 | **0.0487** | **1.09x** |
| Elementwise | `relu 4096^2 fp32` | 0.0252 | 0.0252 | 1.00x |
| Elementwise | `gelu 4096^2 fp32` | 0.0452 | **0.0449** | **1.01x** |
| Elementwise | `silu 4096^2 fp32` | 0.0334 | **0.0333** | **1.00x** |
| Elementwise | `add 4096^2 bf16` | 0.0275 | 0.0278 | 0.99x |
| Elementwise | `relu 4096^2 bf16` | 0.0162 | **0.0161** | **1.01x** |
| Elementwise | `gelu 4096^2 bf16` | 0.0629 | **0.0628** | **1.00x** |
| Elementwise | `silu 4096^2 bf16` | 0.0412 | **0.0411** | **1.00x** |
| Matmul | `mm 1024x1024 fp16` | 0.0142 | 0.0142 | 1.00x |
| Matmul | `mm 4096x4096 fp16` | 0.4284 | **0.4276** | **1.00x** |
| Matmul | `mm 1024x1024 bf16` | 0.0141 | 0.0142 | 1.00x |
| Matmul | `mm 4096x4096 bf16` | 0.4264 | **0.4257** | **1.00x** |
| Matmul | `mm 1024x1024 fp32` | 0.0303 | 0.0305 | 0.99x |
| Matmul | `mm 4096x4096 fp32` | 1.6128 | 1.6128 | 1.00x |
| Matmul | `bmm 32x512x64x512 bf16` | 0.0126 | **0.0117** | **1.07x** |
| LLM Kernels | `rmsnorm 4096x4096 bf16` | 0.2610 | **0.0596** | **4.38x** |
| LLM Kernels | `add_rmsnorm 4096x4096 bf16` | 0.1040 | 0.1059 | 0.98x |
| LLM Kernels | `rope neox B2 S2048 H32 D128 bf16` | 0.0518 | 0.0519 | 1.00x |
| LLM Kernels | `swiglu 4096x11008 bf16` | 0.1836 | 0.2102 | 0.87x |
| FlashAttention | `sdpa fwd B4 H32 S1024 D128 causal bf16` | 0.3822 | **0.3380** | **1.13x** |
| FlashAttention | `sdpa fwd+bwd B4 H32 S1024 D128 causal bf16` | 1.7739 | **1.7138** | **1.04x** |
| FlashAttention | `sdpa gqa fwd B4 Hq32 Hkv8 S1024 D128 causal bf16` | 0.3798 | **0.3338** | **1.14x** |
| FlashAttention | `sdpa decode GQA B4 Hq32 Hkv8 S2048 D128 bf16` | 0.1267 | **0.0507** | **2.50x** |
| MLP | `mlp fwd b256 1024-4096 fp16` | 0.0806 | **0.0724** | **1.11x** |
| MLP | `mlp train step b256 1024-4096 fp16` | 0.7764 | **0.3507** | **2.21x** |
| MLP | `mlp fwd b256 1024-4096 fp32` | 0.0830 | 0.0833 | 1.00x |
| MLP | `mlp train step b256 1024-4096 fp32` | 0.7841 | **0.3671** | **2.14x** |
| Transformer | `transformer layer fwd+bwd B4 S512 D2048 bf16` | 3.9456 | **3.6533** | **1.08x** |
| ACLGraph | `graph replay 3x MLP block 64x512 bf16` | 0.0759 | **0.0749** | **1.01x** |
| ACLGraph | `graph replay chain50 256x256 bf16` | 0.2331 | 0.2334 | 1.00x |
| Compiler | `compile mlp block 256x1024 bf16` | 0.2012 | **0.0992** | **2.03x** |
| Compiler | `compile chain50 256x256 bf16 (Stax+ACLGraph)` | 0.2028 | **0.0874** | **2.32x** |
| Memory | `h2d 64MiB fp32` (unpinned) | 1.1908 | 1.2978 | 0.92x |
| Memory | `d2h 64MiB fp32` | 1.6646 | 1.7725 | 0.94x |
| Memory | `d2d intra npu:0 64MiB fp32` | 0.0288 | **0.0286** | **1.01x** |
| Memory | `p2p d2d npu:0->npu:1 64MiB fp32` | 0.3615 | 0.3653 | 0.99x |
| HCCL 2-Chip | `hccl 2-chip all_reduce 64MiB bf16` | 0.6090 | **0.6060** | **1.00x** |

**Summary**: **38 paired workloads** — **24 wins**, 11 ties within 2% (35/38 at parity or faster), **0 errors**, **1.168× geometric mean speedup** over `torch_npu 2.10.0.post7`.

## Key breakthroughs vs `0.1.0` baseline on A3

- **FlashAttention fwd+bwd (causal + GQA)**: eliminated CPU fallback in SDPA backward (`aclnnFlashAttentionScore` + `aclnnFlashAttentionScoreGrad`), speeding up `sdpa fwd+bwd` from >30 s to **1.71 ms** (**1.04× faster** than `torch_npu`), and `sdpa decode GQA` to **0.0507 ms** (**2.50× faster** than `torch_npu` via `aclnnFusedInferAttentionScoreV5`).
- **MLP training (fp16 & fp32)**: native `linear_backward` + lock-free SPSC `AscendOpApi` cut both `fp16` (`0.351 ms`, **2.21×**) and `fp32` (`0.367 ms`, **2.14×**) training steps to less than half of `torch_npu` (reversing the old `1.45×` fp32 deficit).
- **Transformer block fwd+bwd (bf16)**: `3.653 ms` (**1.08× faster** than `torch_npu`, ~880× faster than `0.1.0`).
- **Stax Gen-3 + Triton-Ascend 3.6 + ACLGraph (`backend="npu"`)**: **2.03×–2.32× faster** than `torch.compile`/`NPUGraph` on MLP blocks and 50-op pointwise chains with zero ONNX/ATC overhead.
- **Direct A3 dual-chip HCCS P2P**: `npu:0 -> npu:1` 64 MiB copy dropped from `5.09 ms` (CPU bounce) to **`0.365 ms`** (~171 GB/s, **13.9× faster**).
- **2-chip MC2 collectives**: native `aclnnMatmulReduceScatter` (`0.374 ms`) and `aclnnAllGatherMatmul` (`0.352 ms`) on `Ascend910_9382` with exact numerical parity.
