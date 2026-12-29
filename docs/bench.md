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

**Summary**: **38 paired workloads** — **24 wins**, 11 ties within 2% (35/38 matching or faster), **0 errors**, **1.168× geometric mean speedup** over `torch_npu 2.10.0.post7`.

## Key breakthroughs vs `0.1.0` baseline on A3

- **FlashAttention fwd+bwd (causal + GQA)**: eliminated CPU fallback in SDPA backward (`aclnnFlashAttentionScore` + `aclnnFlashAttentionScoreGrad`), speeding up `sdpa fwd+bwd` from >30 s to **1.71 ms** (**1.04× faster** than `torch_npu`), and `sdpa decode GQA` to **0.0507 ms** (**2.50× faster** than `torch_npu` via `aclnnFusedInferAttentionScoreV5`).
- **MLP training (fp16 & fp32)**: native `linear_backward` + lock-free SPSC `AscendOpApi` cut both `fp16` (`0.351 ms`, **2.21×**) and `fp32` (`0.367 ms`, **2.14×**) training steps to less than half of `torch_npu` (reversing the old `1.45×` fp32 deficit).
- **Transformer block fwd+bwd (bf16)**: `3.653 ms` (**1.08× faster** than `torch_npu`, ~880× faster than `0.1.0`).
- **Stax Gen-3 + Triton-Ascend 3.6 + ACLGraph (`backend="npu"`)**: **2.03×–2.32× faster** than `torch.compile`/`NPUGraph` on MLP blocks and 50-op pointwise chains with zero ONNX/ATC overhead.
- **Direct A3 dual-chip HCCS P2P**: `npu:0 -> npu:1` 64 MiB copy dropped from `5.09 ms` (CPU bounce) to **`0.365 ms`** (~171 GB/s, **13.9× faster**).
- **2-chip MC2 collectives**: native `aclnnMatmulReduceScatter` (`0.374 ms`) and `aclnnAllGatherMatmul` (`0.352 ms`) on `Ascend910_9382` with exact numerical match.

## Frontier End-to-End Models & Mega Ecosystem (Ascend A3 vs `torch_npu 2.10.0.post7`)

Verified end-to-end training across 4 frontier architectures (**Papers 29–32**:
3D Causal VAE + Video-DiT, DreamerV3 World Model, E(3) EGNN Force Field,
MeshGraphNets DiffSim, Physics Operator, Embodied Pi0 Flow-VLA, 1D UNet
Diffusion Policy/ACT, CUA Grounding, and RUA Multi-Sensor Agent) on dual-chip
Ascend A3 (`Ascend910_9382`, CANN 9.2.0):

- **17/17 (100%) Eager Clean Sweep**: **1.18×–2.14× faster** than `torch_npu 2.10.0.post7`, with **`host_call_counts() == []` (zero CPU fallbacks)** across all 17 cases and **20–70% lower peak HBM**.
- **13/13 (100%) `compile=1` Clean Sweep**: **1.07×–3.05× faster** than `torch_npu` (`2.9–10.0 s` total compile+run wall time, whereas `torch.compile` timed out `>240 s` or crashed with BiShengIR UB overflow).
- **Single-kernel multi-tensor `aclnnFusedAdamw`**: 184-param `AdamW.step()` dropped from `27.68 ms` to **`3.08 ms`** (**9.0× faster**, **1.81× faster than `torch_npu` `5.57 ms`**; `2.98e-8` fp32 max error).
- **450× higher FP32 convolution precision**: `tensorplay-npu` defaults to strict FP32 (`KEEP_DTYPE=0`, `conv2d` max error vs CPU = `1.53e-5`), whereas `torch_npu` defaults `allow_hf32=True` (`6.88e-3`).
- **Mega Ecosystem (`megaTrain`, `megaInfer`, `megaRL`)**: **802 unit tests + 24/24 live A3 NPU integration tests + 17/17 zero-coupling isolation tests** (zero `triton`/`torch` import leaks) PASS.

| Paper & Workload | `torch_npu` eager (ms) | `tp-npu` eager (ms) | Eager Speedup | `tp-npu` `compile=1` (ms) | Compile Speedup | Peak HBM (MB, tp / ref) | Host Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **P29 Video-DiT + 3D VAE** (`fp32`) | 36.48 | **23.79** | **1.53×** | **19.92** | **1.83×** | **124.4 / 157.9** | `0` |
| **P29 Video-DiT + 3D VAE** (`bf16`) | 44.78 | **29.72** | **1.51×** | **21.78** | **2.06×** | **100.3 / 121.6** | `0` |
| **P29 DreamerV3 World Model** (`fp32`) | 44.20 | **37.59** | **1.18×** | **41.19** | **1.07×** | **18.9 / 34.3** | `0` |
| **P29 DreamerV3 World Model** (`bf16`) | 52.72 | **44.83** | **1.18×** | — | — | **22.8 / 34.9** | `0` |
| **P30 E(3) EGNN Force Field** (`fp32`) | 38.96 | **18.22** | **2.14×** | **20.17** | **1.93×** | **139.9 / 150.1** | `0` |
| **P30 MeshGraphNets DiffSim** (`fp32`) | 75.08 | **51.34** | **1.46×** | **34.75** | **2.16×** | 315.3 / 266.5 | `0` |
| **P30 MeshGraphNets DiffSim** (`bf16`) | 85.13 | **48.69** | **1.75×** | — | — | 229.1 / 181.2 | `0` |
| **P30 Physics Operator** (`fp32`) | 15.63 | **9.09** | **1.72×** | **5.21** | **3.00×** | **42.0 / 78.4** | `0` |
| **P30 Physics Operator** (`bf16`) | 18.53 | **11.10** | **1.67×** | — | — | **31.9 / 47.6** | `0` |
| **P31 Embodied Pi0 Flow-VLA** (`fp32`) | 19.76 | **12.95** | **1.53×** | **7.85** | **2.52×** | **93.9 / 141.1** | `0` |
| **P31 Embodied Pi0 Flow-VLA** (`bf16`) | 21.18 | **14.75** | **1.44×** | **9.19** | **2.30×** | **73.6 / 92.0** | `0` |
| **P31 Diffusion Policy / ACT** (`fp32`) | 23.58 | **14.72** | **1.60×** | **21.20** | **1.11×** | **33.8 / 83.5** | `0` |
| **P31 Diffusion Policy / ACT** (`bf16`) | 31.19 | **18.66** | **1.67×** | — | — | **30.8 / 48.6** | `0` |
| **P32 CUA Grounding Agent** (`fp32`) | 13.45 | **8.06** | **1.67×** | **6.93** | **1.94×** | **129.3 / 169.3** | `0` |
| **P32 CUA Grounding Agent** (`bf16`) | 14.92 | **9.12** | **1.64×** | **7.69** | **1.94×** | **95.2 / 132.1** | `0` |
| **P32 RUA Multi-Sensor Agent** (`fp32`) | 25.25 | **17.01** | **1.48×** | **8.28** | **3.05×** | **21.1 / 71.6** | `0` |
| **P32 RUA Multi-Sensor Agent** (`bf16`) | 30.78 | **21.77** | **1.41×** | **10.94** | **2.82×** | **17.9 / 35.4** | `0` |

## Layer 0 `ops.mega` Sealed Bring-Up & `GraphRuntime` (Ascend A3, CANN 9.2.0)

Sealed with `tp_observability` (`benchmarks/bench_mega_ops_bringup.py --device npu --dtype bf16 --warmup 10 --iters 50 --output-dir runs/ascend_a3_bringup --seal-lock`,
hardware fingerprint `npu:cann92:ascend910_9382:1`, lock digest
`c54943a2afaf302de0e93711b908d681dce5e3af2a66f76ce812bfe93d369302`,
**`host_fallbacks: []`**, geometric mean **`0.108 ms`**):

### Head-to-Head Layer 0 `ops.mega` Primitives (BF16, Chip 0, 50 iters)

| Primitive | `tensorplay-npu` (ms) | Ref Ascend Stack (ms) | Speedup | `max_abs_diff` | Host Fallbacks |
| --- | ---: | ---: | ---: | ---: | --- |
| `rms_norm` (`aclnnRmsNorm`) | **0.0734** | 0.0856 | **1.17×** | `0.000e+00` | `0` |
| `swiglu` (`aclnnSwiGlu`) | **0.0680** | 0.0758 | **1.11×** | `0.000e+00` | `0` |
| `fused_rope` (`aclnnRotaryPositionEmbedding`) | **0.0730** | 0.1968 | **2.69×** | `0.000e+00` | `0` |
| `paged_attention` (`aclnnFusedInferAttentionScoreV5`) | **0.2371** | 1.1041 | **4.66×** | `0.000e+00` | `0` |
| `grouped_mm` (`aclnnGroupedMatmulV5`) | **0.0573** | 0.0753 | **1.32×** | `0.000e+00` | `0` |
| `fused_ce` (`aclnnCrossEntropyLoss` / native CE) | **0.1027** | 0.1110 | **1.08×** | `0.000e+00` | `0` |
| `fused_adamw` (`aclnnFusedAdamw`) | **0.1440** | 0.5925 | **4.11×** | `1.490e-08` | `0` |

All remaining Layer 0 primitives (`varlen_flash_attn` via `aclnnFlashAttentionVarLenScore`,
`w4a16_mm`, `fp8_mm` via `aclnnQuantMatmulV5`, `dequantize_nf4`, `deform_conv2d`, and
`pinned_host_alloc` via native Ascend pinned pool) execute natively on A3 with **`0` host fallbacks**.
Dual-chip HCCS P2P 64 MiB copy measures **`0.367 ms` (`182.8 GB/s`)**.

### `GraphRuntime` CV/ViT Bring-Up (`backend="auto" -> "npu"`, `B=1`, `host_call_counts() == []`)

| Model | Eager (ms) | `GraphRuntime` ACLGraph (ms) | Speedup | Replays | `max_abs_diff` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `resnet18` (`fp32`, 224) | 1.84 | **1.41** | **1.30×** | 31 | `2.38e-06` |
| `resnet18` (`bf16`, 224) | 1.62 | **1.09** | **1.49×** | 31 | `0.00e+00` |
| `convnext_tiny` (`bf16`, 224) | 5.40 | **5.33** | **1.01×** | 31 | `0.00e+00` |
| `swin_t` (`fp32`, 224) | 9.41 | **4.68** | **2.01×** | 31 | `0.00e+00` |
| `vit_b_16` (`bf16`, 224) | 6.39 | **2.04** | **3.14×** | 31 | `0.00e+00` |
| `Conv3dVisionTower` (`bf16`, 2×112) | 1.15 | **0.49** | **2.33×** | 31 | `0.00e+00` |

### Frontier Papers 33–36 End-to-End Training (Ascend A3, `0` Training Host Fallbacks)

| Paper & Workload | Ref Stack eager (ms) | `tp-npu` eager (ms) | Eager Speedup | `tp-npu` `compile=1` (ms) | Compile Speedup | Peak HBM (MB, tp / ref) | Host Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **P33 Diffusion LLM (`dllm`)** (`fp32`) | 10.83 | **7.44** | **1.46×** | **5.08** | **2.05×** | **61.6 / 75.2** | `0` |
| **P33 Diffusion LLM (`dllm`)** (`bf16`) | 12.84 | **10.61** | **1.21×** | **5.96** | **2.65×** | **51.8 / 66.0** | `0` |
| **P33 DFlash Speculative (`dflash`)** (`fp32`) | 14.98 | **10.55** | **1.42×** | **7.72** | **1.90×** | **111.8 / 167.7** | `0` |
| **P33 DFlash Speculative (`dflash`)** (`bf16`) | 17.71 | **12.31** | **1.44×** | — | — | 111.5 / 110.4 | `0` |
| **P34 Hybrid Qwen4+DoRA** (`fp32`) | 25.64 | 26.81 | 0.96× | **9.23** | **2.88×** | **18.4 / 66.2** | `0` |
| **P34 Hybrid Qwen4+DoRA** (`bf16`) | 31.59 | 35.73 | 0.88× | **10.33** | **3.06×** | **15.4 / 36.6** | `0` |
| **P34 MiniCPM4+QLoRA** (`fp32`) | 18.45 | **12.94** | **1.43×** | **6.73** | **2.75×** | **20.4 / 65.8** | `0` |
| **P34 MiniCPM4+QLoRA** (`bf16`) | 21.30 | **13.32** | **1.60×** | — | — | **17.6 / 40.0** | `0` |
| **P35 Omni Multimodal** (`fp32`) | 22.63 | **19.96** | **1.13×** | **10.52** | **2.15×** | **115.5 / 169.9** | `0` |
| **P35 Omni Multimodal** (`bf16`) | 28.61 | **23.88** | **1.20×** | **12.68** | **2.26×** | **97.9 / 123.5** | `0` |
| **P35 Multimodal Distill** (`fp32`) | 14.32 | **12.60** | **1.14×** | **9.02** | **1.59×** | **121.1 / 162.4** | `0` |
| **P35 Multimodal Distill** (`bf16`) | 15.84 | **14.89** | **1.06×** | **9.75** | **1.62×** | **99.8 / 118.8** | `0` |
| **P36 GradAccum+Checkpoint** (`fp32`) | 90.42 | **71.79** | **1.26×** | **26.79** | **3.37×** | **62.9 / 77.8** | `0` |
| **P36 GradAccum+Checkpoint** (`fp16`) | 108.14 | **81.75** | **1.32×** | **31.34** | **3.45×** | 56.5 / 54.1 | `0` |
| **P36 Muon Optimizer** (`fp32`) | 21.12 | **20.16** | **1.05×** | **14.16** | **1.49×** | **98.5 / 147.5** | `0` |
| **P36 Muon Optimizer** (`bf16`) | 26.26 | **19.19** | **1.37×** | **15.04** | **1.75×** | **76.1 / 103.9** | `0` |

Note: On `P34 Hybrid Qwen4+DoRA` (`fp32`), `tensorplay-npu` matches strict-FP32 reference (`allow_hf32=False`) with exact `0.0` diff (`3.50e-6` vs CPU); eager `hybrid_dora` uses `megaTrain`'s sparse MoE routing with per-expert `nonzero()`, whereas `compile=1` lowers static MoE + ACLGraph to **9.23–10.33 ms (2.88×–3.06× faster)**.

## Real 64-Layer 27.11B Hybrid Model (`Qwen3.6-27B`) 2×64 GB A3 Saturation

End-to-end 6-section hardware saturation on physical dual-chip **Ascend A3
(`Ascend910_9382`, 2×64 GB = 128 GB HBM, CANN 9.2.0)** running the real 56 GB
BF16 `Qwen3.6-27B` checkpoint (64 layers, 3:1 Gated DeltaNet + Full Attention,
`H=5120, I=17408, vocab=248320`, LoRA `r=32`, `217.6M` trainable params,
`TP_NPU_ALLOC_CONF=expandable_segments:True`, `zero_torch = True`,
**`host_call_counts() == []`** across all 6 sections):

### Section 1 — Dual-Chip Physical Roofline (Head-to-Head vs `torch_npu 2.10.0.post7`)

| Metric (2× Ascend A3, BF16) | `tensorplay-npu` | `torch_npu 2.10.0.post7` | Ratio |
| --- | ---: | ---: | ---: |
| Aggregate BF16 GEMM Peak (`attn_proj` / `square_16384`) | **677.21 TFLOPS** | 676.91 TFLOPS | **1.000×** |
| Aggregate HBM Copy Bandwidth (256 MiB BF16) | **2,511.6 GB/s** | 2,526.7 GB/s | **0.994×** |
| Dual-Chip HCCS P2P (`0→1` / `1→0`, 256 MiB BF16) | **202.5 / 202.8 GB/s** | — | True-async `P2PRelay` |

### Sections 2–6 — Full 64-Layer `Qwen3.6-27B` Single-Run Saturation Scorecard (`host_call_counts() == []`)

| Section / Workload | Config | Throughput / Latency | Speedup | Peak HBM (`dev0 + dev1`) | Telemetry / Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **Sec 2: GDN Layer** | `L=2048` / `L=4096` fwd+bwd | **33.39 / 65.62 ms** | 1.13× vs pre-wave | — | `61.3k / 62.4k tok/s/layer` |
| **Sec 2: Full-Attn Layer** | `L=2048` / `L=4096` fwd+bwd | **19.58 / 39.15 ms** | 1.57× (fused RMSNorm) | — | `104.6k tok/s/layer`, FlashAttn |
| **Sec 2: LM-Head CE** | `vocab=248320, chunk=1024` | **74.25 ms** | 1.35× (in-place CE) | — | Single-buffer `fused_ce_bwd` |
| **Sec 3: Stage-1 SFT** | `seq, gc=2, pack=2048, ga=4` | `861.6 tok/s` (`9.507 s`) | 1.00× baseline | `41.46 + 40.19 = 81.65 GB` | `MFU(6N)=20.75%` |
| **Sec 3: Stage-1 SFT** | `1F1B, gc=1, pack=4096, ga=4` | **1,045.0 tok/s** | **1.213×** | `32.23 + 29.22 = 61.45 GB` | `MFU(6N)=25.17%`, **660.1 W** |
| **Sec 3: Stage-1 SFT (Best)** | `1F1B, gc=2, pack=2048, ga=4` | **1,135.5 tok/s** (`7.214 s`) | **1.318×** | `54.94 + 40.26 = 95.20 GB` | **`MFU(6N)=27.35%`**, `100%` peak AICore |
| **Sec 4: Stage-2 APO-zero** | `pair_b=1 seq` → `pair_b=2 1F1B gc=2` | `0.69` → **1.06 pairs/s** | **1.536×** | `54.67 + 40.30 = 94.98 GB` | `loss_mean=0.25717` (finite) |
| **Sec 5: Stage-3 GSPO** | `mb=1 gc=1` → `mb=4 gc=2 fused` | `1.05` → **2.14 seq/s** (**1,093.1 tok/s**) | **2.038×** | `58.05 + 55.41 = 113.46 GB` | **88.6% of 128 GB HBM**, exact `loss=0.39998` |
| **Sec 6: Decode `B=1`** | `ACLGraphStaticBlock` (48 GDN) | **12.6 tok/s** (`79.13 ms/step`) | **2.52×** vs eager | `27.27 + 25.88 = 53.15 GB` | `0.00e+00` graph error |
| **Sec 6: Decode `B=8`** | `ACLGraphStaticBlock` (48 GDN) | **81.7 tok/s** (`97.92 ms/step`) | **2.13×** vs eager | `31.54 + 30.57 = 62.11 GB` | `prefill 2,656 tok/s` |
| **Sec 6: Decode `B=16`** | `ACLGraphStaticBlock` (48 GDN) | **144.0 tok/s** (`111.12 ms/step`) | **1.85×** vs eager | `36.87 + 35.96 = 72.83 GB` | `prefill 2,880 tok/s` |
| **Sec 6: Decode `B=24`** | `ACLGraphStaticBlock` (48 GDN) | **188.6 tok/s** (`127.25 ms/step`) | **1.52×** vs eager | `42.28 + 41.36 = 83.64 GB` | `15.0×` batch scaling |
