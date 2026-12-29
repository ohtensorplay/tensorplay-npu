<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/npu-lockup-white.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/npu-lockup.png">
    <img src="docs/images/npu-lockup.png" alt="Ascend" width="420">
  </picture>
</p>

<h1 align="center">tensorplay-npu</h1>

**[TensorPlay](https://github.com/bluemoon-o2/TensorPlay) 的新一代华为昇腾 NPU 原生加速后端** —— 隶属
[TensorPlay Mega](https://www.tensorplay.cn/zh-CN/) 开放全栈（轻装上阵，直抵前沿），基于
`PrivateUse1` / StableABI v1.0 与 **CANN 9.2+** 打造，全面面向 **Ascend A3
(`Ascend910_9382` / 910C)**、910B 与 950。

```python
import tensorplay as tp
import tensorplay_npu            # 首次加载时自动编译并缓存原生扩展

x = tp.randn(64, 64, device="npu", dtype=tp.bfloat16)
y = (x @ x).relu().sum()
print(y.item())
```

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![TensorPlay](https://img.shields.io/badge/powered%20by-TensorPlay-orange)](https://github.com/bluemoon-o2/TensorPlay)

<p align="center">
  <a href="./README.md">English</a> ·
  <a href="./README.zh.md"><strong>中文</strong></a> ·
  <a href="https://www.tensorplay.cn/docs/backends/npu/">后端手册</a> ·
  <a href="https://www.tensorplay.cn/zh-CN/">官网</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a>
</p>

---

## 核心特性（v0.2.0 — 新一代 A3 / CANN 9.2 架构）

- **超低开销运行时**：无锁 SPSC 环形缓冲 `AscendOpApi` 派发队列、栈上内联 `AclArgs`
  与 `thread_local` 预分配缓存键，Eager 小算子派发超越 `torch_npu 2.10.0.post7`（**1.06×**）。
- **原生 ACLGraph（`aclmdlRI*`）**：提供 `tp.npu.NPUGraph`、`tp.npu.graph(...)`、
  `tp.npu.MemPool` 并完整接入设备无关的 `tp.accelerator.Graph()`。
- **VMM 可扩展虚拟内存、多线程并发派发与双芯 HCCS 直连 P2P**：支持
  `TP_NPU_ALLOC_CONF=expandable_segments:True`（8 GiB 虚拟区间、中部段释放与按卡 OOM
  回收）、多线程安全 `run_atomic_mt` 派发与可回收工作空间（单卡释放 `4.74 GB`），以及
  真正异步的逐对 `P2PRelay` 双芯 `npu:0 <-> npu:1` 直连 HCCS P2P 传输（**202.8 GB/s**，零 CPU 中转）。
- **前沿 CANN 9.2 LLM、Gated DeltaNet (GDN) 与 MoE 算子栈**：
  - 单核 `aclnnFlashAttentionScore` + `aclnnFlashAttentionScoreGrad`（支持 causal、GQA、
    布尔/加性 mask、零拷贝 BSND、FP16/BF16/FP32）以及 `aclnnFusedInferAttentionScoreV5`
    解码快路径（较 `torch_npu` 快 **2.50×**）。
  - 原生 C++ 掩码分块 Schur 逆与 chunk-major GDN 扫描（提速 **2.90×**、每层省 `490 MB`）、
    4 个 Triton-Ascend 3.6 融合 GDN 内核（零 `torch` 依赖、多线程设备上下文安全）、原位单缓冲分块
    CE、单核 `aclnnRmsNorm` + `aclnnRmsNormGrad`（64 层 256 次归一化提速 **3.71×**；单算子较
    `F.rms_norm` 快 **4.38×**）、`aclnnRotaryPositionEmbedding`（含 NeoX `_fused_rope_neox`）、
    `aclnnSwiGlu`/`Grad`、`aclnnGroupedMatmulV5`、原生 `PhysicsKernels`、单核多张量
    **`aclnnFusedAdamw`**（较单张量提速 **9.0×**，较 `torch_npu` 快 **1.81×**），以及
    `tp.ops.npu.{add_rms_norm, add_layer_norm, dynamic_quant, quant_matmul}`。
- **新一代 `backend="npu"` 混合编译器与 `ACLGraphStaticBlock` 解码（彻底移除 ONNX / ATC / pyACL 且零依赖泄漏）**：
  结合 **Stax Gen-3 + Triton-Ascend 3.6 算子融合** 与 **多形状 ACLGraph 图缓存**，支持推理、
  AOTAutograd 训练、动态形状、零拷贝输出复用与状态驻留 `ACLGraphStaticBlock` 批量解码（64 层 27B
  `B=1` 提速 **2.52×**，`0.00e+00` 误差）；`import tensorplay` 延迟加载 Triton、零 `triton`/`torch` 泄漏，
  端到端前沿模型全线较 `torch_npu` 快 **1.07×–3.05×**（`2.9–10.0 s` 编译+运行总耗时）。
- **Layer 0 生态自动注册（`tensorplay_npu.mega_ops`）**：
  自动向 `tensorplay.ops.mega` 注册全部 **13 个核心加速原语**
  （`paged_attention`、`varlen_flash_attn`、`rms_norm`、`fused_rope`、`swiglu`、
  `grouped_mm`、`w4a16_mm`、`fp8_mm`、`fused_ce`、`fused_adamw`、`deform_conv2d`、
  `pinned_host_alloc`、`dequantize_nf4`），将 `ACLGraph`（`NPUGraph`）注册到设备无关的
  `tp.accelerator.Graph()`，向 `tensorplay.nn.cache` 注册 CANN VMM 探测钩子，并向
  `tensorplay.serve.GraphRuntime` 注册 `"npu"` 自动后端（`backend="auto"`）。
- **异步流事件 HCCL 与原生 A3 MC2 通信计算融合**：
  独立通信流 + 池化 NPU Event 同步（`stream_wait_event`，零全卡同步阻塞），完整支持
  `all_gather_into_tensor`、`reduce_scatter_tensor`、`all_to_all_single`、`barrier`
  及 MC2 `matmul_reduce_scatter`、`all_gather_matmul`、`matmul_all_reduce`。

## 安装

### 环境要求

- 配备华为昇腾 NPU（Ascend A3 / 910C、910B 或 950）及驱动固件的 Linux 主机；
- **CANN 9.2.0+** 工具链（自动探测 `ASCEND_TOOLKIT_HOME`、`ASCEND_HOME_PATH`、
  `/usr/local/Ascend/ascend-toolkit/latest` 或 `/usr/local/Ascend/cann`）；
- Python 3.10+ 与 TensorPlay（`pip install tensorplay`）；
- 可选：`triton 3.6.0` + `triton-ascend 3.6.0`（用于 Stax 融合内核编译，无需 `pyACL` 或 `atc`）。

### 安装与验证

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TP_NPU_ALLOC_CONF=expandable_segments:True   # 可选：启用 VMM 可扩展内存段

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

## 快速上手：ACLGraph、编译器与多芯分布式

### 原生 ACLGraph（`NPUGraph` / `tp.accelerator.Graph`）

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

g = tp.npu.NPUGraph()
with tp.npu.graph(g, stream=s):
    static_y = (static_x @ w).silu()

static_x.copy_(tp.randn(64, 512, dtype=tp.bfloat16, device="npu"))
g.replay()
tp.npu.synchronize()
```

### 新一代编译后端（`backend="npu"`）

```python
def block(x, w1, w2):
    return (tp.nn.functional.relu(x @ w1) @ w2) + x

compiled = tp.compile(block, backend="npu", mode="reduce-overhead")
out = compiled(x, w1, w2)
```

支持模式：`"default"`、`"reduce-overhead"`、`"max-autotune"`、
`"max-autotune-no-aclgraph"` 与 `"eager-graph"`（无需安装 Triton-Ascend 即可直接启用 ACLGraph）。

## 性能基准（Ascend A3 对比 `torch_npu 2.10.0.post7`）

在 **Ascend A3 (`Ascend910_9382`, 2×64 GB HBM, CANN 9.2.0)** 上通过独立进程公平实测
（`taskset -c 0-15 python benchmarks/bench_a3_vs_torch_npu.py --iters 30`）：
**38 项成对基准中 24 项领先、35/38 持平或更快、0 错误，几何平均加速比 1.168×**：

| 类别 | 用例 | `torch_npu` (ms) | `tensorplay-npu` (ms) | 加速比 |
| --- | --- | ---: | ---: | ---: |
| Eager 派发 | `1000x add 16x16 fp32 (ms/1000)` | 11.066 | **10.442** | **1.06×** |
| 逐元素 | `add 4096² fp32` | 0.0532 | **0.0487** | **1.09×** |
| 矩阵乘 | `mm 4096 bf16` / `bmm 32×512×64×512 bf16` | 0.426 / 0.0126 | **0.426 / 0.0117** | **1.00× / 1.07×** |
| LLM 算子 | `rmsnorm 4096×4096 bf16` | 0.2610 | **0.0596** | **4.38×** |
| LLM 算子 | `rope neox B2 S2048 H32 D128 bf16` | 0.0518 | 0.0519 | 1.00× |
| FlashAttention | `sdpa fwd B4 H32 S1024 D128 causal bf16` | 0.3822 | **0.3380** | **1.13×** |
| FlashAttention | `sdpa fwd+bwd B4 H32 S1024 D128 causal bf16` | 1.7739 | **1.7138** | **1.04×** |
| FlashAttention | `sdpa gqa fwd B4 Hq32 Hkv8 S1024 D128 bf16` | 0.3798 | **0.3338** | **1.14×** |
| FlashAttention | `sdpa decode GQA B4 Hq32 Hkv8 S2048 D128 bf16` | 0.1267 | **0.0507** | **2.50×** |
| MLP 训练 | `mlp train step b256 1024-4096 fp16` | 0.7764 | **0.3507** | **2.21×** |
| MLP 训练 | `mlp train step b256 1024-4096 fp32` | 0.7841 | **0.3671** | **2.14×** |
| Transformer | `transformer layer fwd+bwd B4 S512 D2048 bf16` | 3.9456 | **3.6533** | **1.08×** |
| ACLGraph | `graph replay 3x MLP block 64x512 bf16` | 0.0759 | **0.0749** | **1.01×** |
| 编译器 | `compile mlp block 256x1024 bf16` | 0.2012 | **0.0992** | **2.03×** |
| 编译器 | `compile chain50 256x256 bf16 (Stax+ACLGraph)` | 0.2028 | **0.0874** | **2.32×** |
| 内存 / P2P | `d2d intra 64MiB` / `p2p 0->1 64MiB` | 0.0288 / 0.3615 | **0.0286** / 0.3653 | **1.01×** / 0.99× |
| 双芯 HCCL | `hccl 2-chip all_reduce 64MiB bf16` | 0.6090 | **0.6060** | **1.00×** |

### Layer 0 `ops.mega` 芯片点亮、`GraphRuntime` 与端到端前沿模型（Ascend A3）

在物理双芯 **Ascend A3 (`Ascend910_9382`, 2×64 GB HBM, CANN 9.2.0)** 上完成全栈实测并生成
`tp_observability` 加密封签 `evidence.lock.json`
（`bench_mega_ops_bringup.py --device npu --dtype bf16 --warmup 10 --iters 50 --seal-lock`，摘要
`c54943a2afaf302de0e93711b908d681dce5e3af2a66f76ce812bfe93d369302`）：

- **Layer 0 `tensorplay.ops.mega`（13/13 原生零回退，`host_call_counts() == []`）**：
  全部核心 BF16 原语全面超越参考昇腾栈且最大误差 `0.000e+00`（AdamW `1.49e-8`）：`rms_norm` **1.17×**、
  `swiglu` **1.11×**、`fused_rope` **2.69×**、`paged_attention`（CANN 9.2 FIA V5）**4.66×**、
  `grouped_mm`（`aclnnGroupedMatmulV5`）**1.32×**、`fused_ce` **1.08×**、`fused_adamw`（`aclnnFusedAdamw`）**4.11×**；
- **3-Mega + `GraphRuntime` 全栈点亮（13/13 通过，零回退）**：
  `GraphRuntime(backend="auto")` 启用推理 Conv+BN 融合与 `tp.accelerator.Graph` ACLGraph 回放，较 Eager 提速
  **1.30×–3.14×**（`vit_b_16` **3.14×**、`Conv3dVisionTower` **2.33×**、`swin_t` **2.01×**、`resnet18 bf16` **1.49×**），
  `megaTrain` Vision+LLM、`MegaInfer`、`megaRL` 全线通过；双芯 HCCS P2P 实测带宽 **182.8 GB/s**（`0.367 ms` / 64 MiB）；
- **端到端前沿模型（Papers 29–36，全部训练零 CPU 回退）**：
  - **Papers 29–32**（Video-DiT + 3D VAE、DreamerV3、EGNN、MeshGraphNets、Physics Operator、Pi0 Flow-VLA、Diffusion Policy/ACT、CUA、RUA）：**17/17 Eager 全胜（1.18×–2.14×）**、**13/13 `compile=1` 全胜（1.07×–3.05×）**、峰值显存降低 **20–70%**、严格 FP32 卷积精度领先 **450×**（`1.53e-5` vs `6.88e-3`）；
  - **Papers 33–36**（扩散 LLM `dllm`/`dflash`、Hybrid Qwen4+DoRA 与 MiniCPM4+QLoRA、Omni 多模态与蒸馏、GradAccum+Checkpoint 与 Muon）：**22/22 全部通过**，**`compile=1` 提速 1.49×–3.45×**（`dllm bf16` **2.65×**、`qlora` **2.75×**、`hybrid_dora bf16` **3.06×**、`omni bf16` **2.26×**、`gradaccum_ckpt fp16` **3.45×**、`muon bf16` **1.75×**），峰值显存最高降低 **3.6×**。

| 前沿模型 | 参考栈 (ms) | `tp-npu` eager (ms) | `tp-npu` `compile=1` (ms) | 最高加速比 | 峰值显存 (tp / ref) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Video-DiT + 3D VAE** (`fp32` / `bf16`) | 36.48 / 44.78 | **23.79 / 29.72** | **19.92 / 21.78** | **1.83× / 2.06×** | **100.3 / 121.6 MB** |
| **DreamerV3 世界模型** (`fp32` / `bf16`) | 44.20 / 52.72 | **37.59 / 44.83** | **41.19** / — | **1.18× / 1.18×** | **18.9 / 34.3 MB** |
| **E(3) EGNN 力场** (`fp32`) | 38.96 | **18.22** | **20.17** | **2.14×** | **139.9 / 150.1 MB** |
| **MeshGraphNets DiffSim** (`fp32` / `bf16`) | 75.08 / 85.13 | **51.34 / 48.69** | **34.75** / — | **2.16× / 1.75×** | 229.1 / 181.2 MB |
| **Physics Operator** (`fp32` / `bf16`) | 15.63 / 18.53 | **9.09 / 11.10** | **5.21** / — | **3.00× / 1.67×** | **31.9 / 47.6 MB** |
| **具身 Pi0 Flow-VLA** (`fp32` / `bf16`) | 19.76 / 21.18 | **12.95 / 14.75** | **7.85 / 9.19** | **2.52× / 2.30×** | **73.6 / 92.0 MB** |
| **Diffusion Policy / ACT** (`fp32` / `bf16`) | 23.58 / 31.19 | **14.72 / 18.66** | **21.20** / — | **1.60× / 1.67×** | **30.8 / 48.6 MB** |
| **CUA 界面智能体** (`fp32` / `bf16`) | 13.45 / 14.92 | **8.06 / 9.12** | **6.93 / 7.69** | **1.94× / 1.94×** | **95.2 / 132.1 MB** |
| **RUA 多传感具身智能体** (`fp32` / `bf16`) | 25.25 / 30.78 | **17.01 / 21.77** | **8.28 / 10.94** | **3.05× / 2.82×** | **17.9 / 35.4 MB** |
| **扩散 LLM（`dllm` / `dflash`）** (`bf16` / `fp32`) | 15.82 / 14.64 | **10.61 / 10.55** | **5.96 / 7.72** | **2.65× / 1.90×** | **51.8 / 66.0 MB** |
| **Hybrid Qwen4+DoRA / MiniCPM4+QLoRA** (`bf16` / `fp32`) | 31.62 / 18.54 | 35.73 / **12.94** | **10.33 / 6.73** | **3.06× / 2.75×** | **15.4 / 36.6 MB** |
| **Omni 多模态 / Distill** (`bf16`) | 28.61 / 15.84 | **23.88 / 14.89** | **12.68 / 9.75** | **2.26× / 1.62×** | **97.9 / 123.5 MB** |
| **GradAccum+Checkpoint (`fp16`) / Muon (`bf16`)** | 108.14 / 26.26 | **81.75 / 19.19** | **31.34 / 15.04** | **3.45× / 1.75×** | **56.5 / 54.1 MB** |

### 真实 64 层 27.11B 混合架构模型（`Qwen3.6-27B`）双芯 128 GB A3 极限压测

在物理双芯 **Ascend A3 (`2×64 GB = 128 GB HBM`)** 上运行真实 56 GB BF16 `Qwen3.6-27B`
（64 层 3:1 Gated DeltaNet + Full Attention，`H=5120, I=17408, vocab=248320`，LoRA `r=32`，
`TP_NPU_ALLOC_CONF=expandable_segments:True`，**`zero_torch = True`**，全部 6 个章节
**`host_call_counts() == []` 零 CPU 回退**）：

- **双芯物理 Roofline**：BF16 GEMM 聚合峰值 **`677.21 TFLOPS`**（对比 `torch_npu 676.91 TF` 达
  **1.000×**）、HBM 拷贝 **`2,511.6 GB/s`**、双芯 HCCS P2P **`202.8 GB/s`**；
- **Stage-1 SFT（`pack=2048/4096, ga=4`，双阶段 1F1B）**：**`1,135.5 tok/s`**
  （`7.214 s/step`，**`MFU(6N)=27.35%`**，较顺序执行提速 **`1.318×`**，AICore 峰值 `100%`、
  整卡功耗峰值 `660.1 W`、显存 `95.2 / 128 GB`）；
- **Stage-2 APO-zero（`1F1B, gc=2`）**：`0.69 →` **`1.06 pairs/s`**（提速 **`1.536×`**，
  `loss_mean=0.25717`，显存 `94.98 GB`）；
- **Stage-3 GSPO（`mb=4, gc=2, fused_head`）**：`1.05 →` **`2.14 seq/s`**（**`1,093.1 tok/s`**，
  提速 **`2.038×`**，`loss=0.39998` 逐位一致，显存打满 **`113.46 / 128 GB` = 88.6%**）；
- **批量 KV-Cache 解码（`ACLGraphStaticBlock` 自动接管）**：`B=1` **`12.6 tok/s`**（`79.1 ms/step`，
  较 Eager 提速 **2.52×**）→ `B=8` **`81.7 tok/s`** → `B=16` **`144.0 tok/s`** → `B=24`
  **`188.6 tok/s`**（显存 `83.64 GB`）。

完整 38 项算子表、Layer 0 `ops.mega` 封签实测、`GraphRuntime` CV 点亮、Papers 29–36 明细与 64 层 27B 压测表见 [docs/bench.md](docs/bench.md)。

## 版本与配套关系

| 组件 | 版本 / 分支 |
| --- | --- |
| `tensorplay-npu` | `0.2.0`（本仓库，`main` 分支） |
| TensorPlay | StableABI v1.0 / `PrivateUse1`（`pip install tensorplay`） |
| CANN 工具链 | `9.2.0`（自动探测，支持 9.x） |
| 已测硬件 | Ascend A3 / 910C（`Ascend910_9382`，2×64 GB HBM）、Ascend 910B |
| 可选 Triton | `triton 3.6.0` + `triton-ascend 3.6.0` |

## 许可证

[Apache License 2.0](LICENSE)。

*Huawei 与 Ascend 是华为技术有限公司的商标。本项目与华为无隶属关系，亦未获得
华为背书。*
