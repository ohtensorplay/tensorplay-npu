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
- **VMM 可扩展虚拟内存与双芯 HCCS 直连 P2P**：支持
  `TP_NPU_ALLOC_CONF=expandable_segments:True`（基于 CANN VMM 虚拟地址映射），并支持
  Ascend A3 双芯 `npu:0 <-> npu:1` 直连 HCCS P2P 传输（约 171 GB/s，零 CPU 中转）。
- **前沿 CANN 9.2 LLM / MoE 算子栈**：
  - 单核 `aclnnFlashAttentionScore` + `aclnnFlashAttentionScoreGrad`（支持 causal、GQA、
    布尔/加性 mask、零拷贝 BSND、FP16/BF16/FP32）以及 `aclnnFusedInferAttentionScoreV5`
    解码快路径（较 `torch_npu` 快 **2.50×**）。
  - 原生融合 `aclnnRotaryPositionEmbedding`（含 NeoX `_fused_rope_neox`）、
    `aclnnSwiGlu`/`Grad`、`aclnnRmsNorm`（较 `F.rms_norm` 快 **4.38×**）、
    `aclnnGroupedMatmulV5`，以及 `tp.ops.npu.{add_rms_norm, add_layer_norm, dynamic_quant, quant_matmul}`。
- **新一代 `backend="npu"` 混合编译器（彻底移除 ONNX / ATC / pyACL）**：
  结合 **Stax Gen-3 + Triton-Ascend 3.6 算子融合** 与 **多形状 ACLGraph 图缓存**，支持推理、
  AOTAutograd 训练与动态形状且全程零 `torch` 依赖（较 `torch.compile`/`NPUGraph` 快 **2.03×–2.32×**）。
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

完整 38 项结果与复现说明见 [docs/bench.md](docs/bench.md)。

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
