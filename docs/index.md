# tensorplay-npu

[![PyPI](https://img.shields.io/pypi/v/tensorplay-npu)](https://pypi.org/p/tensorplay-npu)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/ohtensorplay/tensorplay-npu/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)

This manual is also published at <https://www.tensorplay.cn/docs/backends/npu/>,
beside the core reference.

**Next-generation Huawei Ascend NPU backend for [TensorPlay](https://github.com/bluemoon-o2/TensorPlay)** —
a native, out-of-tree `PrivateUse1` / StableABI v1.0 accelerator backend built
for CANN 9.2+ and Ascend A3 (`Ascend910_9382` / 910C) as well as 910B and 950.

```python
import tensorplay as tp
import tensorplay_npu            # compiles & caches the native extension on first load

x = tp.randn(64, 64, device="npu", dtype=tp.bfloat16)
y = (x @ x).relu().sum()
print(y.item())
```

## Next-gen architecture

| Layer | What it does |
| --- | --- |
| runtime & dispatch | lock-free SPSC `AscendOpApi` launch queue, inline `AclArgs`, direct dual-chip HCCS P2P |
| memory | caching allocator with VMM expandable segments (`TP_NPU_ALLOC_CONF=expandable_segments:True`), pinned host pool, and graph-private `MemPool` |
| ACLGraph | native CANN 9.2 `aclmdlRI*` capture/replay via `tp.npu.NPUGraph`, `tp.npu.graph`, and `tp.accelerator.Graph` |
| frontier LLM kernels | single-kernel `aclnnFlashAttentionScore`/`Grad`, FIA V5 decode, native fused RoPE/NeoX, `aclnnSwiGlu`/`Grad`, `aclnnRmsNorm`/`AddRmsNorm`/`AddLayerNorm`, `aclnnGroupedMatmulV5`, `aclnnDynamicQuantV2`, `aclnnQuantMatmulV5` |
| Layer 0 Mega & Serve (`mega_ops.py`) | registers all 13 `tensorplay.ops.mega` ops (CANN 9.2 `aclnn*`), `ACLGraph` (`tp.accelerator.Graph`), CANN VMM probe (`tensorplay.nn.cache`), and `tensorplay.serve.GraphRuntime` `"npu"` auto-backend |
| compiler (`backend="npu"`) | Stax Gen-3 + Triton-Ascend 3.6 kernel fusion + multi-shape ACLGraph cache (zero ONNX/ATC/pyACL dependencies) |
| distributed (HCCL & MC2) | async stream+event HCCL collectives + native A3 MC2 (`matmul_reduce_scatter`, `all_gather_matmul`, `matmul_all_reduce`) |
| profiling | per-operation device-time events and memory tracking |

## Where to read next

- [Installation](installation.md) — CANN 9.2+ requirements, environment variables, and verification
- [Fused kernels](ascendc.md) — optional Ascend C kernels and how to build them
- [Benchmarks](bench.md) — separate-process Ascend A3 head-to-head results vs `torch_npu 2.10.0.post7`
- [Silicon Bring-Up](silicon-bringup.md) — reproducible Ascend A2/A3 bring-up runbook, acceptance gates, and `tp_observability` evidence locking

The full operator list, ACLGraph/VMM/P2P/HCCL guide, and compatibility table
live in the [repository README](https://github.com/ohtensorplay/tensorplay-npu#readme).
