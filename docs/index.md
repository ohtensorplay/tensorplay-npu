# tensorplay-npu

[![PyPI](https://img.shields.io/pypi/v/tensorplay-npu)](https://pypi.org/p/tensorplay-npu)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/ohtensorplay/tensorplay-npu/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)

This manual is also published at <https://www.tensorplay.cn/docs/backends/npu/>,
beside the core reference.

**Huawei Ascend NPU backend for [TensorPlay](https://github.com/lexing-2026/TensorPlay)** —
a native, out-of-tree device backend that makes TensorPlay run on Ascend NPUs
through the CANN runtime and the Ascend operator library.

```python
import tensorplay as tp
import tensorplay_npu            # compiles the native part on first load

x = tp.randn(64, 64, device="npu")
y = (x @ x).relu().sum()
print(y.item())
```

## How it fits together

| Layer | What it does |
| --- | --- |
| memory | caching allocators over `aclrtMalloc`, device and pinned host |
| operators | single-operator `aclnn` calls, one launch per operator where the library allows it |
| fused kernels | optional Ascend C kernels that do several steps in one device pass |
| graph | `tensorplay.compile(model, backend="npu")` through ONNX and ATC |
| profiling | device-time events around each operation |

## Where to read next

- [Installation](installation.md) — requirements, the toolkit, and the two-minute check
- [Fused kernels](ascendc.md) — why they are optional, and how to build them
- [Benchmarks](bench.md) — the paired comparison against `torch_npu`, per round

The full operator list, the layout rules, the stream and memory model, and the
compatibility table are in the
[repository README](https://github.com/ohtensorplay/tensorplay-npu#readme).
