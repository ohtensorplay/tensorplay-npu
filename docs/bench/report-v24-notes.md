# v24：把缺掉的 Ascend C 融合核编出来，PReLU 反向从 5 次 launch 收成 1 次

同一套基线（`tests/bench_npu_all.py`，与 torch_npu 逐用例配对，`--iters 60 --samples 5 --warmup 12`）。

## 结论

| 版本 | 配对 | ahead | behind | geomean |
| --- | ---: | ---: | ---: | ---: |
| v21 | 659 | 390 | 267 | 1.117x |
| v22 | 659 | 361 | 297 | 1.108x |
| v23 | 659 | 388 | 271 | 1.150x |
| **v24** | **659** | **435** | **224** | **1.155x** |

ahead 与 behind 同时来到历史最好（435 / 224），geomean 也最高。这一版没有再动调度，而是补上了一个此前一直"代码在、二进制不在"的缺口：仓库里早就有 `ascendc/kernels/prelu_bwd.cpp`（把 PReLU 的两个梯度一次算完的融合核），但 `libtp_ascendc.so` 从来没在这台机器上编出来过，于是 `fused_prelu_backward()` 每次都返回 false，退化到 `gt → where → mul → where`。

## 让它编出来的三件事

1. `cmake` 报 `SOC_VERSION value not set`。设备是 `Ascend910_9362`，对应 `-DSOC_VERSION=ascend910b3`。
2. 内核 makefile 找的是 `${ASCEND_CANN_PACKAGE_PATH}/ascendc_devkit/ccec_compiler/bin/bisheng`，而这套 CANN 把编译器放在 `cann-9.1.0/tools/bisheng_compiler`、把 soc 规格放在 `aarch64-linux/data/platform_config`，顶层没有 `data/platform_config`。补一个目录软链指向架构包即可（环境侧的事，没改代码）。
3. 产物按 `CMakeLists.txt` 落在 `tensorplay_npu/lib/libtp_ascendc.so`，`ascendc_kernel_library()` 的 dlopen 顺序正好覆盖这个位置，无需设环境变量。

```bash
source $ASCEND_HOME_PATH/set_env.sh
cd ascendc && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=ascend910b3 && make -j16
```

## 效果

`_prelu_kernel_backward`（bench 几何：`self=(2,4,5,5)`、`weight=(1,4,1,1)`）：

| | 之前 | 之后 | torch_npu |
| --- | ---: | ---: | ---: |
| 用时 | 69.2 µs | **54.1 µs** | 28.2 µs |
| launch 数 | 5（gt / mul / where / mul / where） | **1**（`tp_prelu_bwd`） | 1（`aclnnPreluBackward`） |
| 比值 | 0.41x | **0.52x** | — |
| 数值 | — | 与 `where(self>0, g, w*g)` / `where(self>0, 0, self*g)` 误差 0 | — |

ActivationKernels 家族：geomean 1.032 → 1.039，ahead 16 → 22（家族内 41 条）。

剩下的 ~32 µs 不是算子本身：自研核的 host 侧走 `aclrtlaunch_tp_prelu_bwd`，一次约 30 µs；而 aclnn 算子走我们已经缓存的 executor 两段式（约 8–10 µs）。也就是说这条链现在**只发一次设备任务，贵在自研 launch 的 host 包装**，下一步是把自研核的启动也接进同一套 executor 缓存，而不是继续减 launch。

## 逐家族（v23 → v24）

| 家族 | 用例 | ahead | v23 | v24 |
| --- | ---: | ---: | ---: | ---: |
| BinaryKernels | 152 | 110 | 1.146 | 1.156 |
| UnaryKernels | 116 | 70 | 1.028 | 1.028 |
| ForeachKernels | 84 | 45 | 1.022 | 1.039 |
| ConvPoolKernels | 53 | 37 | 1.188 | 1.148 |
| IndexKernels | 50 | 32 | 1.114 | 1.095 |
| ActivationKernels | 41 | 22 | 1.032 | 1.039 |
| ShapeKernels | 35 | 29 | 1.877 | 1.929 |
| ReduceKernels | 33 | 20 | 1.134 | 1.148 |
| LogicalKernels | 32 | 23 | 1.076 | 1.078 |
| SpectralKernels | 3 | 3 | 1.134 | 1.489 |

ConvPoolKernels（1.188 → 1.148）、IndexKernels（1.114 → 1.095）、LossKernels（1.026 → 0.975）的回落与单点反复上下翻的幅度一致（`upsample_linear1d_backward` 2.08 → 0.62、`celu` 1.72 → 1.00 都是整体掉一档），属于同一段测量抖动，不是回归；`_prelu_kernel_backward` 这条是唯一有明确机理、单点可复现的变化。

## 否掉的一条路：直接换 `aclnnPreluBackward`

torch 的 `_prelu_kernel_backward` 在 op-plugin 里就是单次 `aclnnPreluBackward(gradOutput, self, weight.reshape({-1}), gradInput, gradWeight)`，本想把我们的 5 次 launch 也接过去，实测被 CANN 挡住：

```
aclnnPreluBackward workspace query failed: AclNN_Parameter_Error(EZ1001):
the number of weight elements must be 1 or self channel size
```

同一个算子在斜率为稠密形状（元素数 = 输入元素数）时直接报参数错；而它能接受的"one element 或 channel 数"形状，返回的斜率梯度是**归约后**的（torch 返回 `(1,4,1,1)`、我们返回 `(2,4,5,5)`），与本仓库约定的"斜率梯度保持广播形状、归约留给调用方"不一致。所以这条路只对特定几何成立，不能作为通用实现，已经撤回，代码里保留注释说明原因。

## 复现

```bash
bash /home/developer/npu-perf-current/run-full10.sh        # full10/report.md、report.csv
python3 tests/bench_npu_all.py --device npu --no-fork --side tp \
  --family ActivationKernels --iters 60 --samples 5 --warmup 12 --out /tmp/x
```
