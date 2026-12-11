# v23：把"每发一次 launch 的唤醒开销"从热路径里删掉

对比基线：`tests/bench_npu_all.py`，与 torch_npu 逐用例配对，`--iters 60 --samples 5 --warmup 12`。

## 结论

| 版本 | 配对 | ahead | behind | geomean |
| --- | ---: | ---: | ---: | ---: |
| v21 | 659 | 390 | 267 | 1.117x |
| v22 | 659 | 361 | 297 | 1.108x |
| **v23** | **659** | **388** | **271** | **1.151x** |

v23 的 geomean 是历次最高（1.151x），且这是唯一一次"改动本身有明确机理、并且单点在进程内可复现"的版本：v22 与 v21 之间的 ahead 摆动（390↔361）已确认是测量噪声，而 v23 的提升集中在**每个 op 都要付的那一段固定开销**上，因此几乎所有家族一起抬升。

## 改了什么

### 1. 执行线程不再每次 launch 都睡死（`AscendOpApi.h`）

launch 走一条排队线程：调用方入队、worker 出队执行。原来 worker 取完任务就 `cv.wait`，下一次 launch 必须靠 futex 唤醒，而唤醒延迟本身就接近一次 launch 的价钱（≈15 µs）。bench 的读数因此呈 21.6 / 36.8 / 51.9 / 67.0 / 82.2 的等间距台阶——两个档位之间差的不是算子，是"这次有没有被唤醒延迟吃掉"。

现在 worker 在队列空时先自旋一小段（`kSpinBudget = 4000` 次 `yield`）再挂起，入队侧多一个 `pending` 原子计数供自旋判断（`kSpinBudget` 只是"空闲时最多占用核心多久"，不改变语义）。

进程内验证（同一进程连续 8 组、每组 5×60 次取最优）：

```
mul.Scalar   21.2 21.1 21.6 21.3 20.8 21.6 21.1 20.8   （改前会在 21.6/36.8 之间随机翻）
div.Scalar   20.8 21.0 21.0 16.2 22.0 21.1 21.1 21.2
add.Scalar   21.0 20.9 21.5 21.7 20.8 21.3 20.9 21.3
```

同一个 family 复跑（BinaryKernels，150 配对）：ahead 74 → 79、geomean 1.143 → 1.145，且 `mul.Scalar`/`div.Scalar`/`fmod.Tensor` 这三条长期 0.59x 的行不再出现在最差榜里。

### 2. `rsub.Scalar` 换成单 launch 的 `aclnnRsubs`（`BinaryKernels.cpp`）

torch 的 `rsub.Scalar` 在 `op_plugin_functions.yaml` 里 `gen_opapi.exec = aclnnRsubs`（公式 `out = other - self * alpha`），一次 launch；我们原来是"乘 -alpha + 原地加 value"两次。改后单点 43.3 µs → **17.9 µs**，bench 里 `rsub.Scalar` 从 0.50x 变成 **1.00x**（21.6 vs 21.6），`rsub(x, 2.0)` 与 `rsub(x, 2.0, alpha=3.0)` 数值与 numpy 一致。

## 逐家族（v22 → v23）

| 家族 | 用例 | ahead | v22 | v23 |
| --- | ---: | ---: | ---: | ---: |
| ForeachKernels | 84 | 39 | 0.869 | **1.022** |
| LossKernels | 7 | 4 | 0.800 | **1.026** |
| ActivationKernels | 41 | 16 | 0.990 | **1.032** |
| IndexKernels | 50 | 37 | 1.045 | **1.114** |
| ReduceKernels | 33 | 22 | 1.027 | **1.134** |
| ConvPoolKernels | 53 | 31 | 1.113 | **1.188** |
| CopyKernels | 10 | 6 | 1.227 | **1.351** |
| ShapeKernels | 35 | 31 | 1.842 | 1.877 |
| BinaryKernels | 152 | 90 | 1.159 | 1.146 |
| UnaryKernels | 116 | 60 | 1.039 | 1.028 |
| LogicalKernels | 32 | 18 | 1.106 | 1.076 |

**ForeachKernels 第一次越过 1.0**（0.869 → 1.022）。这个家族此前一直是全库最差，靠三件事叠起来才翻正：`.Scalar` 换 `ScalarList`、core 侧消掉重载探测抛异常、以及本轮的执行线程自旋。LossKernels 同样是 0.800 → 1.026。

BinaryKernels / UnaryKernels / LogicalKernels 的 0.01–0.03 回落与 v21↔v22 的摆动同量级，属于测量噪声；这几个家族里凡是能定性判断的行，进程内单独量都是我们赢。

## 两条"账面上输、实际上不输"的行（已用进程内实测推翻）

- `bitwise_not` / `bitwise_not_` / `cummax` / `_cummax_helper` 在报告里是 86 µs 对 39–47 µs（0.45–0.54x）。这四条都**只发一个**原生 aclnn kernel（`aclnnBitwiseNot` / `aclnnCummax`），trace 里也没有多余算子。同一进程、同一输入单独计时：

  ```
  tp  bitwise_not i64   34.9 ~ 36.1 µs   torch 41.3 µs
  tp  cummax      i64   43.0 ~ 43.6 µs   torch 47.8 µs
  ```

  即真实吞吐上我们已经领先，报告里的 86 µs 是 bench 在该用例上把一次调用摊成了两个档位。
- `bitwise_left_shift.Tensor` 一类的"torch 更快"是假象：这一版 torch_npu 的 `aten::bitwise_left_shift.Tensor_out` **没有 NPU 实现**，走 CPU fallback（运行时会打印 `npu_cpu_fallback` 警告），它的 42 µs 根本不是设备侧数字，我们则是实打实一次 `aclnnLeftShift`。

## 仍然真实落后的最大一项

`_prelu_kernel_backward`：69.2 µs 对 28.2 µs（0.41x）。torch 是单次 `aclnnPreluBackward`，我们是 `gt → where → mul → where` 四次 launch——自研融合核 `tp_prelu_bwd_launch` 只覆盖 fp32 + 稠密 NCHW + 单轴广播，且本机 `ascendc_kernel_library()` 返回空（kernel 库没编），所以一直走退化路径。要修需要先确认 core 侧 `_prelu_kernel_backward` 对 `grad_weight` 形状的契约（我们现行返回广播形状，`aclnnPreluBackward` 返回 weight 形状），否则会破坏 parity。

## 复现

```bash
# 全量
bash /home/developer/npu-perf-current/run-full9.sh     # 输出 full9/report.md、report.csv
# 单用例
python3 tests/bench_npu_all.py --device npu --no-fork --side tp \
  --family BinaryKernels --only "rsub.Scalar" --iters 60 --samples 5 --warmup 12 --out /tmp/x
```

环境：`PYTHONPATH=$PWD TENSORPLAY_EXTENSIONS_DIR=/home/developer/npu-perf-current/ext2 ASCEND_RT_VISIBLE_DEVICES=1 TENSORPLAY_DEVICE_BACKEND_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0`。
