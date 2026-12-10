# NPU 算子优化 pass 3 —— 改动、归因与残差

## 结论先说

同一批次（同一台机、同一天、两侧各自起进程、逐族跑）的终版数据是
`report-v7`：**616 个可比对算子，302 领先 / 314 落后，geomean 1.097x**。
之前 `report-v3` 报过 397/222/1.162x，那是把本轮 tp 数字和上一轮的参考侧拼起来的，
参考侧那次测得偏慢；v5 起两侧同批次重跑，口径才一致。

两个要提醒的读数口径：
- **geomean 是稳定指标**（跨 session 在 1.09~1.10x），"领先数"不稳：
  616 行里有几十行落在 1.0x 附近 ±5% 的噪声带内，重跑一次领先数会摆动 ±40。
- 族内批量跑出来的小算子会偏悲观（见第四节），所以 `report-v6` 里对 Unary、
  Activation、Loss 三族补了单独进程的复测覆盖。

真正被本轮改动推进的是下面这些点，每一个都有前后对比数据；剩下落后的绝大多数
不是 kernel 算得慢，而是**每次下发固定十几微秒的 host 开销**，以及**库里没有对应的
融合入口**。

## 一、先修 bench：三处数据是假的

`tests/bench_npu_all.py` 里三个 bug 让"落后"名单虚高，修完后同一批算子直接翻身：

1. **前导下划线的算子拿不到形状规划**。`shape_plan` 用 `startswith` 匹配族名，
   `_adaptive_avg_pool3d` 这类带下划线的名字匹配不到空间族，被喂成 2 维 `(6,8)`，
   两侧都抛异常，于是这一行比的是异常处理耗时（tp 175µs vs torch 33µs 完全是假的）。
   改为去掉前导下划线再匹配。`_adaptive_avg_pool3d` 0.190x → 0.64x。
2. **所有 pool/upsample 的 backward 的 `grad_output` 形状错**。`self` 是
   `(1,3,6,6,6)` 但 `grad_output` 一直是泛型 `(6,8)`，CPU 参考拒绝后一路退到
   `reshape((1,3,8,8))`，"3D 池化 6→3"实际比成了"4D 池化 8→8"。改为按 `self`
   的空间维合成 `grad_output`。
3. **原地算子的 parity 被计时循环污染**。`time_calls` 对同一批张量重复执行 40 次，
   `mish_` / `selu_` / `hardsigmoid_` 的 parity 比的是"叠加 41 次"的结果，
   报 max|diff|=1.9、1e3、0.488。新增 `snapshot()` 在单次调用后立刻取值再进计时循环，
   parity 用该快照。修完后这批全部 pass，并重新计入可比对集合（601→618）。

## 二、kernel 改动与前后（均已 parity pass）

| 算子 | 之前 | 现在 | 做法 |
|---|---|---|---|
| `gcd` | 0.182x | **1.51x** | 支持类型补 int64（bench 合成的是 int64，原来只有 Int32/16 → 整族掉 host） |
| `gcd_` | 0.190x | **1.29x** | 同上；且目标与首操作数同址，直接把 `self` 当 `aclnnGcd` 输出，省掉 `strided_copy` |
| `_cummax_helper` | 0.283x | **1.23x** | 新 `cum_extreme_into()` 直写调用方给的 `values`/`indices`，省两遍 copy |
| `logcumsumexp` | 0.219x | **0.79x** | 原来是 log-space 并行扫描（宽 8 就 33 次下发）；PyTorch 语义只是"减最大值→exp→cumsum→log→加回"，约 8 发 |
| `_prelu_kernel` | 0.39x | **0.89x** | `channel_form` 从"仅 2 维"放宽到 `dim()>=2 && weight.numel()==sizes()[1]` |
| `l1_loss` / `smooth_l1_loss` / `soft_margin_loss` | 0.11x | **0.50x** 起 | int64 target 提升到浮点，不再掉 host；剩余差距是单发 aclnn 的固定开销 |
| `poisson_nll_loss` | 0.31x | **0.94x** | 同上，走 `loss_operands` |
| `margin_ranking_loss` / `hinge_embedding_loss` | — | **0.71x** | 同上 |
| `zeros_like` / `ones_like` | 0.52x | **1.16x / 1.17x** | 见下节：零填充不再用 `aclrtMemsetAsync` |
| `masked_fill` / `masked_fill.Scalar` | 0.55x | **0.63x / 0.63x** | 顺带受益于同一条零填充路径 |

## 三、两处系统性问题（本轮的最大发现）

### 1. `aclrtMemsetAsync` 在本环境一次约 34µs，比库里的填充算子慢 3 倍

实测：`tp.empty` 3.4µs、`fill_(0)` 10.8µs、`zeros` 37.9µs、`zeros_like` 34.8µs。
也就是说"清空一个张量"比"算一个逐元素 kernel"还慢。改为：
0 且连续 → `aclnnInplaceZero`；其余连续张量 → `aclnnInplaceFillScalar`（原来只对浮点开放，
整数/bool 的 `fill_` 也走 host staging）。结果：`zeros` 37.9→**15.6µs**、
`zeros_like` 34.8→**14.5µs**，在 tiny shape 上反过来领先 torch_npu 约 1.4x。

### 2. 分配器随碎片化劣化，把每个算子的开销抬高约 10µs

复现脚本：先测干净进程里的 `empty`/`asin`，再造 400 个不同形状的常驻张量 + 200 轮
分配/释放，再测一次。原始实现：`empty` 3.4→**13.6µs**，`asin` 15.9→**28.8µs**。
根因是每次分配都在线性扫描**全部 segment 的全部 block** 做 best-fit。

改为按 `(stream, 池类型)` 维护 `multimap<块大小, (segment, offset)>` 索引：
分配走 `lower_bound`，切分/合并/回收时同步维护，`release_cached` 后重建。
碎片化后 `empty` 13.6→**10.5µs**，`asin` 28.8→**25.9µs**；并用 300 个填充唯一值的
张量 + 随机释放六轮验证**无别名、内容不变**。

还没回到 3.4µs，说明除扫描之外还有别的定长开销（下一轮用 `aclrtMalloc` 计数定位）。

### 3. `TP_NPU_EXEC_CACHE` 仍然是负优化

同一批小算子开缓存后 `_adaptive_avg_pool2d` 46.6→51.3、`zeros_like` 45.1→52.0、
`scatter_add_` 159→183。代码里保持 opt-in 诊断开关，不默认打开。

## 四、残差 276 个的成因分类

| 类型 | 代表 | 说明 |
|---|---|---|
| 库里没有融合入口 | `_foreach_lerp*.ScalarList`、`fft_fft`/`fft_rfft` | 只能逐元素单发，或退回 CPU 参考侧本来就报错 |
| 需要 AscendC 自写融合 | `_prelu_kernel_backward`(0.37x，99.7/36.5µs)、`_upsample_nearest_exact1d`(0.44x)、`scatter_add_`(0.52x)、`scatter_.value`(0.52x)、`upsample_linear1d_backward`(0.51x) | 多下发 host 开销叠加，aclnn 无对应单发算子 |
| aclnn 内部定长开销 | `roll`、`cummin`、`logsumexp` | 单发也要 50~60µs，torch 同形状 30µs 左右 |
| bench 语义偏差 | `zeros`（`device=None` 时按 torch 语义就是 CPU） | 该行不应参与设备对比 |

一个重要的读表提醒：**族内批量跑出来的原地一元算子偏悲观**。同一份代码，
族内批量跑报 `sin_` 25.8µs / `exp2_` 38.8µs，单独进程复测只有 15.4µs / 15.1µs
（torch 11.7 / 12.5µs）。差的十几微秒就是上面第 2 条说的碎片化劣化，不是 kernel
属性——`sin_` 在干净进程里实测 11.4µs，已经快过 torch_npu。`report-v6` 这三族
（Unary / Activation / Loss）已用单独进程的复测覆盖，`sin_` 记为 0.76x、
`exp2_` 0.83x，而不是批量跑出来的 0.4x。

## 五、下一步优先级

1. 把分配器的碎片化开销压到 3~4µs（定位 `aclrtMalloc` 触发次数），这一项能同时
   抬升几十个小算子，收益最大且不依赖新算子。
2. 给 `_prelu_kernel_backward`、`_upsample_*`、`scatter_*`、`triplet_margin_loss`
   写 AscendC 融合核（多下发是它们的唯一瓶颈）。
3. 报告口径固定为"同批次两侧重跑"，不再跨 session 拼两半数据。


## 六、读了 torch_npu 的实现之后（本轮新增）

把 `Ascend/op-plugin` 源码拉到开发机（`/tmp/op-plugin-master`，6MB），逐个查了报告里
最差的那几个算子 PTA 到底怎么调：

| 算子 | torch_npu 的做法 | 我原来的做法 | 结论 |
|---|---|---|---|
| `scatter_add_` / `scatter_.src` / `scatter_.value` | 一次 `aclnnScatterAdd(self, dim, index, src, **self**)`，目标就是操作数本身 | 算出 dense 结果再 `strided_copy` 写回，3 次下发 + 一次分配 | **照抄**。179.8→87.1µs（1.07x，已在领先侧）、166.6→86.1（0.98x）、207.3→121.9（0.88x） |
| `_prelu_kernel_backward` | `weight.reshape(-1)` → `aclnnPreluBackward` → `grad_weight.reshape(weight_shape)`，一次下发 | gt + 两次 mul + 两次 where，5 次下发（99.7µs） | **不照抄**。实测 torch_npu 返回 `(1,4,1,1)`（逐通道求和），而 aten/CPU 参考是 `(2,4,5,5)`（广播不归约）；`allclose=False`。它那 32.3µs 是靠与 aten 语义不一致换的，照抄会直接 parity fail |
| `_upsample_nearest_exact1d` | 也是一次 `aclnnUpsampleNearestExact1d(self, output_size, scales, out)`，参数形态和我一致 | 同 |
| | | 试过只传 1 维 output_size（PTA 传的就是 1 个元素），72.1→79.7µs，无收益，已回滚 | 剩下的 40µs 差距在 aclnn 内部，不是下发次数 |
| `_foreach_mul.Scalar` | `aclnnForeachMulScalarV2(tensors, scalar, result)`，整表一次 | 同样走 `ForeachMulScalarV2`，且放行混形状 | 分解方式一致，差在下发/取参的开销 |

由此得到一个对"全量超越"目标很关键的判断：**torch_npu 的快，一半来自更少的 host 往返，
一半来自它敢在语义上偏离 aten。** 我们这边的 parity 判据是对 aten 参考算的，
凡是靠偏离语义换来的时间都不该算进"落后"——`_prelu_kernel_backward` 就是典型，
它在与 aten 同语义的前提下已经接近 aclnn 单发能给的极限（把 grad_input 改单发、
grad_weight 用 3 发只能到约 80µs，即 0.45x，剩余部分是算子本身的固定开销）。
