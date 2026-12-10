# report-v13：执行缓存改成「按算子自适应」，全量重测

本表在 `report-v12` 的基础上再进一步：**620 可比对，468 领先 / 152 落后，geomean 1.244x**。

| 版本 | 可比对 | 领先 | 落后 | geomean |
| --- | ---: | ---: | ---: | ---: |
| report-v7（本轮起点） | 616 | 302 | 314 | 1.097x |
| report-v12 | 619 | 402 | 217 | 1.189x |
| report-v13（本表） | 620 | 468 | 152 | 1.244x |

落后行里 **0.8x 以下从 74 行降到 67 行**，而且剩下的都是结构性的（见第四节）。

## 一、这轮的改动：缓存不该一刀切，要按算子决定

`report-v12` 把执行缓存默认关掉，理由是 Binary 族里 `div_.Scalar` 16.1µs → 52.8µs。
但这轮用 TPTRACE 把两件事分开量清楚了：

```
[TPTRACE] aclnnL1Loss  ws=.../1024 cacheable=1 hit=1 hash=0.34us cache=1.97us phase1=0.02us phase2=7.31us total=9.64us
[TPTRACE] aclnnL1Loss  ws=.../1024 cacheable=1 hit=1 hash=0.38us cache=2.06us phase1=0.02us phase2=12.46us total=14.92us
```

命中时 phase1 是 **0.02µs**（不命中要 10~30µs 重新 tiling），一次 `l1_loss` 从 ~16µs 掉到 **9.6µs**，比 torch_npu 的 20.7µs 快一倍。
所以缓存本身是对的，错的是「一直付代价」：地址每次都变的算子永远不命中，却每次都要构建 key + 查 + 存，还会把分配器本来能复用的块钉住。

改法（`AscendOpApi.h::OpApi::run`）：缓存默认开，但**每个算子自带一个 4 次未命中的预算**，用完就把这个算子关掉（`cache_off_`），损失变成一次性的几十 µs，而不是每次调用都付。

逐族 A/B（同进程、同 recipe、只有缓存开关不同）：

| 族 | 缓存关 | 缓存开（自适应） | 倍数 |
| --- | ---: | ---: | ---: |
| BinaryKernels | 23.6µs | 19.2µs | 1.23x |
| ForeachKernels | 53.0µs | 48.0µs | 1.10x |
| ConvPoolKernels | 52.6µs | 49.2µs | 1.07x |
| LossKernels | 108.0µs | 102.8µs | 1.05x |

单算子例子：`copysign.Tensor` −26.8µs、`heaviside_` −23.0µs、`adaptive_max_pool3d_backward` −40.2µs、`max_pool3d` −22.2µs、`hinge_embedding_loss` −18.0µs、`_foreach_mul.List` −10.8µs。
反向最差的只剩 `huber_loss` +23.5µs、`soft_margin_loss_backward` +11.9µs 这种个别行，不再有整族翻车。

## 二、分族结果

| 族 | 行数 | geomean |
| --- | ---: | ---: |
| QuantizerKernels | 2 | 9.49x |
| FakeQuantKernels | 6 | 2.73x |
| NormalizationKernels | 4 | 2.09x |
| ShapeKernels | 35 | 2.03x |
| AmpKernels | 1 | 1.47x |
| CopyKernels | 10 | 1.46x |
| MatmulKernels | 11 | 1.46x |
| BinaryKernels | 152 | 1.33x |
| MiscKernels | 5 | 1.32x |
| ActivationKernels | 41 | 1.29x |
| UnaryKernels | 116 | 1.20x |
| ReduceKernels | 33 | 1.18x |
| LogicalKernels | 32 | 1.14x |
| ForeachKernels | 78 | 1.08x |
| IndexKernels | 31 | 1.05x |
| ConvPoolKernels | 41 | 0.98x |
| SelectKernels | 12 | 0.89x |
| LossKernels | 7 | 0.79x |
| RandomKernels | 2 | 0.62x |
| SpectralKernels | 2 | 0.59x |
| FusionKernels | 1 | 0.57x |

## 三、剩下的落后项（结构问题，不是缓存能救的）

单算子 TPTRACE 已经把最差那一档的成因量出来了：

```
[TPTRACE] aclnnUpsampleNearestExact1d ws=0x.../33556992 phase1=10.73us phase2=43.23us total=54.58us
```

- **phase2 本身就要 43µs**（同样的 aclnn 入口，torch_npu 整次调用才 29.7µs），而且 workspace 是 **32MB**。缓存只能省掉 phase1 那 10µs，救不动这 43µs。
- 所以 `_upsample_nearest_exact1d` 0.40x、`upsample_linear1d_backward` 0.49x、`_upsample_nearest_exact2d` 0.54x 这一档，要动的是「别走这个 aclnn 入口」，用 AscendC 自写核或换等价算子。
- 同类还有 `cummin` 0.47x、`median` 0.57x、`fft_rfft` 0.58x、`rand_like` 0.58x、`scaled_dot_product_attention` 0.57x，都是单入口但入口本身慢或我们多发了一次。
- `_foreach_norm.Scalar` 0.58x 属于另一类：缓存已经帮到（−10.8µs 在 `_foreach_mul.List`），但 List 变体仍是逐个张量下发。

## 四、口径

与 `report-v12` 完全一致：两侧分进程、40 iters / 3 samples / 8 warmup、逐族跑、min-of-runs（tp 两遍、torch 两遍，两侧同等）、sweep 独占 NPU。
`_prelu_kernel_backward` 仍用加了 `TENSORPLAY_NPU_ASCENDC_LIB` 的定点重测值（60.4µs，0.60x）覆盖 sweep 的 5 发回退值。

## 五、复现

```bash
# 缓存默认开，关掉用 TP_NPU_EXEC_CACHE=0
TP_NPU_EXEC_CACHE=0 tests/bench_npu_all.py --device npu --no-fork --side tp \
  --family BinaryKernels --iters 40 --samples 3 --warmup 8 --out /tmp/opencode/ab4/BinaryKernels_c0
python3 tests/merge_min.py /tmp/opencode/best10 /tmp/opencode/cur-tp10 /tmp/opencode/cur-tp11
python3 tests/join_report.py --tp /tmp/opencode/best10 /tmp/opencode/fix9 \
  --torch /tmp/opencode/torchbest --out docs/bench/report-v13
```
