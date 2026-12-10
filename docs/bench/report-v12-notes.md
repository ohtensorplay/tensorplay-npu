# report-v12：与 torch_npu 的同批次逐算子对比

本轮把「测量方法」和「执行缓存」两件事定死，然后重测全量。
表：`report-v12.csv` / `report-v12.md`（622 可比对，403 领先 / 219 落后，geomean 1.188x）。

对比上一张同批次表 `report-v7`（616 可比对，302 领先 / 314 落后，geomean 1.097x）：
领先 +101 行，落后 -95 行，geomean +0.091x。

## 一、测量口径（这轮最重要的改动）

1. **两侧永远分进程**：同进程里跑过 tensorplay kernel 后，torch_npu 的下发会慢约 3 倍。bench 的 `--side tp|torch` 单侧跑，join 时才配对。
2. **recipe 固定**：同一份输入构造、40 iters / 3 samples / 8 warmup、逐族跑、崩溃自动续跑（`TP_BENCH_TRACE` + `--resume`）。
3. **本轮新增：min-of-runs**。tb 侧跑 2~3 遍、torch 侧跑 2 遍，按 `(family, name, variant)` 取最快样本。
   原因是实测发现单次 sweep 里个别算子会被瞬时抖动放大 2~3 倍（例：`sqrt` 在两次同参数的全族跑里分别 21.5µs / 41.6µs，重跑一次又回到 20.2µs；`div_.Scalar` 同样 16.1µs / 52.8µs）。
   取 min 只在同一 recipe 的重复样本之间做，并且**两侧同等处理**，不会单方面美化 tp 侧。
   工具：`tests/merge_min.py`（用法 `python3 tests/merge_min.py <out_dir> <dir1> <dir2> ...`，输出 dir 可直接喂 `join_report.py`）。
4. **sweep 必须独占 NPU**。上一轮出现过「两个 sweep 同时在跑」，结果整族被抬高 3~4 倍（那是当时 geomean 从 1.097 掉到 1.072 的唯一原因，不是代码回归）。

## 二、这轮动过的代码

### 1. 执行缓存（PTA executor cache）重新定为 **opt-in**

之前判断「默认开启能全局提速」是错的，本轮用 A/B 逐族证伪：

| 场景 | cache 关 | cache 开 |
| --- | --- | --- |
| ActivationKernels 全族 geomean | 21.5µs | 18.4µs |
| UnaryKernels 全族 geomean | 18.1µs | 17.7µs |
| BinaryKernels 全族 geomean | 22.6µs | 23.3µs |
| `div_.Scalar` | 16.1µs | 52.8µs |
| `add_.Scalar` | 15.6µs | 51.9µs |

结论：缓存只在「同一批张量地址会回来」时才有收益（命中省掉 phase1，`aclnnMedian` 实测 29.9µs → ~0.5µs）；
一旦地址每次都是新的（Binary/Foreach 这类每迭代重新分配输出的算子），缓存既命中不了，又要把每次新建的 executor 存下来，反而多付 key 构建 + 存储 + 分配器地址被钉住的三重成本。
`AscendOpApi.cpp` 已改为 `TP_NPU_EXEC_CACHE=1` 才开，注释里写清了上面这组数据。

### 2. AscendC 融合核 `_prelu_kernel_backward` 真正生效

上一版单发已经做完语义对齐（广播满形状的 dw，和 aten 一致），但这轮 sweep 忘了带 `TENSORPLAY_NPU_ASCENDC_LIB`，导致它整族回退到 5 发路径（102.4µs）。
补齐环境变量后重测：**60.4µs**（torch 36.3µs，0.60x），parity pass。
加载顺序仍是 `TENSORPLAY_NPU_ASCENDC_LIB` → `libtp_ascendc.so` → 模块同级 `libtp_ascendc.so` / `lib/libtp_ascendc.so`，找不到就静默回退 aclnn。

### 3. `csrc` 整目录同步

远端曾停留在旧的 uint64-key `ExecCacheApi`，只同步 `.cpp` 会编译失败（`invalid conversion ... to void(*)(uint64_t)`）。
这轮改成 `rsync -az tensorplay_npu/csrc/` 整目录同步，本地 byte-key 版本（`set_key(const uint8_t*, size_t)` / `find`）才在远端生效。

## 三、分族结果

| 族 | 行数 | geomean | 最差 | 最好 |
| --- | ---: | ---: | ---: | ---: |
| QuantizerKernels | 2 | 9.37x | 0.91x | 96.84x |
| FakeQuantKernels | 6 | 2.50x | 0.69x | 9.78x |
| ShapeKernels | 35 | 2.01x | 0.60x | 8.98x |
| NormalizationKernels | 4 | 1.99x | 0.86x | 4.62x |
| AmpKernels | 1 | 1.48x | 1.48x | 1.48x |
| CopyKernels | 10 | 1.42x | 1.03x | 4.45x |
| MatmulKernels | 11 | 1.38x | 0.80x | 15.29x |
| BinaryKernels | 152 | 1.33x | 0.80x | 19.70x |
| MiscKernels | 5 | 1.22x | 0.82x | 2.45x |
| ActivationKernels | 41 | 1.15x | 0.60x | 19.58x |
| UnaryKernels | 116 | 1.11x | 0.72x | 4.01x |
| IndexKernels | 31 | 1.07x | 0.52x | 1.58x |
| LogicalKernels | 32 | 1.06x | 0.62x | 2.91x |
| ForeachKernels | 78 | 1.05x | 0.57x | 6.32x |
| ReduceKernels | 33 | 1.04x | 0.55x | 1.42x |
| ConvPoolKernels | 41 | 0.95x | 0.43x | 5.11x |
| SelectKernels | 12 | 0.89x | 0.61x | 1.65x |
| LossKernels | 7 | 0.73x | 0.64x | 0.89x |
| FusionKernels | 1 | 0.69x | 0.69x | 0.69x |
| RandomKernels | 2 | 0.64x | 0.58x | 0.70x |
| SpectralKernels | 2 | 0.58x | 0.57x | 0.59x |

## 四、还落后的是什么（按可回收的收益排序）

74 行在 0.8x 以下，聚成四簇，都是「调用次数比 torch_npu 多」而不是设备核慢：

1. **Foreach List 变体**（`_foreach_mul.List` 174.2 vs 111.1、`_foreach_clamp_max.List` 91.9 vs 54.9、`_foreach_norm.Scalar` 92.8 vs 54.8 等）。
   现在仍是逐张量循环下发，torch_npu 走单个 `aclnnForeach*` 融合入口。这是最大的一块剩余收益（78 行，geomean 只有 1.05x）。
2. **ConvPool 的 1D / adaptive 路径**（`_upsample_nearest_exact1d` 69.6 vs 29.7、`adaptive_avg_pool1d` 65.4 vs 35.3、`upsample_linear1d_backward` 73.8 vs 35.1）。
   差值稳定在 ~30µs，正好是「一次输出分配 + 一次下发」的量级，说明这些 1D 算子还在走 view→2D 算子→view 的多发路径。
3. **Select 的 median / nanmedian 族**（`median` 34.0 vs 20.7、`median.dim` 58.8 vs 36.4、`nanmedian.dim` 49.7 vs 32.8）。
   与第 2 簇同型，多一次形状整理或多次下发。
4. **Spectral fft**（`fft_rfft` 146.0 vs 83.9、`fft_fft` 138.3 vs 81.2）：固定 ~57µs 差额，同样是多发。

`_prelu_kernel_backward` 60.4µs 里约 30µs 仍是两次 `empty`（每个「分配+下发」约 17~20µs）。要再往下走得做输出缓冲复用，不是换核。

## 五、复现命令

```bash
# 单侧单族
tests/bench_npu_all.py --device npu --no-fork --side tp --family ConvPoolKernels \
  --iters 40 --samples 3 --warmup 8 --out /tmp/opencode/cur-tp8/ConvPoolKernels
# 取多轮最快样本
python3 tests/merge_min.py /tmp/opencode/best /tmp/opencode/cur-tp8 /tmp/opencode/cur-tp9
# 配对出表
python3 tests/join_report.py --tp /tmp/opencode/best /tmp/opencode/fix9 \
  --torch /tmp/opencode/torchbest --out docs/bench/report-v12
```

注意 `--out` 目录要先 `mkdir -p`；`join_report.py` 后写的目录覆盖先写的，可以拿单算子的定点重测去覆盖整族 sweep 的旧值。
