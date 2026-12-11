# v21：SDPA 从"设备故障"到全面跑通并对齐，全量 ahead 390

本轮两件事：把 `scaled_dot_product_attention` 的四条真实 LLM 用例从"三条直接 AICore error"变成全部正确、全部与 torch 同档甚至更快；顺手修掉了一个会命中所有带 workspace 算子的执行器缓存缺陷。以下是结论、证据和还差什么。

## 一、SDPA：三个真因，全部落地

### 1. 参数个数错一位（三条用例崩溃的直接原因）

`aclnnPromptFlashAttentionV3` 的 `numHeads` 之前有 **9 个可选槽位**（pseShift、attenMask、actualSeqLengths、actualSeqLengthsKv、deqScale1、quantScale1、deqScale2、quantScale2、quantOffset2），我们只传了 8 个。`OpApi::run` 的函数指针类型是由**实参类型**推导的，少一个实参，后面所有位置整体左移一格：`heads` 落到 `quantOffset2`、`attentionOut` 落到 `innerPrecise`、workspace 指针落到 `attentionOut`。设备侧看到的就是一个非法 GM 地址，报的正是 `EZ9999 … MTE accesses an invalid GM address`。

修法：按头文件签名逐槽列出并注释（`FusionKernels.cpp` 的 `sdpa_flash`）。

### 2. fp32 被我们自己挡在融合路径之外

`aclnnFlashAttentionScore` 属于训练域接口，**支持 fp32**（它的 softmax 统计本来就是 fp32）。我们原来一句 `if (single) return nullopt` 把 fp32 全部推去做三段分解，于是 `sdpa fp32 4x16x1024x64` 一直吃 bmm+softmax+bmm：三段的实测分别是 249 + 605 + 314 µs，合计 1263 µs。打开融合后同一条降到 **689 µs → 493 µs**（torch 500 µs）。torch 的 `ScaledDotProductAttentionKernelNpuOpApi.cpp` 第一个分支的 dtype 条件里就写着 `at::kFloat`，它走的正是同一条路。

### 3. 执行器缓存重放"带 workspace 的计划"会让设备崩

这条才是最难看的：把上面两个问题都修好后，四条用例里仍有三条在第二次调用就 AICore error，而 `TP_NPU_EXEC_CACHE=0` 一关就全部正常、数值正确。定位过程：

- 缓存命中时拿回的是 `aclnn` 库自己存的 executor，它保存着构建那次调用的 workspace 地址与描述符；
- 即使把 workspace 做成"永不移动"（本轮试过：增长时只保留旧块、不 free），重放依然崩，说明这份计划本身跨调用就不能用；
- 于是规则改成：**带 workspace 的计划一律不重放**（`AscendOpApi.h`），并在首次发现 op 要 workspace 后置位，后续直接跳过 key 构造和 probe。

代价是这类算子每次都要重跑 tiling。实测 `avg_pool2d_backward` 因此从 1.99x 掉到 0.50x（99.5 µs vs 50.2 µs），这是本轮最明确的性能回退项，后面单列。

### 4. 顺带的两个小赚

- 因果掩码：`aclnnFlashAttentionScore` 在 `sparse_mode=2` 时要一并收到压缩后的上三角 flag（torch 每次都重建 2048×2048 的 `triu(ones)`），我们按 device 缓存一次复用；这是 causal 用例 1.12x 的主要来源。
- softmax 统计量（`[B,N,S,8]` fp32 两片）按 shape 缓存复用，省掉每次两次分配。

### 5. 入口选择：score 优于 PFA

中途曾把整条路径切到推理域 `aclnnPromptFlashAttentionV3`。同一进程交替测量的对比（µs）：

| 用例 | PFA | score | torch |
| --- | ---: | ---: | ---: |
| fp16 1×32×2048×128 | 690 | 559 | 571 |
| causal 同形状 | 558 | 427 | 451 |
| fp32 4×16×1024×64 | 1260（fp32 不被 PFA 支持，走分解） | 608 | 573 |
| mask fp16 1×32×2048×128 | 956 | 825 | 839 |

所以默认走 score；`TP_NPU_SDPA=pfa` 保留为开关。

### 6. 现在的 SDPA 成绩

同一进程内交替测量（每项取两轮最小值，避免机器负载漂移）：

| 用例 | tp | torch | 比值 |
| --- | ---: | ---: | ---: |
| sdpa fp16 1×32×2048×128 | 523.5 µs | 542.1 µs | 1.04x |
| sdpa causal fp16 1×32×2048×128 | 392.3 µs | 441.3 µs | 1.12x |
| sdpa fp32 4×16×1024×64 | 493.4 µs | 500.2 µs | 1.01x |
| sdpa mask fp16 1×32×2048×128 | 723.5 µs | 721.7 µs | 1.00x |
| aten schema 那条（fp32 1×3×8×8 + mask + dropout_p=1） | 157.4 µs | 160.4 µs | 1.02x |

四条 LLM 用例 parity 全部 pass（之前三条是 tp failed）。剩下唯一没拉开的是 mask 那条：两边都要对 2048×2048 的 bool mask 做一次 `logical_not`（4 MB 读+写，约 25 µs），torch 也付这笔钱，所以是平手；要压下去只能靠 mask 的版本计数（我们的 Tensor 目前没有 version counter），不能靠缓存指针，那是不安全的。

## 二、全量：658 配对，ahead 390，geomean 1.117x

- paired 658（parity pass）、ahead **390**、behind 267、tied 1、geomean **1.117x**
- 对照：v18 372/286/1.130x、v19 384/274/1.125x、v20 319/339/1.121x
- ahead 个数是本轮最高（比 v19 多 6，比 v20 多 71），geomean 落在同一噪声区间——这轮的收益集中在"中等耗时带"的翻面，不是某几条巨幅领先。

分层看还剩什么：

- **≥300 µs：11 条，全部 0.99–1.00x**。`_unique`/`_unique2`/`nonzero`/`unique_dim*`/`index_fill*`/`masked_select`，两边都停在 ~915 µs 的完成往返上，已无内核差异可挖。
- **<50 µs：544 条，中位 1.002x**。这一带基本追平。
- **40–100 µs：本轮最差的一簇**，`_prelu_kernel_backward` 0.41x、`_foreach_mul.List` 0.45x、`bitwise_not_` 0.46x、`avg_pool2d_backward` 0.50x、`_foreach_addcmul/div/mul/addcdiv.Scalar` 0.55x。共同点：我们固定比 torch 多 30 µs 左右（67 vs 37 µs、86.7 vs 39.9 µs），不是内核慢，是每一次调用的固定开销。

## 三、下一步（按性价比排序）

1. **`_foreach_*` 的固定 ~30 µs**：`AclArgs` 每次调用重建全部描述符，List 形态还要为每个元素建一个 `aclTensor`；`.Scalar` 形态本可以走 `aclnnForeach*Scalar` 的批量接口却仍在逐元素下发。这是 20 条左右 0.55x 的直接来源，归一化潜力最大。
2. **`bitwise_not_` / `avg_pool2d_backward` / `_prelu_kernel_backward` 的 86 µs 台阶**：三者同轮 torch 都落在 40–50 µs，且都是"带 workspace 的 op"——正是本轮缓存规则改动后重新暴露 tiling 的那批。要么给这类 op 找到可以安全重放的 tiling（比如把 aclnn 的 tiling 结果按 shape 自己缓存，而不是整个 executor），要么确认它们的 workspace 尺寸小到可以直接钉住、把 probe 恢复回来。
3. **mask 那条 SDPA 的 25 µs**：需要 Tensor 上的 version counter，属于框架侧改动，收益 1.00x→1.03x，优先级低。
4. 仍未动的既有缺陷：`_scaled_dot_product_attention_math` 在 dropout_mask 非 bool 时抛 `where condition must be a boolean tensor`（core 的 `AttentionComposite.h` 直接用 `where(*dropout_mask, …)`，需要 `ne(mask, 0)` 兜一层，属 core 侧 C++ 改动，需要重编 core）；`_transform_bias_rescale_qkv` 的 bench 输入本身不满足 `D % num_head == 0`，是坏输入而非实现问题。

## 四、口径与复现

- 全量：远端 `run-full7.sh`（`sed "s|/full7|/fullN|g"` 生成下一轮），每 family 两侧分别 `--no-fork --iters 60 --samples 5 --warmup 12`，`join_report.py` 汇总。
- LLM profile：`--profile llm --family LLM --only "<label>" --side tp|torch`，label 用名字不用算子名（`sdpa causal fp16 1x32x2048x128`，不是 `sdpa fp16 causal …`）。
- 交替 A/B 脚本：远端 `/tmp/sdpa_ab.py`（同进程内 tp/torch 各测两轮取最小），这是判断 SDPA 这种 500 µs 量级时唯一稳的口径；跨进程比较会在 ±10% 漂移。
