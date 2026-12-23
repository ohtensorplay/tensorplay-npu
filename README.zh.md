<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/npu-lockup-white.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/npu-lockup.png">
    <img src="docs/images/npu-lockup.png" alt="Ascend" width="420">
  </picture>
</p>

<h1 align="center">tensorplay-npu</h1>

**[TensorPlay](https://github.com/bluemoon-o2/TensorPlay) 的华为昇腾 NPU 原生加速后端** —— 隶属
[TensorPlay Mega](https://www.tensorplay.cn/zh-CN/) 开放全栈（轻装上阵，直抵前沿），通过
CANN 运行时与昇腾算子库让 TensorPlay 流畅运行在昇腾 NPU 上。

```python
import tensorplay as tp
import tensorplay_npu            # 首次加载时编译原生部分

x = tp.randn(64, 64, device="npu")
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

## 简介

TensorPlay 为框架之外的加速器预留了一个设备槽位（`PrivateUse1`）。本包为华为
昇腾 NPU 填充该槽位：

- 内存来自昇腾运行时，通过**缓存分配器**管理；
- 算子以**算子库调用**（单算子 `aclnn` 接口）在设备上执行；
- 尚未提供 NPU 内核的算子会通过通用 fallback 在**主机**上运行，因此模型从一开始
  就能端到端跑通；
- 在 TensorPlay 中设备名写作 `"npu"`（`tp.ones(3, device="npu")`）。

同一个包还带有**图后端**：`tensorplay.compile(fn, backend="npu")` 将被捕获的
区域经由昇腾图引擎编译为离线模型，并在 NPU 上执行，详见
[图编译](#图编译ascend)。

原生源码随 wheel 一起分发，首次加载时针对已安装的 CANN 工具链编译，并缓存在
`~/.cache/tensorplay_extensions` 下。

## 安装

### 依赖

- 一块安装好驱动与固件的华为昇腾 NPU（`npu-smi info` 能看到卡）；
- **CANN 工具链**（运行时、编译器与算子库，安装方法见昇腾官方文档）；`npu`
  图后端还会用到工具链自带的 **ATC** 转换器及其 AscendCL Python 绑定
  （`import acl`）；
- 在同一环境中安装 TensorPlay（`pip install tensorplay`）。

### 环境变量

```bash
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.0   # CANN 安装路径
export LD_LIBRARY_PATH=$ASCEND_TOOLKIT_HOME/lib64:$LD_LIBRARY_PATH
```

### 安装本包

```bash
git clone https://github.com/ohtensorplay/tensorplay-npu.git
cd tensorplay-npu
pip install .            # 或: pip install -e .
```

当 `$ASCEND_TOOLKIT_HOME` 存在工具链时，`import tensorplay` 会通过
`tensorplay.backends` 入口点自动加载本后端。也可以显式加载：

```python
import tensorplay_npu
tensorplay_npu.load()
```

### 验证安装

```python
import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()
a = tp.randn(2, 3, device="npu")
print((a.abs().sum()).cpu().item())   # 需要在昇腾 NPU 上运行
```

## 快速开始

```python
import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()
tp.manual_seed(0)

x = tp.randn(256, 256, device="npu")
w = tp.randn(256, 256, device="npu")

y = x @ w                # 原生矩阵乘
z = y.relu().softmax(-1) # 激活与归约
loss = z.sum()
loss.backward()          # autograd 在后端上正常工作

print(z.cpu().shape, float(loss.cpu()))
```

## 支持的算子

后端在设备上原生实现以下热路径：

| 类别 | 算子 |
| --- | --- |
| 内存 | `empty`、`*_like`、`empty.memory_format`、`zeros`/`ones`/`full` 及其 `*_like` 形式、`eye`、`arange`、`linspace`、`logspace`、`copy_`（主机/设备、类型转换、广播）、`fill_`、`zero_`、`clone`、`contiguous`、`item` |
| 逐列表 | `_foreach_add`/`sub`/`mul`/`div`（标量、列表、张量形式，含原地）、`_foreach_addcmul`/`addcdiv`、`_foreach_sqrt`/`neg`/`zero_`、`_foreach_maximum`/`minimum` 与 `_foreach_pow`（均含原地）、一元组（`_foreach_abs`/`acos`/`asin`/`ceil`/`cos`/`cosh`/`erf`/`erfc`/`exp`/`expm1`/`floor`/`frac`/`lgamma`/`log`/`log1p`/`log10`/`log2`/`reciprocal`/`round`/`rsqrt`/`sigmoid`/`sign`/`sin`/`sinh`/`tan`/`tanh`/`trunc`，均含原地）、`_foreach_clamp_min`/`clamp_max` 别名、`_foreach_lerp`（标量、列表、常量列表形式，含原地）、逐张量全轴归约的 `_foreach_norm`/`powsum`，、`_foreach_mm`、`_foreach_copy`（拥有与原地形式）、混合精度扫描 `_amp_foreach_non_finite_check_and_unscale_` 与逐张量最大值的 `_foreach_max` |
| 二元 | `add`/`sub`/`mul`/`div`（广播、原地、标量形式）、`pow`（张量-标量）、`maximum`/`minimum`、`fmax`/`fmin`、钳位族、`logaddexp`/`logaddexp2`、`xlog1py`、`xlogy`（张量、标量在左、标量在右及原地形式）、`addr`、`heaviside`（含原地）、`rsub`（张量与标量形式）、带取整模式的除法（`trunc` 或 `floor`），以及 `divide`/`true_divide`/`multiply`/`subtract`/`arctan2` 等旧拼写（含原地），钳位族的 `clip_` 旧拼写 |
| 一元 | `exp`、`log`、`sqrt`、`rsqrt`、`neg`、`abs`、`relu`、`sigmoid`、`tanh`、`silu`/`swish`、`gelu` 及其反向内核，另有 `exp2`/`frac`/`reciprocal`/`erfinv`/`sgn`、`square`、`lgamma`、`digamma`、`signbit`、`ndtri` 与 `angle`、`negative`/`absolute`、反三角与反双曲的旧拼写（`arccos`、`arcsin`、`arctan`、`arccosh`、`arcsinh`、`arctanh`）以及 `deg2rad`/`rad2deg`、每个逐元素算子的原地形式、`logit` 及反向、`nan_to_num`（含原地）、`gelu` 与 `logit` 的原地形式 |
| 激活 | `elu`、`celu`、`leaky_relu`、`mish`、`selu`、`relu6`、`hardsigmoid`、`hardswish`、`hardtanh`、`threshold`、`softplus`、`softshrink`、`hardshrink`、`rrelu_with_noise` 及其反向与原地形式，以及经它取样的 `rrelu` 组合实现 |
| 逻辑 | `logical_and`/`or`/`xor`/`not`（含原地）、`bitwise_and`/`or`/`xor` 与左右移位（张量、标量及标量对张量形式，含原地）、`bitwise_not`、`isfinite`、`isnan`、`isinf`、`isposinf`/`isneginf`、`isclose`、`all`/`any`、`where`（张量形式与带标量伙伴的形式）、`masked_fill`（常量或张量填充值，含原地）、`masked_scatter`（含原地） |
| Blas | `mm`、`addmm`、`bmm`、`matmul`、`linear`（原地读转置）、`mv`、`addmv`、`addmm`/`addbmm`/`baddbmm`（含原地）、`dot`、`vdot`、`ger`、`inverse`、`slogdet`、`linalg_cholesky` 与 `cholesky`（两种三角）、`linalg_cholesky_ex`（带抛出检查）、`cholesky_solve` 与 `cholesky_inverse`（按因子求解）、`matrix_power`/`linalg_matrix_power`（正负指数）、`linalg_qr`（reduced、complete 与只求因子三种模式）、`svd`（含或不含正交因子）、`linalg_svd`/`linalg_svdvals`、`triangular_solve`（含转置与单位三角开关）、`linalg_cross` 与隐式轴的 `cross`、`outer`、`inner` 与 `kron` |
| 卷积与采样 | `conv1d`、`conv2d`、`conv3d`、`_conv_depthwise2d` 及按秩选择的 `convolution` 及其 `convolution_overrideable` 拼写（含各自对输入、权重与偏置的梯度）、转置形式及其对输入、权重与偏置的梯度、1 维、2 维和 3 维的 max/average/adaptive 池化（max 与 adaptive-max 池化含窗口索引及反向）、2 维和 3 维 max 反池化及其反向、1 维/2 维/3 维上采样（最近邻、精确最近邻、线性、三线性、双三次）及反向、`embedding` 及反向、2 维和 3 维 `grid_sample` 及反向、`im2col`/`col2im`、`unfold_backward` |
| 损失 | `smooth_l1_loss`、`l1_loss`、`soft_margin_loss`、`kl_div`、`binary_cross_entropy`（普通、带权、logit 融合）及其对各操作数的梯度、smooth-L1 与均方误差反向、`multilabel_margin_loss_forward` 及交叉熵 / `nll_loss` 族 |
| 注意力 | `scaled_dot_product_attention`（普通、因果、布尔或加性掩码、分组查询头，以及自定义缩放） |
| 归一化 | `rms_norm`（含 `_fused_rms_norm` 及其反向）、`layer_norm`、`layer_norm_backward`、`native_layer_norm` 及反向、`instance_norm` 及反向、`batch_norm` / `native_batch_norm`、`batch_norm_backward` 及其训练接口（`batch_norm_stats`、`batch_norm_elemt`、`batch_norm_gather_stats_with_counts`、`native_batch_norm_backward`、`batch_norm_backward_reduce`、`batch_norm_backward_elemt`）、`group_norm` / `native_group_norm` 及反向、`nll_loss` / `nll_loss_forward` / `nll_loss_backward`（channel-first 1–5 维）、`renorm`（含原地）、`embedding_renorm_` |
| 量化 | `quantize_per_tensor` 与 `quantize_per_channel`、按张量或按单一轴读取 scale/zero point 的仿射拼写，以及从整数码的实值视图回答的旧 `quantized_*` 族（`add`/`sub`/`mul`/`div`、`clamp` 与各激活、`cat`、池化/卷积/线性形式与归一化算子）；伪量化族（标量或张量参数的 `fake_quantize_per_tensor_affine`、`fake_quantize_per_channel_affine`、各自的缓存掩码形式与掩码反向）直接运行移位取整算子，`fused_moving_avg_obs_fake_quant`/`_fused_moving_avg_obs_fq_helper` 把滑动极值留在设备上并据此推导仿射参数，`quantize_affine`/`dequantize_affine`/`choose_scale_float8` 按块网格展开每组参数，`_amp_update_scale_` 运行损失尺度状态机 |
| 稀疏 | `sparse_coo_tensor`、`to_dense`、`to_sparse`（含显式稀疏维度）、`to_sparse_csr`、`to_sparse_csc`/`bsr`/`bsc`、`_nnz`、`coalesce`、`sparse_mm`、`smm`、`sparse_sum`（含按维与指定累加类型的形式）、`sparse_add`、`sparse_mul`（对稀疏或稠密操作数）及其标量形式、`sparse_sampled_addmm`（含原地）、`_sparse_addmm`、`sparse_mask`、`_sparse_sum_backward` 与 `spdiags`；重复坐标的折叠由设备上的稀疏合并算子完成，其余算子按共享实现读取存储的分量 |
| 布局 | `dim`、`numel`、`size` 与 `size.int`、`stride` 与 `stride.int`、`is_contiguous`（含 memory format 形式）、`is_complex`、`is_floating_point`、`is_signed`、`is_quantized`、`is_distributed`、`is_pinned`、`is_coalesced`、`_version` |
| 随机 | `rand`、`randn`、`randint`、`randperm`、`multinomial`、`bernoulli`（概率张量或标量概率）、`bernoulli_`（标量与张量概率形式）、`normal_`、`uniform_`、`random_` |
| 索引 | `argmax`/`argmin`、`gather`、`index_select`、`scatter.src`/`.value`（含原地）、`scatter_add`、`scatter_reduce`（含原地）（`sum`/`prod` 在设备，`amin`/`amax` 在主机）、`cumsum`/`cumprod`（含原地）、`cummax`/`cummin` 及其写入式辅助形式、`sort`/`argsort`/`topk`、`searchsorted`（张量形式与标量形式）、`bucketize`（张量形式与标量形式）、`take`、`index_copy`、`index_put`（含原地）及不做边界检查的 `_index_put_impl_`、`gcd`、`median`/`nanmedian`、`kthvalue` |
| 形状 | `expand`、`diagonal`、`diag`/`diag_embed`/`diagflat`、`trace`、`tril`/`triu`（含原地）、`roll`、`repeat`、`constant_pad_nd`、复制、反射与循环填充及反向、`flip`、`channel_shuffle`、`pixel_shuffle`/`pixel_unshuffle`、`stack`、`concat`/`concatenate`、`_chunk_cat`、`fill_diagonal_` |
| 归约 | `sum`、`mean`、`softmax`/`log_softmax` 及反向，`max`/`min`/`prod`/`var`/`std`/`var_mean`/`std_mean`/`amax`/`amin`/`aminmax`（整体或逐轴）、`norm` / `linalg_vector_norm` / `linalg_norm` / `dist`、`pdist`、`nansum` |
| 性能剖析 | 逐算子设备时间、设备内存事件 |

设备以 `float32`、`float16` 和 `bfloat16` 计算。其余算子通过
`cpu_fallback::register_host_fallbacks` 在主机上运行，因此**任何模型都能跑通**；
设备不支持的数据类型（整数、`float64`、`bool`）同样走主机路径。

仍在主机上运行的算子可以统计出来，作为上机验收时查找剩余缺口的依据：

```python
import tensorplay_npu

tensorplay_npu.set_host_call_counting()
tensorplay_npu.reset_host_call_counts()
run_your_model()
for name, count in tensorplay_npu.host_call_counts():
    print(f"{name:40s} {count}")
```

每条记录是一个尚无原生内核的算子，按调用次数排序；计数在下次重置前持续累积。

## 自定义算子（Ascend C）

Python 声明层由 `tensorplay_npu.library` 提供：它包了 `tensorplay.library` 的
`custom_op` / `register_kernel` / `register_fake` / `register_autograd` /
`register_vmap` / `register_autocast`，并把 `"npu"`、`"privateuseone"`、
`"PrivateUse1"` 统一成同一个设备槽。参考实现与 NPU 内核可以挂在同一个算子上，
不需要改框架：

```python
import tensorplay as tp
from tensorplay_npu import library

@library.custom_op("acme::scaled_relu", mutates_args=())
def scaled_relu(x: tp.Tensor, scale: float) -> tp.Tensor:
    return (x * scale).relu()

@library.register_kernel("acme::scaled_relu")   # 默认注册到 NPU 槽
def _scaled_relu_npu(x, scale):
    return (x * scale).relu()

@library.register_fake("acme::scaled_relu")
def _scaled_relu_meta(x, scale):
    return x.new_empty(x.shape)
```

Ascend 没有 "fatbin + host 直接 launch" 这条路：算子要么作为 `aclnn` 入口被
调用，要么由 `bisheng` 编成设备镜像后进入算子库。因此这里有两级入口。

**自己写 AscendC kernel**：`tensorplay_npu.utils.cpp_extension` 编译 `.asc`
（`bisheng -x asc --npu-arch=...`）与 `.cpp`（宿主 g++），最终链接也由
`bisheng` 执行。JIT 用 `load` / `load_inline`，AOT 用 `AscendExtension` +
`BuildExtension`。目标 SoC 必须明确：`npu_arch="dav-2201"`、环境变量
`TP_NPU_ARCH`，或由 `ASCEND_SOC_VERSION`（910 → `dav-2201`，950 → `dav-3510`）
推导；未知 SoC 直接报错，不生成可能错误的二进制。`dlink=True` 让 `.asc` 以
`-dc` 编译，供跨翻译单元的设备符号使用。

```python
from tensorplay_npu.utils.cpp_extension import AscendExtension, BuildExtension
from setuptools import setup

setup(
    name="my_ops",
    ext_modules=[AscendExtension(
        "my_ops",
        sources=["bindings.cpp", "my_ops.asc"],
        npu_arch="dav-2201",
        extra_compile_args={"cxx": ["-O2"], "bisheng": ["-O3"]},
    )],
    cmdclass={"build_ext": BuildExtension},
)
```

产物是普通 `.so`，其中导出的 `aclnn<Op>` 与工具链算子库的入口同构，因此
TensorPlay 的派发与内核包装器可以按名字解析它。

**复用已编好的 custom-op 包**：CANN custom-op 工程产出的 `libcust_ops.so`
直接注册，见下文 `load_custom_ops`。


工具链没有提供的算子，也可以作为 Ascend C 自定义算子在设备上运行：用 CANN
custom-op 项目构建的共享库，导出与工具链算子库相同的两个 `aclnn` 入口点。
注册之后，其入口点即进入算子库查找范围：

```python
import tensorplay_npu

tensorplay_npu.load()  # 需先加载后端
tensorplay_npu.load_custom_ops("libcust_ops.so")
# 或传完整路径：tensorplay_npu.load_custom_ops("/opt/ops/libcust_myop.so")
```

`load_custom_ops` 接受一个或多个库路径或库名；库名会依次在工具链目录与
`opp/vendors/*/op_api/lib`（custom-op 工程的安装位置）中查找。加载之后，通过 TensorPlay 的派发机制，或通过命名了 `aclnn<Op>` 的
内核包装器来调用算子：针对本后端编译的包装器，从自定义库解析 `aclnnMyOp`
的方式与从工具链解析 `aclnnAdd` 完全相同。库也可以通过
`TENSORPLAY_NPU_CUSTOM_OPS` 环境变量注入（冒号分隔的列表，首次使用时读取）；
每次加载都会清空已解析符号的缓存，因此此前解析失败的名称在之后仍能被满足。

## 图编译（Ascend）

`tensorplay.compile(fn, backend="npu")` 将被捕获的区域经由昇腾**图引擎**
（Graph Engine）下沉，并在 NPU 上执行。该区域会导出为 ONNX，用 **ATC** 转换器
编译成离线模型，缓存在 `~/.cache/tensorplay-ascend` 下。缓存键覆盖图结构、样本
形状与数据类型、目标 SoC 以及各项设置，因此只有当可能改变二进制产物的因素发生
变化时才会重新构建。

```python
import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()

def region(x, w, bias):
    return tp.softmax(tp.relu(x @ w + bias), 1)

f = tp.compile(region, backend="npu")
x = tp.randn(8, 16, device="npu")
w = tp.randn(16, 32, device="npu")
b = tp.randn(32, device="npu")
print(f(x, w, b).device)          # npu
```

选项通过 `options=` 传入（也可直接作为关键字参数）：

| 选项 | 含义 |
| --- | --- |
| `precision` | `"fp32"`（保持导出精度，默认）、`"fp16"`（强制半精度）或 `"mix"`（由转换器混合精度） |
| `soc_version` | 构建产物针对的 SoC，例如 `"Ascend910B4"`；不设置则从运行中的设备读取 |
| `atc` | ATC 转换器路径；不设置则在工具链下自动查找 |
| `cache_dir` | 编译产物所在目录；`None` 关闭磁盘缓存 |
| `extra_atc_args` | 追加的 `atc` 参数，原样传给转换器 |
| `pass_through_build_failures` | 构建失败时直接报错，而不是让该区域不编译地运行 |

图引擎、ATC 转换器与 AscendCL Python 绑定都属于 CANN 工具链。缺少时该后端会被
标记为不可用，在 `tensorplay.compile` 中指名它时会提示需要安装的内容。转换器
无法构建的区域会退回其解释器执行，因此覆盖率缺口不会让整次编译失败。

## Triton 编译（Stax）

`tensorplay.compile(fn, backend="stax")` 将被捕获的区域下沉为 Triton 程序，并
通过昇腾版 Triton 在 NPU 上执行；不经过上文的图引擎与 ATC 转换器。逐元素、
广播、归约、softmax 与矩阵乘区域都会写成设备内核，覆盖低精度与整型元素类型、
转置输入、动态形状以及反向图。

```python
f = tp.compile(region, backend="stax", fullgraph=True, strict_native=True)
```

`strict_native=True` 要求区域的每一部分都产出已构建的内核，无法产出时直接报错，
而不是让该部分走解释器；不设置时，编译器未覆盖的区域会回落到解释器。这条路径
需要安装昇腾版 Triton，未安装时注册会被跳过，设备上编译执行仍走图引擎。

## 流与内存

每个设备都有一个首次使用时创建的默认流。每个线程选择自己的工作提交到哪个流，
初始为默认流；算子、拷贝与分配器的复用都跟随所选流，因此提交到某个流的任务
与它保持程序顺序。

```python
s = tp.npu.Stream()
with tp.npu.stream(s):
    y = (x @ w).relu()
s.synchronize()

ready = s.record_event()
tp.npu.default_stream().wait_event(ready)  # 只有之后提交的工作会等待
```

`Event.record` 在流上标记一个时间点；`Event.wait`（或 `Stream.wait_event`）
让另一个流排在它之后，而主机不等待；`Event.query` 询问记录点之前的工作是否
完成，`Event.synchronize` 阻塞等待。`tp.npu.current_stream()` 返回调用线程
当前所选流的 `Stream` 对象（`int()` 得到底层 `aclrtStream` 句柄）。

分配器通过 `tp.npu.memory_stats(device)` 报告统计，键是点分路径，例如
`allocated_bytes.all.current`、`reserved_bytes.small_pool.peak`；
`memory_stats_as_nested_dict` 返回按指标、池（`all`、`small_pool`、
`large_pool`）和字段（`current`、`peak`、`allocated`、`freed`）分组的同一组
数字。`memory_allocated`、`memory_reserved`、`max_memory_allocated` 和
`max_memory_reserved` 读取 `all` 池；`reset_peak_memory_stats` 与
`reset_accumulated_memory_stats` 分别重置对应字段。

不超过 1 MiB 的请求共享 2 MiB 段，1–10 MiB 的请求共享 20 MiB 段，更大的请求
获得自己的一段并按 2 MiB 向上取整。释放的块会与相邻空闲块合并。块按流复用：
在某个流为当前流时释放的块只再次服务于该流，因此复用排在使用过它的工作之后。
`empty_cache` 把整段空闲内存归还驱动。

CPU 张量可以用 `t.pin_memory()` 移入固定主机内存，`t.is_pinned()` 报告其存储
是否已固定。源或目标为固定内存时，`non_blocking=True` 会把拷贝排入流而不让主机
等待：`device_tensor = host.to("npu", non_blocking=True)`。其他主机内存或
非连续源仍会让拷贝等待，因为这些字节可能无法活过调用。固定块像设备段一样被缓存；
若释放时仍有流经过它拷贝，要等该流排空后才回到缓存。
`tp.npu.empty_pinned_cache()` 释放缓存的固定块。

交给第二个流使用的张量必须先在该流上记录：`t.record_stream(s)`（或
`tp.npu.record_stream(t, s)`）。分配器随后会把该块移出空闲表，直到该流记录的
工作完成。

固定主机内存以及每次访问数据指针时的自动记录都来自仓库外设备槽位的钩子。早于
这些钩子构建的 wheel 在重新构建前仍保持旧的阻塞行为。

## 性能

TensorPlay 仓库中的 `benchmark/bench_npu_vs_torch.py` 在同一张卡上，以每个框架
独立进程、完全相同的负载，将本后端与 `torch + torch_npu` 对比。下图给出在一张
昇腾 910B4（CANN 8.5.0，50 次计时取中位数）上的比率；小于 1.00 表示 TensorPlay
更快：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-ratio-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/benchmark-ratio.png">
    <img src="docs/images/benchmark-ratio.png" alt="tensorplay-npu 与 torch_npu 基准对比" width="720">
  </picture>
</p>

代表性数据：

| 用例 | torch ms | tensorplay ms | tp/torch |
| --- | ---: | ---: | ---: |
| mm 4096 fp32 | 2.135 | 2.102 | 0.98 |
| mm 1024 fp32 | 0.093 | 0.068 | 0.74 |
| add 4096² fp32 | 0.378 | 0.352 | 0.93 |
| relu 4096² fp32 | 0.259 | 0.236 | 0.91 |
| gelu 4096² fp32 | 0.257 | 0.240 | 0.94 |
| exp 4096² fp32 | 0.257 | 0.240 | 0.94 |
| softmax 4096² fp32 | 0.266 | 0.246 | 0.92 |
| bmm 32×512×64×512 fp32 | 0.075 | 0.054 | 0.72 |
| mm 4096 fp16 | 0.621 | 0.589 | 0.95 |
| mlp fwd b256 1024-4096 fp16 | 0.217 | 0.153 | 0.71 |
| mlp train step fp16 | 1.260 | 0.963 | 0.76 |
| h2d 64 MiB | 2.998 | 2.903 | 0.97 |
| d2h 64 MiB | 10.354 | 2.841 | 0.27 |
| mlp train step fp32 | 1.238 | 1.800 | 1.45 |

逐元素、矩阵、归约与拷贝算子与 `torch_npu` 相当或更快；设备→主机拷贝大约快
3.6 倍，fp16 训练步大约快 24%。fp32 训练步是目前唯一仍然落后的一项。完整结果可
复现：

```bash
cd <tensorplay仓库>
python benchmark/bench_npu_vs_torch.py --per-case
```

### CANN-Bench 用例覆盖

`cann-bench` 的 level-2 用例集与 `tasks/level3/top_k`——RmsNorm、
CrossEntropyLoss、ArgMax、Cummin、Gather、Gcd、Scatter 与 TopK——均在设备上
运行。golden 的 160 个用例中有 158 个精确一致或在容差内一致。两个 Gcd 例外
是 int16/int32 输入：基准的 golden 改用 int64 计算以避免溢出，因此原 dtype
的结果与该参考不同。Scatter 的 `amin`/`amax` 在主机执行，设备端没有对应算子；
Gcd 未给出耗时，因为设备上的 int16 内核会挂起。

## 性能剖析

```python
from tensorplay.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
    train_step()
print(prof.key_averages().table(sort_by="device_time_total", row_limit=10))
```

每个算子的 NPU 时间来自围绕它在设备流上记录的一对事件；耗时在剖析停止时读取，
因此派发路径不会等待设备。设备分配记录在 `prof.mem_events` 中，
`profile(use_device="npu")` 请求同样的设备计时。后端不收集内核级活动记录——逐算子
的事件对就是设备时间线。

## 仓库布局

| 路径 | 作用 |
| --- | --- |
| `tensorplay_npu/csrc/AscendRuntime.*` | 错误处理、每设备流、当前设备、字节拷贝 |
| `tensorplay_npu/csrc/AscendAllocator.*` | 基于 `aclrtMalloc` 的缓存分配器、内存统计 |
| `tensorplay_npu/csrc/AscendHooks.cpp` | 设备数量、同步、字节拷贝、内存信息 |
| `tensorplay_npu/csrc/AscendTensor.*` | ACL 张量描述符、dtype 与布局规则 |
| `tensorplay_npu/csrc/AscendOpApi.*` | 算子库查找、workspace、执行 |
| `tensorplay_npu/csrc/CopyKernels.cpp` | `empty`、`*_like` 工厂、`copy_`、`fill_`、`clone` |
| `tensorplay_npu/csrc/BinaryKernels.cpp` | 带广播的 add/sub/mul/div、原地与标量形式 |
| `tensorplay_npu/csrc/UnaryKernels.cpp` | exp/log/sqrt/...、激活及其反向内核 |
| `tensorplay_npu/csrc/MatmulKernels.cpp` | `mm`、`addmm`、`bmm`、`matmul`、`linear` |
| `tensorplay_npu/csrc/ReduceKernels.cpp` | `sum`、`mean`、softmax/log-softmax 及反向 |
| `tensorplay_npu/csrc/NormalizationKernels.cpp` | RMSNorm、LayerNorm、NLLLoss 的前向与反向 |
| `tensorplay_npu/csrc/IndexKernels.cpp` | argmax/argmin、扫描、gather/scatter/index_select、sort/topk、searchsorted、gcd |
| `tensorplay_npu/csrc/SparseKernels.cpp` | 稀疏算子族：布局转换、合并、乘积、归约、掩码与对角构造 |
| `tensorplay_npu/csrc/QuantizeKernels.cpp` | `quantize_per_tensor` 与 `quantize_per_channel` |
| `tensorplay_npu/csrc/QuantizerKernels.cpp` | 量化器元数据与原始码分配形式 |
| `tensorplay_npu/csrc/FakeQuantKernels.cpp` | 伪量化族、缓存掩码与掩码反向、融合滑动平均观察器 |
| `tensorplay_npu/csrc/AffineQuantKernels.cpp` | 双向分块仿射量化与 float8 尺度选择 |
| `tensorplay_npu/csrc/AmpKernels.cpp` | 损失尺度更新 |
| `tensorplay_npu/csrc/SnnKernels.cpp` | 脉冲神经元替代梯度与 LIF 单步、序列形式 |
| `tensorplay_npu/csrc/NPUProfiler.cpp` | 剖析器设备时间：每个算子前后一对事件 |
| `tensorplay_npu/csrc/Module.cpp` | C 入口点：主机 fallback、内存统计 |
| `tensorplay_npu/compiler/` | 图后端：ONNX 下沉、ATC 构建、内容寻址的模型缓存、NPU 执行 |
| `tests/` | 与主机逐内核对比 |

## 版本与配套关系

`tensorplay-npu` 独立于 TensorPlay 进行版本管理（semver，见 `pyproject.toml`）。
它针对 TensorPlay 为加速器预留的仓库外设备槽位，因此两个项目各自演进：

| 组件 | 版本 / 分支 |
| --- | --- |
| `tensorplay-npu` | `0.1.0`（本仓库，`main` 分支） |
| TensorPlay | 任何带 `PrivateUse1` 槽位的发行版（`pip install tensorplay`） |
| CANN 工具链 | `8.5.0`（本后端测试所用版本；融合内核的构建另在 9.1.0 上验证） |
| 已测卡型 | Ascend 910B4 |

原生源码在首次加载时针对已安装的工具链编译，并缓存在
`~/.cache/tensorplay_extensions` 下，因此 `pip install -U tensorplay-npu`
即可获得新内核，无需重新构建 TensorPlay。

## 开发

测试套件将每个内核与主机结果对比，需要昇腾 NPU 与 CANN 工具链：

```bash
pip install -e .[dev]
pre-commit install --hook-type pre-commit --hook-type commit-msg
pytest tests
```

有三件工具承担托管 CI 跑不了的门禁：

| 工具 | 回答的问题 |
| --- | --- |
| `tools/device_acceptance.sh` | 这棵树在一张卡上能否通过套件、融合内核是否加载成功？产出可直接附在 PR 里的报告 |
| `tools/build_ascendc.sh` | 按本机卡的 SoC 编出 `libtp_ascendc.so`，再加载回来验证符号 |
| `tools/check_ascendc_contract.py` | 不需要设备，检查 `dlopen` 的名字是否仍然一致 |

规则见 `CONTRIBUTING.md`，发布流程见 `RELEASE.md`。仓库外设备槽位的工作
原理见 TensorPlay 仓库中的
[Adding a device backend](https://github.com/bluemoon-o2/TensorPlay/blob/main/docs/source/notes/backends.md)。

## License

[Apache License 2.0](LICENSE)。

*Huawei 与 Ascend 是华为技术有限公司的商标。本项目与华为无隶属关系，亦未获得
华为背书。*
