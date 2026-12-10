# v18 优化说明：foreach 标量操作数的回读，以及两个口径问题

这一轮的主线不是写新 kernel，而是把「同样的调用，torch_npu 为什么不用等」查到底，并把修法落到正确的层。
三处改动：core（`tensorplay` 主仓库）一处，后端一处，另有两项测量结论。

## 1. `_foreach_add/sub` 的 0-d 张量操作数：922 µs → 34.5 µs

**现象**：`_foreach_add_(list, 0-d 张量)` 恒定 922 µs，与列表长度、张量大小无关；改成 `_foreach_add_(list, 1.5)` 只要 9.5 µs。

**定位**：`_foreach_add_` 有四个重载，其中 `(Tensor[] self, Scalar scalar)` 和 `(Tensor[] self, Tensor other, *, alpha=1)` 都能接受 0-d 张量。调用者不写 `alpha` 时，前端必须把那个 0-d 张量的值读回主机才能判定选哪个重载（gdb 栈 `tpx_py_scalar` → `Tensor::item()`）。这一次主机回读在 Ascend 上要等一个完整的完成周期：

| 场景 | 耗时 |
| --- | --- |
| 64 B D2H，空流上 memcpy + sync | 17 µs |
| 同上，队列里已排了任意 kernel | **924 µs** |
| `aclrtSynchronizeDevice` / `SynchronizeEvent` / `StreamQuery` 自旋 | 465 / 950 / 466 µs |
| torch_npu `abs(x)` 后 `s.item()` | 923 µs |
| torch_npu `x.add_(s_0d, 1.5)` | 922 µs |

所以这不是我们的 bug，是「入队后回读标量」在这台机器上的固有代价（完成通知是 ~1 ms 的定时器）。区别只在**读不读**：`alpha` 显式给出后，Scalar 重载出局，走张量形态，值不落地。

**修法（core 仓库）**：`tensorplay-main` 里两处，语义为零改动（补的就是缺省值 `alpha=1`）：

- `tools/codegen/gen_python.py`：`_FOREACH_ALPHA_OPS` 常量、生成的 `_is_scalar_tensor` 辅助函数、以及 `_foreach_*` 包装器里的缺省 alpha 注入。
- `tensorplay/functional.py`（生成物，随仓库提交）：同样四处的落地。

```python
def _foreach_add_(input, *args, **kwargs):
    ...
    if (len(args) == 1 and "alpha" not in kwargs
            and _is_scalar_tensor(args[0])):
        kwargs["alpha"] = 1
    return _C._foreach_add_(input, *args, **kwargs)
```

`_is_scalar_tensor` 只认 `dim()==0 && numel()==1 && device.type != 'cpu'`，所以 CPU 张量、普通数字、TensorList 形态一律不进这条分支。

**实测**（同进程、空闲机器，300 次取最小）：

| 调用 | 改前 | 改后 | torch_npu |
| --- | --- | --- | --- |
| `_foreach_add_(3×4x4, 0-d)` | 922 µs | **34.5 µs** | 915 µs |
| `_foreach_add(3×4x4, 0-d)` | 924 µs | **43.7 µs** | 923 µs |
| `_foreach_add_(3×4x4, 1.5)`（标量形态） | 9.7 µs | 9.5 µs | 12.7 µs |
| `_foreach_add_.List` / `.ScalarList` | — | 21.8 / 24.8 µs | — |

数值：`_foreach_add / add_ / sub / sub_` 四种形态（含 `alpha`）与 torch 逐元素完全相等。单测 `test_npu_p0p1p2.py -k foreach` 16 passed，唯一失败的 `test_foreach_unary_bounded`（asin/acos 精度）在改动前的 `candidate` 树上同样失败。

**基准里六行 `.Tensor` 全部归位**（ForeachKernels，84 条配对）：

| 行 | v17 | v18 |
| --- | --- | --- |
| `_foreach_add_.Tensor` | 0.04x（925 µs vs 35） | 0.99x（35.1 vs 34.7） |
| `_foreach_add.Tensor` | 0.05x（924 vs 50） | 1.00x（49.7 vs 49.8） |
| `_foreach_mul_.Tensor` | 0.53x | 1.01x |
| `_foreach_mul.Tensor` | 0.79x | 0.99x |
| `_foreach_div_.Tensor` | 0.54x | 1.01x |
| `_foreach_div.Tensor` | 0.79x | 1.00x |

家族合计：behind 35 → 34，ahead 18 → 22。剩下落后项是 `.List` / `.Scalar` 形态的 0.59–0.65x，根因是每次调用的固定开销（见第 4 节），与本次改动无关。

## 2. `Tensor::data_ptr()` 的 13 µs（v17 已合入，此处备查）

`Storage::data()` 一次 0.94 µs，`Tensor::data_ptr()` 一次 13.0 µs —— 后者在前端要过设备校验和访问器，被 `copy_` 这类高频路径每次调用吃一次。后端新增 `bytes_of(t)` 直接取 `storage.data() + storage_offset * itemsize`，17 处调用点替换后同进程对比：`copy_` 31.1→2.84 µs、`clone` 53.3→6.11、`masked_fill` 80.4→40.8、`item` 46.8→18.2。

## 3. 队列 worker 在 fork 后死锁（已修）

`TaskQueue` 每个设备槽位一个 worker 线程，`fork()` 之后子进程里那个 `std::thread` 对象仍然 `joinable()`，任务排进去永远没人执行，`wait()` 永久阻塞 —— 任何 `multiprocessing` / DataLoader 用法都会挂死。现在按 pid 检测（`adopt_process`），子进程首次触达槽位时就地重建队列（旧 thread 对象不析构，避免 `std::terminate`）。

需要记清楚的边界：**父进程初始化过 ACL 之后再 fork，子进程做任何设备操作都会 SIGSEGV**，这是 ACL 自身的限制（torch 同样）。我们能保证的是不死锁、不挂起。

## 4. 两个测量口径问题

**(a) 每个 sample 末尾一次 device sync ≈ +17 µs/次调用。** `time_calls` 每个 sample 跑 60 次调用再做一次同步，一次 ~1 ms 的完成等待摊到 60 次上。所以报告里的绝对值人人有份地被抬高，比值被压向 1.0 —— 这个偏差对我们保守。例：`_foreach_mul_.Scalar` 基准 36.9 µs，真实 13.3 µs；torch 同一行也被抬到 21.6 µs。

**(b) 逐算子 fork 会把我们的数放大 2–3 倍。** `evaluate_isolated` 每个算子 fork 一个子进程；同样的调用在子进程里 94 µs、在父进程里 33.8 µs，而 torch 两侧都是 35 µs。原因是子进程里每次调用的固定开销（描述符构造）被整体放大。全量脚本 `run-full3.sh` / `run-full4.sh` 一直是 `--no-fork`，所以 v17 与 v18 的报告不受这条影响，但它解释了为什么单跑某一家族（默认 fork）会看到 62 条落后、`--no-fork` 只有 34 条。

## 5. 还没做的

- `.List` / `.Scalar` 形态每次调用比 torch 多 ~15 µs。拆开看：`launch_body` 本身 6–10 µs 已与 torch 持平，差额在 `AclArgs` 的每次调用构造 —— 每张量一次 `aclCreateTensor`，每个列表一次 `std::vector` + `shared_ptr` 分配，最后 `aclDestroyTensorList` 全销毁。torch 也每次建描述符，所以这条要真正落地得做描述符缓存，属于结构性改动。
- C++ 侧的同一问题还有一处更彻底的修法：`tools/codegen/gen_python_c.py` 的 `_probe_info` 对"最后一个位置参数是列表"的候选返回 `None`，导致整组退化成逐个 try-catch 的旧路径（而 kind probe 本身是"张量只匹配张量参数"的严格规则）。让这类候选在 `nargs == arity` 时也可探测，就能在 dispatch 层直接选中张量形态。改动需要重编 wheel，本轮没做。
