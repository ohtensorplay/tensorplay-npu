"""Operator benchmark against the Ascend910 hardware limits.

Memory-bound ops are reported in GB/s (moved bytes = the theoretical minimum
HBM traffic); matmul in TFLOPS.  Peak reference: measured copy bandwidth for
the same footprint, taken as the practical bandwidth limit.
"""
import time

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()
import tensorplay.npu as npu

N = 128 * 1024 * 1024  # 128M fp16 elements = 256MB per tensor


def bench(name, fn, moved_bytes, iters=10):
    fn()  # warmup
    npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    npu.synchronize()
    dt = time.perf_counter() - t0
    gbs = moved_bytes * iters / dt / 1e9
    print(f"{name:24s} {gbs:10.1f} GB/s   ({dt/iters*1e3:8.2f} ms/op)")
    return gbs


x = tp.ones(N, dtype=tp.float16, device="npu")
y = tp.ones(N, dtype=tp.float16, device="npu")
o = tp.empty(N, dtype=tp.float16, device="npu")

results = {}
results["copy"] = bench("copy", lambda: o.copy_(x), 4 * N)  # 2 bytes read + 2 write
results["add"] = bench("add", lambda: tp.add(x, y), 6 * N)  # 2+2 read, 2 write
results["mul"] = bench("mul", lambda: x * y, 6 * N)
results["relu"] = bench("relu", lambda: tp.relu(x), 4 * N)
results["sub_sigmoid"] = bench("sigmoid", lambda: tp.sigmoid(x), 4 * N)
results["sum"] = bench("sum(reduce)", lambda: tp.sum(x), 2 * N)
results["max"] = bench("max(reduce)", lambda: tp.max(x), 2 * N)
results["cumsum"] = bench("cumsum", lambda: tp.cumsum(x, 0), 2 * N)

# matmul compute-bound: 2048^3 fp16 = 17.2 GFLOP per op
m = 2048
a = tp.ones((m, m), dtype=tp.float16, device="npu")
b = tp.ones((m, m), dtype=tp.float16, device="npu")
iters = 10
(a @ b)
npu.synchronize()
t0 = time.perf_counter()
for _ in range(iters):
    a @ b
npu.synchronize()
dt = time.perf_counter() - t0
tflops = 2 * m ** 3 * iters / dt / 1e12
print(f"{'matmul 2048^3':24s} {tflops:10.1f} TFLOPS ({dt/iters*1e3:8.2f} ms/op)")

peak = max(results["copy"], results["add"], results["mul"])
print(f"\npractical peak (best elementwise) = {peak:.1f} GB/s")
for name, gbs in results.items():
    print(f"  {name:24s} {gbs:7.1f} GB/s  = {gbs/peak*100:5.1f}% of peak")
