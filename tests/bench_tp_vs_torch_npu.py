#!/usr/bin/env python3
"""Benchmark: TensorPlay NPU vs torch_npu performance comparison.

Measures wall-clock time for the same workloads on both backends,
showing speedup ratios.  Run on the remote dev env with CANN sourced.
"""

import time
import statistics
import sys

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()

import torch
import torch_npu


def bench(fn, *args, warmup=5, iters=50, **kwargs):
    """Time a callable; return (median_ms, std_ms)."""
    for _ in range(warmup):
        fn(*args, **kwargs)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times), statistics.stdev(times)


def report(name, tpx_ms, torch_ms):
    speedup = torch_ms / tpx_ms if tpx_ms > 0 else float("inf")
    winner = "TP " if speedup > 1.0 else "TOR"
    print(f"  {name:35s}  TP {tpx_ms:8.3f} ms  torch {torch_ms:8.3f} ms  "
          f"speedup {speedup:6.2f}x  [{winner}]")


def main():
    print("=" * 90)
    print("TensorPlay NPU vs torch_npu performance benchmark")
    print("=" * 90)

    # -- 1. Unary elementwise ops --
    print("\n[1] Unary elementwise (1024x1024)")
    for op_name in ["sin", "cos", "exp", "log", "tanh", "sqrt", "neg", "abs"]:
        x_tpx = tp.randn(1024, 1024, device="npu")
        x_torch = torch.randn(1024, 1024).npu()

        tpx_ms, _ = bench(getattr(tp, op_name), x_tpx)
        torch_ms, _ = bench(getattr(torch, op_name), x_torch)
        report(f"{op_name}(1024x1024)", tpx_ms, torch_ms)

    # -- 2. Binary elementwise ops --
    print("\n[2] Binary elementwise (1024x1024)")
    a_tpx = tp.randn(1024, 1024, device="npu")
    b_tpx = tp.randn(1024, 1024, device="npu")
    a_torch = torch.randn(1024, 1024).npu()
    b_torch = torch.randn(1024, 1024).npu()

    for name in ["add", "sub", "mul", "div"]:
        tpx_ms, _ = bench(getattr(tp, name), a_tpx, b_tpx)
        torch_ms, _ = bench(getattr(torch, name), a_torch, b_torch)
        report(f"{name}(1024x1024)", tpx_ms, torch_ms)

    # -- 3. Reductions --
    print("\n[3] Reductions (1024x1024)")
    x_tpx = tp.randn(1024, 1024, device="npu")
    x_torch = torch.randn(1024, 1024).npu()

    for name in ["max", "min", "sum", "mean"]:
        tpx_ms, _ = bench(getattr(tp, name), x_tpx)
        torch_ms, _ = bench(getattr(torch, name), x_torch)
        report(f"{name}(1024x1024)", tpx_ms, torch_ms)

    # -- 4. conv2d --
    print("\n[4] conv2d (8,3,128,128) <- (32,3,3,3)")
    x_tpx = tp.randn(8, 3, 128, 128, device="npu")
    w_tpx = tp.randn(32, 3, 3, 3, device="npu")
    b_tpx = tp.randn(32, device="npu")
    x_torch = torch.randn(8, 3, 128, 128).npu()
    w_torch = torch.randn(32, 3, 3, 3).npu()
    b_torch = torch.randn(32).npu()

    tpx_ms, _ = bench(tp.nn.functional.conv2d, x_tpx, w_tpx, b_tpx)
    torch_ms, _ = bench(torch.nn.functional.conv2d, x_torch, w_torch, b_torch)
    report("conv2d(8,3,128,128)", tpx_ms, torch_ms)

    # -- 5. Pooling --
    print("\n[5] Pooling (8,3,128,128)")
    x_tpx = tp.randn(8, 3, 128, 128, device="npu")
    x_torch = torch.randn(8, 3, 128, 128).npu()

    tpx_ms, _ = bench(tp.nn.functional.max_pool2d, x_tpx, 2, 2)
    torch_ms, _ = bench(torch.nn.functional.max_pool2d, x_torch, 2, 2)
    report("max_pool2d(8,3,128,128)", tpx_ms, torch_ms)

    tpx_ms, _ = bench(tp.nn.functional.avg_pool2d, x_tpx, 2, 2)
    torch_ms, _ = bench(torch.nn.functional.avg_pool2d, x_torch, 2, 2)
    report("avg_pool2d(8,3,128,128)", tpx_ms, torch_ms)

    # -- 6. Random --
    print("\n[6] Random (1024x1024)")
    tpx_ms, _ = bench(tp.rand, (1024, 1024), dtype=tp.float32, device="npu")
    torch_ms, _ = bench(torch.rand, (1024, 1024))
    report("rand(1024x1024)", tpx_ms, torch_ms)

    tpx_ms, _ = bench(tp.randn, (1024, 1024), dtype=tp.float32, device="npu")
    torch_ms, _ = bench(torch.randn, (1024, 1024))
    report("randn(1024x1024)", tpx_ms, torch_ms)

    # -- 7. Misc --
    print("\n[7] Misc")
    tpx_ms, _ = bench(tp.arange, 0, 100000, 1, dtype=tp.float32, device="npu")
    torch_ms, _ = bench(torch.arange, 0, 100000, dtype=torch.float32)
    report("arange(100k)", tpx_ms, torch_ms)

    tpx_ms, _ = bench(tp.linspace, 0, 1, 100000, dtype=tp.float32, device="npu")
    torch_ms, _ = bench(torch.linspace, 0, 1, 100000, dtype=torch.float32)
    report("linspace(100k)", tpx_ms, torch_ms)

    tpx_ms, _ = bench(tp.eye, 512, dtype=tp.float32, device="npu")
    torch_ms, _ = bench(torch.eye, 512, dtype=torch.float32)
    report("eye(512)", tpx_ms, torch_ms)

    # -- 8. cross_entropy --
    print("\n[8] cross_entropy (batch=64, classes=1000)")
    logits_tpx = tp.randn(64, 1000, device="npu")
    targets_tpx = tp.randint(0, 1000, (64,), dtype=tp.int64, device="npu")
    logits_torch = torch.randn(64, 1000).npu()
    targets_torch = torch.randint(0, 1000, (64,), dtype=torch.int64).npu()

    tpx_ms, _ = bench(tp.nn.functional.cross_entropy, logits_tpx, targets_tpx)
    torch_ms, _ = bench(torch.nn.functional.cross_entropy, logits_torch, targets_torch)
    report("cross_entropy(64,1000)", tpx_ms, torch_ms)

    # -- 9. mse_loss --
    print("\n[9] mse_loss (1024x1024)")
    pred_tpx = tp.randn(1024, 1024, device="npu")
    target_tpx = tp.randn(1024, 1024, device="npu")
    pred_torch = torch.randn(1024, 1024).npu()
    target_torch = torch.randn(1024, 1024).npu()

    tpx_ms, _ = bench(tp.nn.functional.mse_loss, pred_tpx, target_tpx)
    torch_ms, _ = bench(torch.nn.functional.mse_loss, pred_torch, target_torch)
    report("mse_loss(1024x1024)", tpx_ms, torch_ms)

    # -- 10. Large matmul --
    print("\n[10] matmul (1024x1024 @ 1024x1024)")
    a_tpx = tp.randn(1024, 1024, device="npu")
    b_tpx = tp.randn(1024, 1024, device="npu")
    a_torch = torch.randn(1024, 1024).npu()
    b_torch = torch.randn(1024, 1024).npu()

    tpx_ms, _ = bench(tp.matmul, a_tpx, b_tpx)
    torch_ms, _ = bench(torch.matmul, a_torch, b_torch)
    report("matmul(1024x1024)", tpx_ms, torch_ms)

    print("\n" + "=" * 90)
    print("Benchmark complete.")
    print("=" * 90)


if __name__ == "__main__":
    main()
