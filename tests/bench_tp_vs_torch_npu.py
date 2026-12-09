#!/usr/bin/env python3
"""Benchmark: TensorPlay NPU vs torch_npu performance comparison.

Both sides run the same workload on the NPU.  Each measurement submits
`iters` calls and then drains the device, so the reported time per call
covers execution rather than just the launch hand-off.  Run on the remote
dev env with CANN sourced.
"""

import statistics
import sys
import time

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()

import torch
import torch_npu


def tp_sync():
    tensorplay_npu.runtime.synchronize()


def torch_sync():
    torch.npu.synchronize()


def bench(fn, sync, warmup=20, iters=100):
    """Amortized wall time of one call, drained on the device."""
    for _ in range(warmup):
        fn()
    sync()
    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        sync()
        samples.append((time.perf_counter() - t0) * 1e3 / iters)
    return statistics.median(samples)


ROWS = []


def report(name, tpx_ms, torch_ms):
    speedup = torch_ms / tpx_ms if tpx_ms > 0 else float("inf")
    ROWS.append((name, tpx_ms, torch_ms, speedup))
    winner = "TP " if speedup > 1.0 else "TOR"
    print(f"  {name:35s}  TP {tpx_ms:8.4f} ms  torch {torch_ms:8.4f} ms  "
          f"speedup {speedup:6.2f}x  [{winner}]")


def pair(name, tpx_call, torch_call):
    report(name, bench(tpx_call, tp_sync), bench(torch_call, torch_sync))


def main():
    print("=" * 90)
    print("TensorPlay NPU vs torch_npu performance benchmark")
    print("=" * 90)

    # -- 1. Unary elementwise --
    print("\n[1] Unary elementwise (1024x1024)")
    x_tpx = tp.randn(1024, 1024, device="npu")
    x_torch = torch.randn(1024, 1024).npu()
    for op_name in ["sin", "cos", "exp", "log", "tanh", "sqrt", "neg", "abs"]:
        pair(f"{op_name}(1024x1024)",
             lambda n=op_name: getattr(tp, n)(x_tpx),
             lambda n=op_name: getattr(torch, n)(x_torch))

    # -- 2. Binary elementwise --
    print("\n[2] Binary elementwise (1024x1024)")
    a_tpx = tp.randn(1024, 1024, device="npu")
    b_tpx = tp.randn(1024, 1024, device="npu")
    a_torch = torch.randn(1024, 1024).npu()
    b_torch = torch.randn(1024, 1024).npu()
    for name in ["add", "sub", "mul", "div"]:
        pair(f"{name}(1024x1024)",
             lambda n=name: getattr(tp, n)(a_tpx, b_tpx),
             lambda n=name: getattr(torch, n)(a_torch, b_torch))

    # -- 3. Reductions --
    print("\n[3] Reductions (1024x1024)")
    for name in ["max", "min", "sum", "mean"]:
        pair(f"{name}(1024x1024)",
             lambda n=name: getattr(tp, n)(x_tpx),
             lambda n=name: getattr(torch, n)(x_torch))

    # -- 4. conv2d --
    print("\n[4] conv2d (8,3,128,128) <- (32,3,3,3)")
    x_conv_tpx = tp.randn(8, 3, 128, 128, device="npu")
    w_tpx = tp.randn(32, 3, 3, 3, device="npu")
    b_tpx = tp.randn(32, device="npu")
    x_torch_c = torch.randn(8, 3, 128, 128).npu()
    w_torch = torch.randn(32, 3, 3, 3).npu()
    b_torch = torch.randn(32).npu()
    pair("conv2d(8,3,128,128)",
         lambda: tp.nn.functional.conv2d(x_conv_tpx, w_tpx, b_tpx),
         lambda: torch.nn.functional.conv2d(x_torch_c, w_torch, b_torch))

    # -- 5. Pooling --
    print("\n[5] Pooling (8,3,128,128)")
    pair("max_pool2d(8,3,128,128)",
         lambda: tp.nn.functional.max_pool2d(x_conv_tpx, 2, 2),
         lambda: torch.nn.functional.max_pool2d(x_torch_c, 2, 2))
    pair("avg_pool2d(8,3,128,128)",
         lambda: tp.nn.functional.avg_pool2d(x_conv_tpx, 2, 2),
         lambda: torch.nn.functional.avg_pool2d(x_torch_c, 2, 2))

    # -- 6. Random --
    print("\n[6] Random (1024x1024)")
    pair("rand(1024x1024)",
         lambda: tp.rand(1024, 1024, dtype=tp.float32, device="npu"),
         lambda: torch.rand(1024, 1024, dtype=torch.float32, device="npu"))
    pair("randn(1024x1024)",
         lambda: tp.randn(1024, 1024, dtype=tp.float32, device="npu"),
         lambda: torch.randn(1024, 1024, dtype=torch.float32, device="npu"))

    # -- 7. Misc --
    print("\n[7] Misc")
    pair("arange(100k)",
         lambda: tp.arange(0, 100000, 1, dtype=tp.float32, device="npu"),
         lambda: torch.arange(0, 100000, 1, dtype=torch.float32, device="npu"))
    pair("linspace(100k)",
         lambda: tp.linspace(0, 1, 100000, dtype=tp.float32, device="npu"),
         lambda: torch.linspace(0, 1, 100000, dtype=torch.float32, device="npu"))
    pair("eye(512)",
         lambda: tp.eye(512, dtype=tp.float32, device="npu"),
         lambda: torch.eye(512, dtype=torch.float32, device="npu"))

    # -- 8. cross_entropy --
    print("\n[8] cross_entropy (batch=64, classes=1000)")
    logits_tpx = tp.randn(64, 1000, device="npu")
    targets_tpx = tp.randint(0, 1000, (64,), dtype=tp.int64, device="npu")
    logits_torch = torch.randn(64, 1000).npu()
    targets_torch = torch.randint(0, 1000, (64,), dtype=torch.int64).npu()
    pair("cross_entropy(64,1000)",
         lambda: tp.nn.functional.cross_entropy(logits_tpx, targets_tpx),
         lambda: torch.nn.functional.cross_entropy(logits_torch, targets_torch))

    # -- 9. mse_loss --
    print("\n[9] mse_loss (1024x1024)")
    target_tpx = tp.randn(1024, 1024, device="npu")
    target_torch = torch.randn(1024, 1024).npu()
    pair("mse_loss(1024x1024)",
         lambda: tp.nn.functional.mse_loss(x_tpx, target_tpx),
         lambda: torch.nn.functional.mse_loss(x_torch, target_torch))

    # -- 10. matmul --
    print("\n[10] matmul (1024x1024 @ 1024x1024)")
    bb_tpx = tp.randn(1024, 1024, device="npu")
    bb_torch = torch.randn(1024, 1024).npu()
    pair("matmul(1024x1024)",
         lambda: tp.matmul(a_tpx, bb_tpx),
         lambda: torch.matmul(a_torch, bb_torch))

    # -- 11. softmax / layer_norm --
    print("\n[11] Normalisation (32x512x1024)")
    y_tpx = tp.randn(32, 512, 1024, device="npu")
    y_torch = torch.randn(32, 512, 1024).npu()
    gamma_tpx = tp.ones(1024, device="npu")
    beta_tpx = tp.zeros(1024, device="npu")
    gamma_torch = torch.ones(1024).npu()
    beta_torch = torch.zeros(1024).npu()
    pair("softmax(-1)",
         lambda: tp.nn.functional.softmax(y_tpx, -1),
         lambda: torch.nn.functional.softmax(y_torch, -1))
    pair("layer_norm(1024)",
         lambda: tp.nn.functional.layer_norm(y_tpx, (1024,), gamma_tpx, beta_tpx),
         lambda: torch.nn.functional.layer_norm(y_torch, (1024,), gamma_torch, beta_torch))

    print("\n" + "=" * 90)
    wins = sum(1 for _, _, _, s in ROWS if s > 1.0)
    geo = statistics.geometric_mean([r[3] for r in ROWS])
    print(f"{len(ROWS)} workloads: TP ahead on {wins}, geomean speedup {geo:.2f}x")
    print("=" * 90)
    return 0


if __name__ == "__main__":
    sys.exit(main())
