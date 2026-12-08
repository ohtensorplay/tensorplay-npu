#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the ``tp_*`` loss family.

Measures wall-clock time for representative workloads on both devices,
showing the speedup ratio.  Run on the remote dev env with CANN sourced.
"""

import time
import statistics

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()


def bench(fn, *args, warmup=5, iters=50, **kwargs):
    for _ in range(warmup):
        fn(*args, **kwargs)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times), statistics.stdev(times)


def report(name, npu_ms, cpu_ms):
    speedup = cpu_ms / npu_ms if npu_ms > 0 else float("inf")
    print(f"  {name:34s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def main():
    x = tp.randn(4096, 1024, device="npu")
    t = tp.randn(4096, 1024, device="npu")
    x_cpu, t_cpu = x.cpu(), t.cpu()
    g = tp.randn(4096, 1024, device="npu")
    g_cpu = g.cpu()

    npu_ms, _ = bench(tp._C.tp_l1_loss, x, t, 1)
    cpu_ms, _ = bench(tp._C.tp_l1_loss, x_cpu, t_cpu, 1)
    report("tp_l1_loss(4096x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._C.tp_l1_loss_backward, g, x, t, 1)
    cpu_ms, _ = bench(tp._C.tp_l1_loss_backward, g_cpu, x_cpu, t_cpu, 1)
    report("tp_l1_loss_backward(4096x1024)", npu_ms, cpu_ms)

    p = tp.rand(4096, 1024, device="npu")
    p_cpu = p.cpu()
    npu_ms, _ = bench(tp._C.tp_kl_div, x, p, 1, False)
    cpu_ms, _ = bench(tp._C.tp_kl_div, x_cpu, p_cpu, 1, False)
    report("tp_kl_div(4096x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._C.tp_kl_div_backward, g, x, p, 1, False)
    cpu_ms, _ = bench(tp._C.tp_kl_div_backward, g_cpu, x_cpu, p_cpu, 1, False)
    report("tp_kl_div_backward(4096x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._C.tp_soft_margin_loss, x, t, 1)
    cpu_ms, _ = bench(tp._C.tp_soft_margin_loss, x_cpu, t_cpu, 1)
    report("tp_soft_margin_loss(4096x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._C.tp_soft_margin_loss_backward, g, x, t, 1)
    cpu_ms, _ = bench(tp._C.tp_soft_margin_loss_backward, g_cpu, x_cpu, t_cpu, 1)
    report("tp_soft_margin_loss_backward(4096x1024)", npu_ms, cpu_ms)

    label = (tp.rand(4096, 1024, device="npu") > 0.5)
    label = tp.where(label, tp.ones(4096, 1024, device="npu"),
                     tp.full((4096, 1024), -1.0, device="npu"))
    label_cpu = label.cpu()
    npu_ms, _ = bench(tp._C.tp_hinge_embedding_loss, x, label, 1.0, 1)
    cpu_ms, _ = bench(tp._C.tp_hinge_embedding_loss, x_cpu, label_cpu, 1.0, 1)
    report("tp_hinge_embedding_loss(4096x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._C.tp_hinge_embedding_loss_backward, g, x, label, 1.0, 1)
    cpu_ms, _ = bench(tp._C.tp_hinge_embedding_loss_backward, g_cpu, x_cpu, label_cpu, 1.0, 1)
    report("tp_hinge_embedding_loss_backward", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._C.tp_margin_ranking_loss, x, t, p, 0.3, 1)
    cpu_ms, _ = bench(tp._C.tp_margin_ranking_loss, x_cpu, t_cpu, p_cpu, 0.3, 1)
    report("tp_margin_ranking_loss(4096x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._C.tp_margin_ranking_loss_backward, g, x, t, p, 0.3, 1)
    cpu_ms, _ = bench(tp._C.tp_margin_ranking_loss_backward, g_cpu, x_cpu, t_cpu, p_cpu, 0.3, 1)
    report("tp_margin_ranking_loss_backward", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()