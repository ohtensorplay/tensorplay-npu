#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the attention family.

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
    print(f"  {name:36s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def main():
    x = tp.randn(8, 2048, 64, device="npu")
    c = tp.randn(2048, 32, device="npu")
    s = tp.randn(2048, 32, device="npu")
    x_cpu, c_cpu, s_cpu = x.cpu(), c.cpu(), s.cpu()
    npu_ms, _ = bench(tp._C.rotary_embedding, x, c, s, 0)
    cpu_ms, _ = bench(tp._C.rotary_embedding, x_cpu, c_cpu, s_cpu, 0)
    report("rotary_embedding(8x2048x64)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._C.rotary_embedding_backward, x, c, s, 0)
    cpu_ms, _ = bench(tp._C.rotary_embedding_backward, x_cpu, c_cpu, s_cpu, 0)
    report("rotary_embedding_backward(8x2048x64)", npu_ms, cpu_ms)

    q = tp.randn(8, 2048, 64, device="npu")
    q_cpu = q.cpu()
    npu_ms, _ = bench(tp._C.fused_rope, q, x, c, s, 0)
    cpu_ms, _ = bench(tp._C.fused_rope, q_cpu, x_cpu, c_cpu, s_cpu, 0)
    report("fused_rope(8x2048x64)", npu_ms, cpu_ms)

    qkv = tp.randn(16, 4096, 3 * 64, device="npu")
    bias = tp.randn(3 * 64, device="npu")
    qkv_cpu, bias_cpu = qkv.cpu(), bias.cpu()
    npu_ms, _ = bench(tp._C._transform_bias_rescale_qkv, qkv, bias, 16)
    cpu_ms, _ = bench(tp._C._transform_bias_rescale_qkv, qkv_cpu, bias_cpu, 16)
    report("_transform_bias_rescale_qkv", npu_ms, cpu_ms)

    q = tp.randn(8, 16, 4096, 64, device="npu")
    k = tp.randn(8, 16, 4096, 64, device="npu")
    v = tp.randn(8, 16, 4096, 64, device="npu")
    q_cpu, k_cpu, v_cpu = q.cpu(), k.cpu(), v.cpu()
    npu_ms, _ = bench(tp._C._scaled_dot_product_attention_math, q, k, v,
                      attn_mask=None, dropout_p=0.0, is_causal=False,
                      dropout_mask=None, scale=None, enable_gqa=False)
    cpu_ms, _ = bench(tp._C._scaled_dot_product_attention_math, q_cpu, k_cpu, v_cpu,
                      attn_mask=None, dropout_p=0.0, is_causal=False,
                      dropout_mask=None, scale=None, enable_gqa=False)
    report("sdpa_math(8x16x4096x64)", npu_ms, cpu_ms)

    g = tp.randn(8, 16, 4096, 64, device="npu")
    g_cpu = g.cpu()
    npu_ms, _ = bench(tp._C.scaled_dot_product_attention_backward, g, q, k, v,
                      attn_mask=None, dropout_p=0.0, is_causal=False,
                      scale=None, enable_gqa=False)
    cpu_ms, _ = bench(tp._C.scaled_dot_product_attention_backward, g_cpu, q_cpu, k_cpu, v_cpu,
                      attn_mask=None, dropout_p=0.0, is_causal=False,
                      scale=None, enable_gqa=False)
    report("sdpa_backward(8x16x4096x64)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()