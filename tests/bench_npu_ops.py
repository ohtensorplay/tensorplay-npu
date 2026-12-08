#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for newly added operators.

Measures wall-clock time for representative workloads on both devices,
showing the speedup ratio.  Run on the remote dev env with CANN sourced.
"""

import time
import statistics

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()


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


def report(name, npu_ms, cpu_ms):
    speedup = cpu_ms / npu_ms if npu_ms > 0 else float("inf")
    print(f"  {name:30s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def _channel_stats(x, eps):
    # Per-channel mean and reciprocal standard deviation over the batch and
    # spatial axes; the host baseline for the batch-normalization statistics.
    dims = [0] + list(range(2, x.dim()))
    mean = x.mean(dim=dims)
    var = x.var(dim=dims, correction=0)
    return mean, (var + eps).rsqrt()


def _bn_elemt(x, weight, bias, mean, invstd, eps):
    # Normalizing with statistics the caller holds, as a host composition.
    del eps
    shape = [1, x.size(1)] + [1] * (x.dim() - 2)
    out = (x - mean.view(shape)) * invstd.view(shape)
    if weight is not None:
        out = out * weight.view(shape)
    if bias is not None:
        out = out + bias.view(shape)
    return out


def _bn_reduce_host(dy, x, mean, invstd):
    # The channel reductions behind the distributed backward pass.
    dims = [0] + list(range(2, x.dim()))
    shape = [1, x.size(1)] + [1] * (x.dim() - 2)
    sum_dy = dy.sum(dim=dims)
    sum_dy_xmu = (dy * (x - mean.view(shape))).sum(dim=dims)
    return sum_dy, sum_dy_xmu, sum_dy * invstd, sum_dy


def _chunk_cat_host(tensors, num_chunks):
    # Split each tensor along the leading axis, pad that axis out to a multiple
    # of the piece count, then join the pieces side by side.
    pieces = []
    for t in tensors:
        rows = t.size(0)
        padded = (rows + num_chunks - 1) // num_chunks * num_chunks
        if padded != rows:
            filler = tp.zeros([padded - rows] + list(t.shape[1:]), dtype=t.dtype)
            t = tp.cat([t, filler], dim=0)
        pieces.append(t.reshape([num_chunks, -1]))
    return tp.cat(pieces, dim=1)


def _cum_extreme_helper_host(x, values, indices, dim, want_max):
    # The writing scan spelled as the functional scan plus two copies.
    scanned_values, scanned_indices = (tp.cummax(x, dim) if want_max
                                       else tp.cummin(x, dim))
    values.copy_(scanned_values)
    indices.copy_(scanned_indices)


def _bn_elemt_backward_host(dy, x, mean, invstd, weight, sum_dy, sum_dy_xmu, count):
    # The elementwise stage that turns the reductions into the input gradient.
    shape = [1, x.size(1)] + [1] * (x.dim() - 2)
    total = float(count.sum())
    out = (dy - sum_dy.view(shape) / total
           - (x - mean.view(shape)) * invstd.view(shape) * invstd.view(shape)
           * sum_dy_xmu.view(shape) / total)
    if weight is not None:
        out = out * weight.view(shape)
    return out * invstd.view(shape)


def main():
    from tensorplay.nn import functional as F

    print("=" * 80)
    print("NPU vs CPU performance benchmark — newly added operators")
    print("=" * 80)

    # 1. Unary ops (sin, cos, exp, log)
    print("\n[1] Unary elementwise (1024x1024)")
    for op_name in ["sin", "cos", "exp", "log"]:
        x = tp.randn(1024, 1024, device="npu")
        x_cpu = x.cpu()
        npu_ms, _ = bench(getattr(tp, op_name), x)
        cpu_ms, _ = bench(getattr(tp, op_name), x_cpu)
        report(f"{op_name}(1024x1024)", npu_ms, cpu_ms)

    # 2. Reductions (max, min, prod, var, std)
    print("\n[2] Reductions (1024x1024)")
    for op_name in ["max", "min", "prod"]:
        x = tp.randn(1024, 1024, device="npu")
        x_cpu = x.cpu()
        npu_ms, _ = bench(getattr(tp, op_name), x)
        cpu_ms, _ = bench(getattr(tp, op_name), x_cpu)
        report(f"{op_name}(1024x1024)", npu_ms, cpu_ms)

    x = tp.randn(1024, 1024, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(tp.var, x)
    cpu_ms, _ = bench(tp.var, x_cpu)
    report("var(1024x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.std, x)
    cpu_ms, _ = bench(tp.std, x_cpu)
    report("std(1024x1024)", npu_ms, cpu_ms)

    # 3. Comparisons
    print("\n[3] Elementwise comparisons (1024x1024)")
    a = tp.randn(1024, 1024, device="npu")
    b = tp.randn(1024, 1024, device="npu")
    a_cpu, b_cpu = a.cpu(), b.cpu()
    npu_ms, _ = bench(tp.eq, a, b)
    cpu_ms, _ = bench(tp.eq, a_cpu, b_cpu)
    report("eq(1024x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.maximum, a, b)
    cpu_ms, _ = bench(tp.maximum, a_cpu, b_cpu)
    report("maximum(1024x1024)", npu_ms, cpu_ms)

    # 4. conv2d
    print("\n[4] conv2d (8,3,128,128) <- (32,3,3,3)")
    x = tp.randn(8, 3, 128, 128, device="npu")
    w = tp.randn(32, 3, 3, 3, device="npu")
    b = tp.randn(32, device="npu")
    x_cpu, w_cpu, b_cpu = x.cpu(), w.cpu(), b.cpu()
    npu_ms, _ = bench(F.conv2d, x, w, b)
    cpu_ms, _ = bench(F.conv2d, x_cpu, w_cpu, b_cpu)
    report("conv2d(8,3,128,128)", npu_ms, cpu_ms)

    x1d = tp.randn(8, 3, 4096, device="npu")
    w1d = tp.randn(32, 3, 5, device="npu")
    b1d = tp.randn(32, device="npu")
    x1d_cpu, w1d_cpu, b1d_cpu = x1d.cpu(), w1d.cpu(), b1d.cpu()
    npu_ms, _ = bench(F.conv1d, x1d, w1d, b1d, 2, 2)
    cpu_ms, _ = bench(F.conv1d, x1d_cpu, w1d_cpu, b1d_cpu, 2, 2)
    report("conv1d(8,3,4096) <- (32,3,5)", npu_ms, cpu_ms)

    xt = tp.randn(4, 16, 64, 64, device="npu")
    wt = tp.randn(16, 8, 3, 3, device="npu")
    bt = tp.randn(8, device="npu")
    xt_cpu, wt_cpu, bt_cpu = xt.cpu(), wt.cpu(), bt.cpu()
    npu_ms, _ = bench(F.conv_transpose2d, xt, wt, bt, 2, 1, 1)
    cpu_ms, _ = bench(F.conv_transpose2d, xt_cpu, wt_cpu, bt_cpu, 2, 1, 1)
    report("conv_transpose2d(4,16,64,64)", npu_ms, cpu_ms)

    # 5. Pooling
    print("\n[5] Pooling (8,3,128,128)")
    x = tp.randn(8, 3, 128, 128, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(F.max_pool2d, x, 2, 2)
    cpu_ms, _ = bench(F.max_pool2d, x_cpu, 2, 2)
    report("max_pool2d(8,3,128,128)", npu_ms, cpu_ms)

    npu_ms, _ = bench(F.avg_pool2d, x, 2, 2)
    cpu_ms, _ = bench(F.avg_pool2d, x_cpu, 2, 2)
    report("avg_pool2d(8,3,128,128)", npu_ms, cpu_ms)

    npu_ms, _ = bench(F.adaptive_max_pool2d, x, (32, 32), return_indices=True)
    cpu_ms, _ = bench(F.adaptive_max_pool2d, x_cpu, (32, 32), return_indices=True)
    report("adaptive_max_pool2d(8,3,128,128)", npu_ms, cpu_ms)

    x1 = tp.randn(8, 3, 4096, device="npu")
    x1_cpu = x1.cpu()
    npu_ms, _ = bench(F.adaptive_avg_pool1d, x1, 1024)
    cpu_ms, _ = bench(F.adaptive_avg_pool1d, x1_cpu, 1024)
    report("adaptive_avg_pool1d(8,3,4096)", npu_ms, cpu_ms)

    x3 = tp.randn(4, 8, 32, 32, 32, device="npu")
    x3_cpu = x3.cpu()
    npu_ms, _ = bench(F.adaptive_max_pool3d, x3, (8, 8, 8), return_indices=True)
    cpu_ms, _ = bench(F.adaptive_max_pool3d, x3_cpu, (8, 8, 8), return_indices=True)
    report("adaptive_max_pool3d(4,8,32,32,32)", npu_ms, cpu_ms)

    # 6. Random
    print("\n[6] Random (1024x1024)")
    npu_ms, _ = bench(tp.rand, (1024, 1024), dtype=tp.float32, device="npu")
    cpu_ms, _ = bench(tp.rand, (1024, 1024), dtype=tp.float32)
    report("rand(1024x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.randn, (1024, 1024), dtype=tp.float32, device="npu")
    cpu_ms, _ = bench(tp.randn, (1024, 1024), dtype=tp.float32)
    report("randn(1024x1024)", npu_ms, cpu_ms)

    # 7. Misc
    print("\n[7] Misc")
    npu_ms, _ = bench(tp.arange, 0, 100000, 1, dtype=tp.float32, device="npu")
    cpu_ms, _ = bench(tp.arange, 0, 100000, 1, dtype=tp.float32)
    report("arange(100k)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.eye, 512, dtype=tp.float32, device="npu")
    cpu_ms, _ = bench(tp.eye, 512, dtype=tp.float32)
    report("eye(512)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.linspace, 0, 1, 100000, dtype=tp.float32, device="npu")
    cpu_ms, _ = bench(tp.linspace, 0, 1, 100000, dtype=tp.float32)
    report("linspace(100k)", npu_ms, cpu_ms)

    # 8. cross_entropy_loss
    print("\n[8] cross_entropy_loss (batch=64, classes=1000)")
    logits = tp.randn(64, 1000, device="npu")
    targets = tp.randint(0, 1000, (64,), dtype=tp.int64, device="npu")
    logits_cpu, targets_cpu = logits.cpu(), targets.cpu()
    npu_ms, _ = bench(F.cross_entropy, logits, targets)
    cpu_ms, _ = bench(F.cross_entropy, logits_cpu, targets_cpu)
    report("cross_entropy(64,1000)", npu_ms, cpu_ms)

    # 9. Elementwise extensions, clamp and logical arithmetic
    print("\n[9] Elementwise extensions (1024x1024)")
    for op_name in ["exp2", "frac", "reciprocal", "sgn"]:
        x = tp.randn(1024, 1024, device="npu")
        x_cpu = x.cpu()
        npu_ms, _ = bench(getattr(tp, op_name), x)
        cpu_ms, _ = bench(getattr(tp, op_name), x_cpu)
        report(f"{op_name}(1024x1024)", npu_ms, cpu_ms)

    x = tp.randn(1024, 1024, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(tp.clamp, x, -0.5, 0.5)
    cpu_ms, _ = bench(tp.clamp, x_cpu, -0.5, 0.5)
    report("clamp(1024x1024)", npu_ms, cpu_ms)

    a = tp.randn(1024, 1024, device="npu").gt(0)
    b = tp.randn(1024, 1024, device="npu").gt(0)
    a_cpu, b_cpu = a.cpu(), b.cpu()
    for op_name in ["logical_and", "logical_xor"]:
        npu_ms, _ = bench(getattr(tp, op_name), a, b)
        cpu_ms, _ = bench(getattr(tp, op_name), a_cpu, b_cpu)
        report(f"{op_name}(1024x1024)", npu_ms, cpu_ms)
    npu_ms, _ = bench(tp.logical_not, a)
    cpu_ms, _ = bench(tp.logical_not, a_cpu)
    report("logical_not(1024x1024)", npu_ms, cpu_ms)

    # 10. Layout and gathering
    print("\n[10] Layout ops")
    x = tp.randn(16, 32, 64, 64, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(tp.flip, x, [0, 2])
    cpu_ms, _ = bench(tp.flip, x_cpu, [0, 2])
    report("flip(16,32,64,64)", npu_ms, cpu_ms)

    x = tp.randn(16, 32, 64, 64, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(tp.channel_shuffle, x, 8)
    cpu_ms, _ = bench(tp.channel_shuffle, x_cpu, 8)
    report("channel_shuffle(16,32,64,64)", npu_ms, cpu_ms)

    parts = [tp.randn(32, 64, 64, device="npu") for _ in range(8)]
    parts_cpu = [p.cpu() for p in parts]
    npu_ms, _ = bench(tp.stack, parts, 1)
    cpu_ms, _ = bench(tp.stack, parts_cpu, 1)
    report("stack(8 x 32x64x64)", npu_ms, cpu_ms)

    src = tp.randn(1024, 1024, device="npu")
    idx = tp.randint(0, 1024 * 1024, (1024, 1024), dtype=tp.int64, device="npu")
    src_cpu, idx_cpu = src.cpu(), idx.cpu()
    npu_ms, _ = bench(tp.take, src, idx)
    cpu_ms, _ = bench(tp.take, src_cpu, idx_cpu)
    report("take(1M)", npu_ms, cpu_ms)

    # 11. Linear algebra and order statistics
    print("\n[11] Linear algebra and order statistics")
    a = tp.randn(1024, device="npu")
    b = tp.randn(1024, device="npu")
    a_cpu, b_cpu = a.cpu(), b.cpu()
    npu_ms, _ = bench(tp.dot, a, b)
    cpu_ms, _ = bench(tp.dot, a_cpu, b_cpu)
    report("dot(1024)", npu_ms, cpu_ms)

    m = tp.randn(256, 256, device="npu")
    m_cpu = m.cpu()
    npu_ms, _ = bench(tp.inverse, m)
    cpu_ms, _ = bench(tp.inverse, m_cpu)
    report("inverse(256x256)", npu_ms, cpu_ms)

    x = tp.randn(4096, 512, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(tp.median, x, 0)
    cpu_ms, _ = bench(tp.median, x_cpu, 0)
    report("median(4096x512, dim=0)", npu_ms, cpu_ms)


    # 12. Constants, grouped normalization and 3-d sampling
    print("\n[12] Constants, grouped normalization and 3-d sampling")
    npu_ms, _ = bench(tp.ones, (1024, 1024), device="npu")
    cpu_ms, _ = bench(tp.ones, (1024, 1024))
    report("ones(1024x1024)", npu_ms, cpu_ms)

    x = tp.randn(64, 128, 32, 32, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(F.group_norm, x, 32)
    cpu_ms, _ = bench(F.group_norm, x_cpu, 32)
    report("group_norm(64,128,32,32) g32", npu_ms, cpu_ms)

    w = tp.randn(128, device="npu")
    w_cpu = w.cpu()
    npu_ms, _ = bench(F.group_norm, x, 32, w)
    cpu_ms, _ = bench(F.group_norm, x_cpu, 32, w_cpu)
    report("group_norm affine", npu_ms, cpu_ms)

    g = tp.randn(16, 16, 16, 16, 3, device="npu").mul(1.6).sub(0.8)
    x5 = tp.randn(16, 32, 8, 8, 8, device="npu")
    g_cpu, x5_cpu = g.cpu(), x5.cpu()
    npu_ms, _ = bench(F.grid_sample, x5, g, mode="bilinear")
    cpu_ms, _ = bench(F.grid_sample, x5_cpu, g_cpu, mode="bilinear")
    report("grid_sample_3d(16,32,8,8,8)", npu_ms, cpu_ms)

    x = tp.randn(64, 128, 56, 56, device="npu")
    x_cpu = x.cpu()
    mean = tp.zeros(128, device="npu")
    var = tp.ones(128, device="npu")
    mean_cpu, var_cpu = mean.cpu(), var.cpu()
    npu_ms, _ = bench(F.batch_norm, x, mean, var, None, None, False)
    cpu_ms, _ = bench(F.batch_norm, x_cpu, mean_cpu, var_cpu, None, None, False)
    report("batch_norm eval(64,128,56,56)", npu_ms, cpu_ms)

    x = tp.randn(16, 64, 64, 64, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(F.interpolate, x, scale_factor=2, mode="nearest")
    cpu_ms, _ = bench(F.interpolate, x_cpu, scale_factor=2, mode="nearest")
    report("upsample_nearest1d(16,64,64)", npu_ms, cpu_ms)

    npu_ms, _ = bench(F.interpolate, x, scale_factor=2, mode="linear",
                      align_corners=False)
    cpu_ms, _ = bench(F.interpolate, x_cpu, scale_factor=2, mode="linear",
                      align_corners=False)
    report("upsample_linear1d(16,64,64)", npu_ms, cpu_ms)

    x = tp.randn(8, 32, 16, 16, 16, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(F.interpolate, x, scale_factor=2, mode="nearest")
    cpu_ms, _ = bench(F.interpolate, x_cpu, scale_factor=2, mode="nearest")
    report("upsample_nearest3d(8,32,16,16,16)", npu_ms, cpu_ms)

    npu_ms, _ = bench(F.interpolate, x, scale_factor=2, mode="trilinear",
                      align_corners=False)
    cpu_ms, _ = bench(F.interpolate, x_cpu, scale_factor=2, mode="trilinear",
                      align_corners=False)
    report("upsample_trilinear3d(8,32,16,16,16)", npu_ms, cpu_ms)

    x = tp.randn(16, 64, 64, 64, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(F.interpolate, x, scale_factor=2, mode="bicubic",
                      align_corners=False)
    cpu_ms, _ = bench(F.interpolate, x_cpu, scale_factor=2, mode="bicubic",
                      align_corners=False)
    report("upsample_bicubic2d(16,64,64,64)", npu_ms, cpu_ms)

    x = tp.randn(4, 32, 64, 64, 64, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(F.avg_pool3d, x, (2, 2, 2), (2, 2, 2))
    cpu_ms, _ = bench(F.avg_pool3d, x_cpu, (2, 2, 2), (2, 2, 2))
    report("avg_pool3d(4,32,64,64,64)", npu_ms, cpu_ms)

    npu_ms, _ = bench(F.max_pool3d, x, (2, 2, 2), (2, 2, 2))
    cpu_ms, _ = bench(F.max_pool3d, x_cpu, (2, 2, 2), (2, 2, 2))
    report("max_pool3d(4,32,64,64,64)", npu_ms, cpu_ms)

    x = tp.randn(4096, 4096, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(tp.norm, x, 2.0)
    cpu_ms, _ = bench(tp.norm, x_cpu, 2.0)
    report("norm(4096,4096) p=2", npu_ms, cpu_ms)

    y = tp.randn(4096, 4096, device="npu")
    y_cpu = y.cpu()
    npu_ms, _ = bench(tp.dist, x, y, 2.0)
    cpu_ms, _ = bench(tp.dist, x_cpu, y_cpu, 2.0)
    report("dist(4096,4096) p=2", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.kthvalue, x, 2048, 1)
    cpu_ms, _ = bench(tp.kthvalue, x_cpu, 2048, 1)
    report("kthvalue(4096,4096) k=2048", npu_ms, cpu_ms)

    m = tp.randn(4096, 4096, device="npu")
    v = tp.randn(4096, device="npu")
    m_cpu, v_cpu = m.cpu(), v.cpu()
    npu_ms, _ = bench(tp.mv, m, v)
    cpu_ms, _ = bench(tp.mv, m_cpu, v_cpu)
    report("mv(4096,4096)x(4096)", npu_ms, cpu_ms)

    b1 = tp.randn(8, 512, 512, device="npu")
    b2 = tp.randn(8, 512, 512, device="npu")
    s = tp.randn(512, 512, device="npu")
    b1_cpu, b2_cpu, s_cpu = b1.cpu(), b2.cpu(), s.cpu()
    npu_ms, _ = bench(tp.addbmm, s, b1, b2)
    cpu_ms, _ = bench(tp.addbmm, s_cpu, b1_cpu, b2_cpu)
    report("addbmm(8,512,512)", npu_ms, cpu_ms)

    a = tp.randint(0, 1 << 20, (4096, 4096), device="npu").to(tp.int32)
    b = tp.randint(0, 1 << 20, (4096, 4096), device="npu").to(tp.int32)
    a_cpu, b_cpu = a.cpu(), b.cpu()
    npu_ms, _ = bench(tp.bitwise_and, a, b)
    cpu_ms, _ = bench(tp.bitwise_and, a_cpu, b_cpu)
    report("bitwise_and(4096,4096) int32", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.bitwise_left_shift, a, 3)
    cpu_ms, _ = bench(tp.bitwise_left_shift, a_cpu, 3)
    report("bitwise_left_shift(4096,4096) scalar", npu_ms, cpu_ms)

    x = tp.rand(4096, 4096, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(tp.logit, x)
    cpu_ms, _ = bench(tp.logit, x_cpu)
    report("logit(4096,4096)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.nansum, x, 1)
    cpu_ms, _ = bench(tp.nansum, x_cpu, 1)
    report("nansum(4096,4096) dim=1", npu_ms, cpu_ms)

    y = tp.rand(4096, 4096, device="npu")
    y_cpu = y.cpu()
    npu_ms, _ = bench(tp.fmax, x, y)
    cpu_ms, _ = bench(tp.fmax, x_cpu, y_cpu)
    report("fmax(4096,4096)", npu_ms, cpu_ms)

    c1 = tp.randn(1024, 3, device="npu")
    c2 = tp.randn(1024, 3, device="npu")
    c1_cpu, c2_cpu = c1.cpu(), c2.cpu()
    npu_ms, _ = bench(tp.linalg_cross, c1, c2, 1)
    cpu_ms, _ = bench(tp.linalg_cross, c1_cpu, c2_cpu, 1)
    report("linalg_cross(1024,3) dim=1", npu_ms, cpu_ms)

    x3 = tp.randn(2, 4, 16, 32, 32, device="npu")
    w3 = tp.randn(8, 4, 3, 3, 3, device="npu")
    x3_cpu, w3_cpu = x3.cpu(), w3.cpu()
    npu_ms, _ = bench(F.conv3d, x3, w3)
    cpu_ms, _ = bench(F.conv3d, x3_cpu, w3_cpu)
    report("conv3d(2,4,16,32,32) <- (8,4,3,3,3)", npu_ms, cpu_ms)

    px = tp.randn(4096, 256, device="npu")
    px_cpu = px.cpu()
    npu_ms, _ = bench(tp.pdist, px, 2.0)
    cpu_ms, _ = bench(tp.pdist, px_cpu, 2.0)
    report("pdist(4096,256)", npu_ms, cpu_ms)

    pd = tp.randn(8, 16, 128, 128, device="npu")
    pd_cpu = pd.cpu()
    npu_ms, _ = bench(F.pad, pd, (2, 2, 2, 2), mode="replicate")
    cpu_ms, _ = bench(F.pad, pd_cpu, (2, 2, 2, 2), mode="replicate")
    report("replication_pad2d(8,16,128,128) +2", npu_ms, cpu_ms)

    npu_ms, _ = bench(F.pad, pd, (2, 2, 2, 2), mode="reflect")
    cpu_ms, _ = bench(F.pad, pd_cpu, (2, 2, 2, 2), mode="reflect")
    report("reflection_pad2d(8,16,128,128) +2", npu_ms, cpu_ms)

    a3 = tp.randn(8, 32, 16, 32, 32, device="npu")
    a3_cpu = a3.cpu()
    npu_ms, _ = bench(F.adaptive_avg_pool3d, a3, (4, 8, 8))
    cpu_ms, _ = bench(F.adaptive_avg_pool3d, a3_cpu, (4, 8, 8))
    report("adaptive_avg_pool3d(8,32,16,32,32)", npu_ms, cpu_ms)

    ux = tp.randn(8, 16, 128, 128, device="npu")
    uv, uid = F.max_pool2d(ux, 2, return_indices=True)
    ux_cpu = ux.cpu()
    uv_cpu, uid_cpu = F.max_pool2d(ux_cpu, 2, return_indices=True)
    npu_ms, _ = bench(F.max_unpool2d, uv, uid, 2)
    cpu_ms, _ = bench(F.max_unpool2d, uv_cpu, uid_cpu, 2)
    report("max_unpool2d(8,16,64,64)", npu_ms, cpu_ms)

    p1 = tp.randn(8, 64, 4096, device="npu")
    p1_cpu = p1.cpu()
    npu_ms, _ = bench(F.avg_pool1d, p1, 4, 4)
    cpu_ms, _ = bench(F.avg_pool1d, p1_cpu, 4, 4)
    report("avg_pool1d(8,64,4096) k=4 s=4", npu_ms, cpu_ms)

    npu_ms, _ = bench(F.max_pool1d, p1, 4, 4)
    cpu_ms, _ = bench(F.max_pool1d, p1_cpu, 4, 4)
    report("max_pool1d(8,64,4096) k=4 s=4", npu_ms, cpu_ms)

    ln = tp.randn(4096, 4096, device="npu")
    ln_cpu = ln.cpu()
    npu_ms, _ = bench(tp.linalg.norm, ln)
    cpu_ms, _ = bench(tp.linalg.norm, ln_cpu)
    report("linalg.norm(4096,4096)", npu_ms, cpu_ms)

    params = [tp.randn(1024, 1024, device="npu") for _ in range(64)]
    grads = [tp.randn(1024, 1024, device="npu") for _ in range(64)]
    params_cpu = [p.cpu() for p in params]
    grads_cpu = [g.cpu() for g in grads]
    npu_ms, _ = bench(tp._foreach_add, params, grads, alpha=0.01)
    cpu_ms, _ = bench(tp._foreach_add, params_cpu, grads_cpu, alpha=0.01)
    report("foreach_add 64 x (1024,1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._foreach_addcmul, params, grads, grads, 0.001)
    cpu_ms, _ = bench(tp._foreach_addcmul, params_cpu, grads_cpu, grads_cpu, 0.001)
    report("foreach_addcmul 64 x (1024,1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._foreach_abs, params)
    cpu_ms, _ = bench(tp._foreach_abs, params_cpu)
    report("foreach_abs 64 x (1024,1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._foreach_clamp_min, params, 0.0)
    cpu_ms, _ = bench(tp._foreach_clamp_min, params_cpu, 0.0)
    report("foreach_clamp_min 64 x (1024,1024)", npu_ms, cpu_ms)

    bnd = tp.rand(1000000).sort()[0]
    vals = tp.randn(1000000) * 2
    bnd_npu, vals_npu = bnd.to("npu"), vals.to("npu")
    npu_ms, _ = bench(tp.searchsorted, bnd_npu, vals_npu)
    cpu_ms, _ = bench(tp.searchsorted, bnd, vals)
    report("searchsorted 1e6 in 1e6", npu_ms, cpu_ms)
    npu_ms, _ = bench(tp.bucketize, vals_npu, bnd_npu)
    cpu_ms, _ = bench(tp.bucketize, vals, bnd)
    report("bucketize 1e6 in 1e6", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.argsort, vals_npu.view(1000, 1000), 1)
    cpu_ms, _ = bench(tp.argsort, vals.view(1000, 1000), 1)
    report("argsort(1000,1000)", npu_ms, cpu_ms)

    xl = tp.randn(4, 512, 512, device="npu").abs()
    xl_cpu = xl.cpu()
    npu_ms, _ = bench(tp.lgamma, xl)
    cpu_ms, _ = bench(tp.lgamma, xl_cpu)
    report("lgamma(4,512,512)", npu_ms, cpu_ms)

    xr = tp.randn(8, 1024, 1024, device="npu")
    xr_cpu = xr.cpu()
    npu_ms, _ = bench(tp.renorm, xr, 2.0, -1, 1.0)
    cpu_ms, _ = bench(tp.renorm, xr_cpu, 2.0, -1, 1.0)
    report("renorm(8,1024,1024) dim=-1", npu_ms, cpu_ms)

    xm = tp.randn(1000000, device="npu")
    mm = xm.gt(0)
    sm = tp.randn(int(mm.sum().item()), device="npu")
    xm_cpu, mm_cpu, sm_cpu = xm.cpu(), mm.cpu(), sm.cpu()
    npu_ms, _ = bench(tp.masked_scatter, xm, mm, sm)
    cpu_ms, _ = bench(tp.masked_scatter, xm_cpu, mm_cpu, sm_cpu)
    report("masked_scatter 1e6", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.arange, 1000000, dtype=tp.float32, device="npu")
    cpu_ms, _ = bench(tp.arange, 1000000, dtype=tp.float32)
    report("arange 1e6", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.linspace, 0.0, 1.0, 1000000, device="npu")
    cpu_ms, _ = bench(tp.linspace, 0.0, 1.0, 1000000)
    report("linspace 1e6", npu_ms, cpu_ms)

    xa = tp.randn(8, 1024, 1024, device="npu")
    xb = tp.randn(8, 1024, 1024, device="npu")
    xa_cpu, xb_cpu = xa.cpu(), xb.cpu()
    npu_ms, _ = bench(tp.divide, xa, xb)
    cpu_ms, _ = bench(tp.divide, xa_cpu, xb_cpu)
    report("divide(8,1024,1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.deg2rad, xa)
    cpu_ms, _ = bench(tp.deg2rad, xa_cpu)
    report("deg2rad(8,1024,1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(lambda t: t.numel(), xa)
    cpu_ms, _ = bench(lambda t: t.numel(), xa_cpu)
    report("numel(8,1024,1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(lambda t: t.is_contiguous(), xa.transpose(0, 1))
    cpu_ms, _ = bench(lambda t: t.is_contiguous(), xa_cpu.transpose(0, 1))
    report("is_contiguous(8M)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.rsub, xa, xb)
    cpu_ms, _ = bench(tp.rsub, xa_cpu, xb_cpu)
    report("rsub(8,1024,1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.divide, xa, xb, rounding_mode="floor")
    cpu_ms, _ = bench(tp.divide, xa_cpu, xb_cpu, rounding_mode="floor")
    report("div floor(8,1024,1024)", npu_ms, cpu_ms)

    ga = tp.randn(4096, device="npu")
    gb = tp.randn(4096, device="npu")
    npu_ms, _ = bench(tp.ger, ga, gb)
    cpu_ms, _ = bench(tp.ger, ga.cpu(), gb.cpu())
    report("ger(4096,4096)", npu_ms, cpu_ms)

    sq = tp.randn(16, 128, 128, device="npu")
    npu_ms, _ = bench(tp.slogdet, sq)
    cpu_ms, _ = bench(tp.slogdet, sq.cpu())
    report("slogdet 16x128x128", npu_ms, cpu_ms)

    tg = tp.rand(8, 1024, 1024, device="npu")
    tg_cpu = tg.cpu()
    npu_ms, _ = bench(tp._C.binary_cross_entropy_with_logits_backward, xa, xb, tg, None, None, 1)
    cpu_ms, _ = bench(tp._C.binary_cross_entropy_with_logits_backward, xa_cpu, xb_cpu, tg_cpu,
                      None, None, 1)
    report("bce logits grad(8M)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.randperm, 1000000, device="npu")
    cpu_ms, _ = bench(tp.randperm, 1000000)
    report("randperm 1e6", npu_ms, cpu_ms)

    qr_in = tp.randn(64, 128, device="npu")
    npu_ms, _ = bench(tp.linalg_qr, qr_in, mode="reduced")
    cpu_ms, _ = bench(tp.linalg_qr, qr_in.cpu(), mode="reduced")
    report("qr 64x128", npu_ms, cpu_ms)

    svd_in = tp.randn(32, 64, 48, device="npu")
    npu_ms, _ = bench(tp.svd, svd_in, some=True)
    cpu_ms, _ = bench(tp.svd, svd_in.cpu(), some=True)
    report("svd 32x64x48", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.angle, xa)
    cpu_ms, _ = bench(tp.angle, xa_cpu)
    report("angle(8x1024x1024)", npu_ms, cpu_ms)

    ac = tp.randn(512, 512, device="npu")
    ac_cpu = ac.cpu()
    npu_ms, _ = bench(tp.addmm_, ac, ac, ac, 1.0, 1.0)
    cpu_ms, _ = bench(tp.addmm_, ac_cpu, ac_cpu, ac_cpu, 1.0, 1.0)
    report("addmm_ 512x512", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._foreach_lerp, params, grads, 0.01)
    cpu_ms, _ = bench(tp._foreach_lerp, params_cpu, grads_cpu, 0.01)
    report("foreach_lerp 64 x (1024,1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._foreach_norm, params, 2.0)
    cpu_ms, _ = bench(tp._foreach_norm, params_cpu, 2.0)
    report("foreach_norm 64 x (1024,1024)", npu_ms, cpu_ms)

    mats_a = [tp.randn(128, 256, device="npu") for _ in range(16)]
    mats_b = [tp.randn(256, 128, device="npu") for _ in range(16)]
    mats_a_cpu = [m.cpu() for m in mats_a]
    mats_b_cpu = [m.cpu() for m in mats_b]
    npu_ms, _ = bench(tp._foreach_mm, mats_a, mats_b)
    cpu_ms, _ = bench(tp._foreach_mm, mats_a_cpu, mats_b_cpu)
    report("foreach_mm 16 x (128,256)x(256,128)", npu_ms, cpu_ms)
    npu_ms, _ = bench(tp._foreach_max, params)
    cpu_ms, _ = bench(tp._foreach_max, params_cpu)
    report("foreach_max 64 x (1024,1024)", npu_ms, cpu_ms)

    pos = tp.randn(4096, 4096, device="npu")
    pos_cpu = pos.cpu()
    npu_ms, _ = bench(tp.isposinf, pos)
    cpu_ms, _ = bench(tp.isposinf, pos_cpu)
    report("isposinf(4096,4096)", npu_ms, cpu_ms)
    ps = tp.randn(16, 64, 56, 56, device="npu")
    ps_cpu = ps.cpu()
    npu_ms, _ = bench(tp.pixel_shuffle, ps, 2)
    cpu_ms, _ = bench(tp.pixel_shuffle, ps_cpu, 2)
    report("pixel_shuffle(16,64,56,56)x2", npu_ms, cpu_ms)

    # scaled dot product attention: two products around a row-wise softmax
    q = tp.randn(4, 8, 256, 32, device="npu").mul(0.2)
    k = tp.randn(4, 8, 256, 32, device="npu").mul(0.2)
    v = tp.randn(4, 8, 256, 32, device="npu").mul(0.2)
    q_cpu, k_cpu, v_cpu = q.cpu(), k.cpu(), v.cpu()
    npu_ms, _ = bench(tp.scaled_dot_product_attention, q, k, v)
    cpu_ms, _ = bench(tp.scaled_dot_product_attention, q_cpu, k_cpu, v_cpu)
    report("sdpa (4,8,256,32)", npu_ms, cpu_ms)
    npu_ms, _ = bench(tp.scaled_dot_product_attention, q, k, v, is_causal=True)
    cpu_ms, _ = bench(tp.scaled_dot_product_attention, q_cpu, k_cpu, v_cpu, is_causal=True)
    report("sdpa causal (4,8,256,32)", npu_ms, cpu_ms)
    mask = tp.rand(4, 1, 256, 256, device="npu") > 0.2
    mask_cpu = mask.cpu()
    npu_ms, _ = bench(tp.scaled_dot_product_attention, q, k, v, attn_mask=mask)
    cpu_ms, _ = bench(tp.scaled_dot_product_attention, q_cpu, k_cpu, v_cpu,
                      attn_mask=mask_cpu)
    report("sdpa mask (4,8,256,32)", npu_ms, cpu_ms)

    scan = tp.randn(2048, 2048, device="npu")
    scan_cpu = scan.cpu()
    npu_ms, _ = bench(tp.cumsum_, scan, 1)
    cpu_ms, _ = bench(tp.cumsum_, scan_cpu, 1)
    report("cumsum_ 2048x2048", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.swish, xa)
    cpu_ms, _ = bench(tp.swish, xa_cpu)
    report("swish(8x1024x1024)", npu_ms, cpu_ms)

    dw_x = tp.randn(8, 64, 128, 128, device="npu")
    dw_w = tp.randn(64, 1, 3, 3, device="npu")
    dw_b = tp.randn(64, device="npu")
    dw_x_cpu, dw_w_cpu, dw_b_cpu = dw_x.cpu(), dw_w.cpu(), dw_b.cpu()
    dw_kwargs = dict(kernel_size=[3, 3], stride=[1, 1], padding=[1, 1], dilation=[1, 1])
    npu_ms, _ = bench(tp._C._conv_depthwise2d, self=dw_x, weight=dw_w, bias=dw_b, **dw_kwargs)
    cpu_ms, _ = bench(tp._C._conv_depthwise2d, self=dw_x_cpu, weight=dw_w_cpu,
                      bias=dw_b_cpu, **dw_kwargs)
    report("depthwise_conv2d(8,64,128,128)", npu_ms, cpu_ms)

    in_x = tp.randn(8, 32, 64, 64, device="npu")
    in_w = tp.randn(32, device="npu")
    in_b = tp.randn(32, device="npu")
    npu_ms, _ = bench(tp.instance_norm, in_x, in_w, in_b, None, None, True, 0.1, 1e-5)
    cpu_ms, _ = bench(tp.instance_norm, in_x.cpu(), in_w.cpu(), in_b.cpu(), None, None,
                      True, 0.1, 1e-5)
    report("instance_norm(8,32,64,64)", npu_ms, cpu_ms)

    cb_x = tp.randn(8, 64, 128, 128, device="npu")
    cb_w = tp.randn(64, 64, 3, 3, device="npu")
    cb_dy = tp.randn(8, 64, 128, 128, device="npu")
    cb_x_cpu, cb_w_cpu, cb_dy_cpu = cb_x.cpu(), cb_w.cpu(), cb_dy.cpu()
    cb_args = ([1, 1], [1, 1], [1, 1], 1)
    npu_ms, _ = bench(tp._C.conv2d_grad_input, cb_dy, cb_x, cb_w, *cb_args)
    cpu_ms, _ = bench(tp._C.conv2d_grad_input, cb_dy_cpu, cb_x_cpu, cb_w_cpu, *cb_args)
    report("conv2d_grad_input(8,64,128,128)", npu_ms, cpu_ms)
    npu_ms, _ = bench(tp._C.conv2d_grad_weight, cb_dy, cb_x, cb_w, *cb_args)
    cpu_ms, _ = bench(tp._C.conv2d_grad_weight, cb_dy_cpu, cb_x_cpu, cb_w_cpu, *cb_args)
    report("conv2d_grad_weight(64,64,3,3)", npu_ms, cpu_ms)
    npu_ms, _ = bench(tp._C.conv2d_grad_bias, cb_dy, cb_x, cb_w, *cb_args)
    cpu_ms, _ = bench(tp._C.conv2d_grad_bias, cb_dy_cpu, cb_x_cpu, cb_w_cpu, *cb_args)
    report("conv2d_grad_bias(64)", npu_ms, cpu_ms)
    npu_ms, _ = bench(tp._C.instance_norm_backward, cb_dy, in_x, in_w, in_b, None, None,
                      True, 1e-5)
    cpu_ms, _ = bench(tp._C.instance_norm_backward, cb_dy.cpu(), in_x.cpu(), in_w.cpu(),
                      in_b.cpu(), None, None, True, 1e-5)
    report("instance_norm_backward(8,32,64,64)", npu_ms, cpu_ms)

    bn_x = tp.randn(8, 64, 128, 128, device="npu")
    bn_w = tp.randn(64, device="npu")
    bn_x_cpu, bn_w_cpu = bn_x.cpu(), bn_w.cpu()
    bn_mean, bn_invstd = _channel_stats(bn_x_cpu, 1e-5)
    bn_mean_npu, bn_invstd_npu = bn_mean.to("npu"), bn_invstd.to("npu")
    npu_ms, _ = bench(tp.batch_norm_stats, bn_x, 1e-5)
    cpu_ms, _ = bench(_channel_stats, bn_x_cpu, 1e-5)
    report("batch_norm_stats(8,64,128,128)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.batch_norm_elemt, bn_x, bn_w, None, bn_mean_npu, bn_invstd_npu, 1e-5)
    cpu_ms, _ = bench(_bn_elemt, bn_x_cpu, bn_w_cpu, bn_mean, bn_invstd, 1e-5)
    report("batch_norm_elemt(8,64,128,128)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._C.native_batch_norm_backward, cb_dy, bn_x, bn_w, None, None,
                      bn_mean_npu, bn_invstd_npu, True, 1e-5, [True, True, True])
    cpu_ms, _ = bench(tp._C.native_batch_norm_backward, cb_dy.cpu(), bn_x_cpu, bn_w_cpu,
                      None, None, bn_mean, bn_invstd, True, 1e-5, [True, True, True])
    report("native_batch_norm_backward(8,64,128,128)", npu_ms, cpu_ms)

    bn_sum, bn_sum_xmu, _, _ = _bn_reduce_host(cb_dy_cpu, bn_x_cpu, bn_mean, bn_invstd)
    bn_sum_npu, bn_sumx_npu = bn_sum.to("npu"), bn_sum_xmu.to("npu")
    bn_count = tp.tensor([float(bn_x_cpu.numel() // bn_x_cpu.size(1))])
    npu_ms, _ = bench(tp._C.batch_norm_backward_reduce, cb_dy, bn_x, bn_mean_npu, bn_invstd_npu,
                      bn_w, True, True, True)
    cpu_ms, _ = bench(_bn_reduce_host, cb_dy_cpu, bn_x_cpu, bn_mean, bn_invstd)
    report("batch_norm_backward_reduce(8,64,128,128)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._C.batch_norm_backward_elemt, cb_dy, bn_x, bn_mean_npu, bn_invstd_npu,
                      bn_w, bn_sum_npu, bn_sumx_npu, bn_count.to("npu"))
    cpu_ms, _ = bench(_bn_elemt_backward_host, cb_dy_cpu, bn_x_cpu, bn_mean, bn_invstd,
                      bn_w_cpu, bn_sum, bn_sum_xmu, bn_count)
    report("batch_norm_backward_elemt(8,64,128,128)", npu_ms, cpu_ms)

    ub_sizes = [16, 512, 64]
    ub_grad = tp.randn(16, 510, 64, device="npu")
    ub_grad_cpu = ub_grad.cpu()
    npu_ms, _ = bench(tp._C.unfold_backward, ub_grad, ub_sizes, 1, 3, 1)
    cpu_ms, _ = bench(tp._C.unfold_backward, ub_grad_cpu, ub_sizes, 1, 3, 1)
    report("unfold_backward(16,510,64)", npu_ms, cpu_ms)

    ml_scores = tp.randn(1024, 20, device="npu")
    ml_target = tp.tensor([[i % 20] + [-1] * 19 for i in range(1024)],
                          dtype=tp.int64, device="npu")
    npu_ms, _ = bench(tp._C.multilabel_margin_loss_forward, ml_scores, ml_target, 1)
    cpu_ms, _ = bench(tp._C.multilabel_margin_loss_forward, ml_scores.cpu(),
                      ml_target.cpu(), 1)
    report("multilabel_margin_loss_forward(1024,20)", npu_ms, cpu_ms)

    cc_parts = [tp.randn(1021, 256, device="npu"), tp.randn(977, 256, device="npu")]
    cc_parts_cpu = [p.cpu() for p in cc_parts]
    npu_ms, _ = bench(tp._C._chunk_cat, cc_parts, 0, 8)
    cpu_ms, _ = bench(_chunk_cat_host, cc_parts_cpu, 8)
    report("_chunk_cat(2x(1021,256))", npu_ms, cpu_ms)

    cm_x = tp.randn(4096, 128, device="npu")
    cm_x_cpu = cm_x.cpu()
    cm_v = tp.zeros([4096, 128], device="npu")
    cm_i = tp.zeros([4096, 128], dtype=tp.int64, device="npu")
    cm_v_cpu = tp.zeros([4096, 128])
    cm_i_cpu = tp.zeros([4096, 128], dtype=tp.int64)
    npu_ms, _ = bench(tp._C._cummax_helper, cm_x, cm_v, cm_i, 1)
    cpu_ms, _ = bench(_cum_extreme_helper_host, cm_x_cpu, cm_v_cpu, cm_i_cpu, 1, True)
    report("_cummax_helper(4096,128)", npu_ms, cpu_ms)

    ov_x = tp.randn(8, 64, 56, 56, device="npu")
    ov_w = tp.randn(64, 64, 3, 3, device="npu")
    ov_b = tp.randn(64, device="npu")
    ov_args = ([1, 1], [1, 1], [1, 1], False, [], 1)
    npu_ms, _ = bench(tp._C.convolution_overrideable, ov_x, ov_w, ov_b, *ov_args)
    cpu_ms, _ = bench(tp._C.convolution_overrideable, ov_x.cpu(), ov_w.cpu(),
                      ov_b.cpu(), *ov_args)
    report("convolution_overrideable(8,64,56,56)", npu_ms, cpu_ms)

    ip_rows = list(range(512))
    ip_index = tp.tensor(ip_rows, dtype=tp.int64)
    ip_vals = tp.randn(512, 1024, device="npu")
    ip_base = tp.zeros(4096, 1024, device="npu")
    npu_ms, _ = bench(tp._C._index_put_impl_, ip_base, [ip_index.to("npu")], ip_vals,
                      False, False)
    cpu_ms, _ = bench(tp._C._index_put_impl_, ip_base.cpu(), [ip_index], ip_vals.cpu(),
                      False, False)
    report("_index_put_impl_(4096,1024)", npu_ms, cpu_ms)

    vm = tp.randn(2048, 2048, device="npu")
    vm_cpu = vm.cpu()
    npu_ms, _ = bench(tp.var_mean, vm)
    cpu_ms, _ = bench(tp.var_mean, vm_cpu)
    report("var_mean(2048x2048)", npu_ms, cpu_ms)

    rr_x = tp.randn(512, 512, device="npu")
    rr_x_cpu = rr_x.cpu()
    rr_n = tp.zeros([512, 512], device="npu")
    rr_n_cpu = tp.zeros([512, 512])
    npu_ms, _ = bench(tp._C.rrelu_with_noise, rr_x, rr_n, 0.125, 1.0 / 3.0, True, None)
    cpu_ms, _ = bench(tp._C.rrelu_with_noise, rr_x_cpu, rr_n_cpu, 0.125, 1.0 / 3.0,
                      True, None)
    report("rrelu_with_noise train (512x512)", npu_ms, cpu_ms)

    rr_dy = tp.randn(512, 512, device="npu")
    rr_dy_cpu = rr_dy.cpu()
    npu_ms, _ = bench(tp._C.rrelu_with_noise_backward, rr_dy, rr_x, rr_n, 0.125,
                      1.0 / 3.0, True, False)
    cpu_ms, _ = bench(tp._C.rrelu_with_noise_backward, rr_dy_cpu, rr_x_cpu, rr_n_cpu,
                      0.125, 1.0 / 3.0, True, False)
    report("rrelu_with_noise_backward (512x512)", npu_ms, cpu_ms)

    amp_grads = [tp.randn(1024, 1024, device="npu") for _ in range(4)]
    amp_grads_cpu = [g.cpu() for g in amp_grads]
    amp_found = tp.zeros(1, device="npu")
    amp_found_cpu = tp.zeros(1)
    amp_inv = tp.tensor(0.5, device="npu")
    amp_inv_cpu = tp.tensor(0.5)
    npu_ms, _ = bench(tp._C._amp_foreach_non_finite_check_and_unscale_, amp_grads,
                      amp_found, amp_inv)
    cpu_ms, _ = bench(tp._C._amp_foreach_non_finite_check_and_unscale_, amp_grads_cpu,
                      amp_found_cpu, amp_inv_cpu)
    report("_amp_foreach_non_finite_check_and_unscale_(4x1M)", npu_ms, cpu_ms)

    df_x = tp.randn(1024, 1024, device="npu")
    df_x_cpu = df_x.cpu()
    npu_ms, _ = bench(tp.diagflat, df_x, 2)
    cpu_ms, _ = bench(tp.diagflat, df_x_cpu, 2)
    report("diagflat(1024x1024, offset=2)", npu_ms, cpu_ms)

    xl_a = tp.randn(1024, 1024, device="npu")
    xl_b = tp.rand(1024, 1024, device="npu").add(0.5)
    xl_a_cpu, xl_b_cpu = xl_a.cpu(), xl_b.cpu()
    npu_ms, _ = bench(tp.xlogy, xl_a, xl_b)
    cpu_ms, _ = bench(tp.xlogy, xl_a_cpu, xl_b_cpu)
    report("xlogy(1024x1024)", npu_ms, cpu_ms)

    am_x = tp.randn(8, 32, 56, 56, device="npu")
    am_x_cpu = am_x.cpu()
    _, am_idx = tp.adaptive_max_pool2d_with_indices(am_x, [14, 14])
    _, am_idx_cpu = tp.adaptive_max_pool2d_with_indices(am_x_cpu, [14, 14])
    am_dy = tp.randn(8, 32, 14, 14, device="npu")
    am_dy_cpu = am_dy.cpu()
    npu_ms, _ = bench(tp.adaptive_max_pool2d_with_indices_backward, am_dy, am_x,
                      [14, 14], am_idx)
    cpu_ms, _ = bench(tp.adaptive_max_pool2d_with_indices_backward, am_dy_cpu, am_x_cpu,
                      [14, 14], am_idx_cpu)
    report("adaptive_max_pool2d_with_indices_backward(8,32,56,56)", npu_ms, cpu_ms)

    mu_x = tp.randn(8, 32, 56, 56, device="npu")
    mu_x_cpu = mu_x.cpu()
    _, mu_idx = tp.max_pool2d_with_indices(mu_x, 2, 2)
    _, mu_idx_cpu = tp.max_pool2d_with_indices(mu_x_cpu, 2, 2)
    npu_ms, _ = bench(tp.max_unpool2d_backward, mu_x, mu_idx, [56, 56])
    cpu_ms, _ = bench(tp.max_unpool2d_backward, mu_x_cpu, mu_idx_cpu, [56, 56])
    report("max_unpool2d_backward(8,32,56,56)", npu_ms, cpu_ms)

    bn_x = tp.randn(16, 64, 32, 32, device="npu")
    bn_x_cpu = bn_x.cpu()
    bn_w = tp.rand(64, device="npu").add(0.5)
    bn_w_cpu = bn_w.cpu()
    bn_dy = tp.randn(16, 64, 32, 32, device="npu")
    bn_dy_cpu = bn_dy.cpu()
    npu_ms, _ = bench(tp.batch_norm_backward, bn_dy, bn_x, bn_w, None, None, True, 1e-5)
    cpu_ms, _ = bench(tp.batch_norm_backward, bn_dy_cpu, bn_x_cpu, bn_w_cpu, None, None,
                      True, 1e-5)
    report("batch_norm_backward training(16,64,32,32)", npu_ms, cpu_ms)

    fc_src = [tp.randn(1024, 1024, device="npu") for _ in range(4)]
    fc_dst = [tp.empty_like(t) for t in fc_src]
    fc_src_cpu = [t.cpu() for t in fc_src]
    fc_dst_cpu = [tp.empty_like(t) for t in fc_src_cpu]
    npu_ms, _ = bench(tp._foreach_copy_, fc_dst, fc_src, False)
    cpu_ms, _ = bench(tp._foreach_copy_, fc_dst_cpu, fc_src_cpu, False)
    report("_foreach_copy_(4x1M)", npu_ms, cpu_ms)

    lc = tp.randn(256, 256, device="npu")
    lc = lc @ lc.transpose(0, 1) + tp.eye(256, device="npu") * 256
    lc_cpu = lc.cpu()
    npu_ms, _ = bench(tp.cholesky, lc, False)
    cpu_ms, _ = bench(tp.cholesky, lc_cpu, False)
    report("cholesky(256,256)", npu_ms, cpu_ms)

    cc_a = tp.randn(1024, 3, device="npu")
    cc_b = tp.randn(1024, 3, device="npu")
    cc_a_cpu = cc_a.cpu()
    cc_b_cpu = cc_b.cpu()
    npu_ms, _ = bench(tp.cross, cc_a, cc_b, 1)
    cpu_ms, _ = bench(tp.cross, cc_a_cpu, cc_b_cpu, 1)
    report("cross(1024,3)", npu_ms, cpu_ms)

    mp = tp.randn(32, 64, 64, device="npu")
    mp_cpu = mp.cpu()
    npu_ms, _ = bench(tp.matrix_power, mp, 3)
    cpu_ms, _ = bench(tp.matrix_power, mp_cpu, 3)
    report("matrix_power(32,64,64)^3", npu_ms, cpu_ms)

    kn_a = tp.randn(4, 8, 8, device="npu")
    kn_b = tp.randn(4, 8, 8, device="npu")
    kn_a_cpu, kn_b_cpu = kn_a.cpu(), kn_b.cpu()
    npu_ms, _ = bench(tp.kron, kn_a, kn_b)
    cpu_ms, _ = bench(tp.kron, kn_a_cpu, kn_b_cpu)
    report("kron(4,8,8)", npu_ms, cpu_ms)

    df = tp.randn(64, 1024, device="npu")
    df_cpu = df.cpu()
    npu_ms, _ = bench(tp.diff, df, 1, 1)
    cpu_ms, _ = bench(tp.diff, df_cpu, 1, 1)
    report("diff(64,1024) n=1 dim=1", npu_ms, cpu_ms)

    r90 = tp.randn(16, 512, 512, device="npu")
    r90_cpu = r90.cpu()
    npu_ms, _ = bench(tp.rot90, r90, 1, [1, 2])
    cpu_ms, _ = bench(tp.rot90, r90_cpu, 1, [1, 2])
    report("rot90(16,512,512) k=1", npu_ms, cpu_ms)

    nm = tp.randn(64, 1024, device="npu")
    nm_holes = (tp.arange(64).reshape(64, 1).expand(64, 1024) == 0).to("npu")
    nm = nm.masked_fill(nm_holes, float("nan"))
    nm_cpu = nm.cpu()
    npu_ms, _ = bench(tp.nanmean, nm, 1)
    cpu_ms, _ = bench(tp.nanmean, nm_cpu, 1)
    report("nanmean(64,1024) dim=1", npu_ms, cpu_ms)

    bt_a = tp.randn(4096, 1, device="npu")
    bt_b = tp.randn(4096, device="npu")
    bt_a_cpu, bt_b_cpu = bt_a.cpu(), bt_b.cpu()
    npu_ms, _ = bench(tp.broadcast_tensors, bt_a, bt_b)
    cpu_ms, _ = bench(tp.broadcast_tensors, bt_a_cpu, bt_b_cpu)
    report("broadcast_tensors(4096x1,4096)", npu_ms, cpu_ms)

    vd = tp.randn(1024, device="npu")
    vd_cpu = vd.cpu()
    npu_ms, _ = bench(tp.vander, vd, 64)
    cpu_ms, _ = bench(tp.vander, vd_cpu, 64)
    report("vander(1024) N=64", npu_ms, cpu_ms)

    ss = tp.randn(256, 256, device="npu")
    ss_row = tp.randn(256, device="npu")
    ss_cpu, ss_row_cpu = ss.cpu(), ss_row.cpu()
    npu_ms, _ = bench(tp.select_scatter, ss, ss_row, 0, 0)
    cpu_ms, _ = bench(tp.select_scatter, ss_cpu, ss_row_cpu, 0, 0)
    report("select_scatter(256,256)", npu_ms, cpu_ms)

    bd_blocks = [tp.randn(128, 128, device="npu") for _ in range(4)]
    bd_cpu = [b.cpu() for b in bd_blocks]
    npu_ms, _ = bench(tp.block_diag, *bd_blocks)
    cpu_ms, _ = bench(tp.block_diag, *bd_cpu)
    report("block_diag(4x128x128)", npu_ms, cpu_ms)

    circ = tp.rand(4096, 1024, device="npu").mul(1.2).add(1.25)
    circ_cpu = circ.cpu()
    for name in ("sec", "csc", "cot"):
        op = getattr(tp, name)
        npu_ms, _ = bench(op, circ)
        cpu_ms, _ = bench(op, circ_cpu)
        report(f"{name}(4096x1024)", npu_ms, cpu_ms)

    cs_a = tp.randn(4096, 1024, device="npu")
    cs_b = tp.randn(4096, 1024, device="npu")
    cs_a_cpu, cs_b_cpu = cs_a.cpu(), cs_b.cpu()
    npu_ms, _ = bench(tp.copysign, cs_a, cs_b)
    cpu_ms, _ = bench(tp.copysign, cs_a_cpu, cs_b_cpu)
    report("copysign(4096x1024)", npu_ms, cpu_ms)

    sq_b = tp.randn(4096, 1024, device="npu")
    sq_b_cpu = sq_b.cpu()
    npu_ms, _ = bench(tp.squared_difference, cs_a, sq_b)
    cpu_ms, _ = bench(tp.squared_difference, cs_a_cpu, sq_b_cpu)
    report("squared_difference(4096x1024)", npu_ms, cpu_ms)

    en = tp.rand(4096, 1024, device="npu").add(0.5)
    en_cpu = en.cpu()
    npu_ms, _ = bench(tp.entr, en)
    cpu_ms, _ = bench(tp.entr, en_cpu)
    report("entr(4096x1024)", npu_ms, cpu_ms)

    nd = tp.randn(4096, 1024, device="npu")
    nd_cpu = nd.cpu()
    npu_ms, _ = bench(tp.ndtr, nd)
    cpu_ms, _ = bench(tp.ndtr, nd_cpu)
    report("ndtr(4096x1024)", npu_ms, cpu_ms)

    sg = tp.randn(4096, 1024, device="npu")
    su = tp.randn(4096, 1024, device="npu")
    sg_cpu, su_cpu = sg.cpu(), su.cpu()
    npu_ms, _ = bench(tp.silu_mul, sg, su)
    cpu_ms, _ = bench(tp.silu_mul, sg_cpu, su_cpu)
    report("silu_mul(4096x1024)", npu_ms, cpu_ms)

    sp = tp.randn(4096, 2048, device="npu")
    sp_cpu = sp.cpu()
    npu_ms, _ = bench(tp.silu_and_mul, sp)
    cpu_ms, _ = bench(tp.silu_and_mul, sp_cpu)
    report("silu_and_mul(4096x2048)", npu_ms, cpu_ms)

    pe = tp.randn(4096, 256, device="npu")
    pe2 = tp.randn(4096, 256, device="npu")
    pe_cpu, pe2_cpu = pe.cpu(), pe2.cpu()
    npu_ms, _ = bench(tp.sum_squared_error, pe, pe2)
    cpu_ms, _ = bench(tp.sum_squared_error, pe_cpu, pe2_cpu)
    report("sum_squared_error(4096x256)", npu_ms, cpu_ms)

    pd = tp.randn(2048, 256, device="npu")
    pd2 = tp.randn(2048, 256, device="npu")
    pd_cpu, pd2_cpu = pd.cpu(), pd2.cpu()
    npu_ms, _ = bench(tp.pairwise_distance, pd, pd2)
    cpu_ms, _ = bench(tp.pairwise_distance, pd_cpu, pd2_cpu)
    report("pairwise_distance(2048x256)", npu_ms, cpu_ms)

    tr = tp.randn(4096, 256, device="npu")
    tr_cpu = tr.cpu()
    npu_ms, _ = bench(tp.trapezoid, tr, dx=0.5)
    cpu_ms, _ = bench(tp.trapezoid, tr_cpu, dx=0.5)
    report("trapezoid(4096x256)", npu_ms, cpu_ms)

    sbg = tp.randn(4096, 1024, device="npu")
    sbu = tp.randn(4096, 1024, device="npu")
    sbd = tp.randn(4096, 1024, device="npu")
    sbg_cpu, sbu_cpu, sbd_cpu = sbg.cpu(), sbu.cpu(), sbd.cpu()
    npu_ms, _ = bench(tp.silu_mul_backward, sbd, sbg, sbu)
    cpu_ms, _ = bench(tp.silu_mul_backward, sbd_cpu, sbg_cpu, sbu_cpu)
    report("silu_mul_backward(4096x1024)", npu_ms, cpu_ms)

    hl_a = tp.randn(4096, 256, device="npu")
    hl_b = tp.randn(4096, 256, device="npu")
    hl_a_cpu, hl_b_cpu = hl_a.cpu(), hl_b.cpu()
    npu_ms, _ = bench(tp.huber_loss, hl_a, hl_b, reduction=1, delta=1.0)
    cpu_ms, _ = bench(tp.huber_loss, hl_a_cpu, hl_b_cpu, reduction=1, delta=1.0)
    report("huber_loss(4096x256)", npu_ms, cpu_ms)

    mn = tp.randn(1024, 128, 128, device="npu")
    mn_cpu = mn.cpu()
    npu_ms, _ = bench(tp.linalg_matrix_norm, mn, "fro")
    cpu_ms, _ = bench(tp.linalg_matrix_norm, mn_cpu, "fro")
    report("linalg_matrix_norm(1024x128x128, fro)", npu_ms, cpu_ms)

    cd = tp.randn(256, 128, 128, device="npu")
    cd_cpu = cd.cpu()
    npu_ms, _ = bench(tp.linalg_cond, cd)
    cpu_ms, _ = bench(tp.linalg_cond, cd_cpu)
    report("linalg_cond(256x128x128)", npu_ms, cpu_ms)

    rk = tp.randn(1024, 128, 128, device="npu")
    rk_cpu = rk.cpu()
    npu_ms, _ = bench(tp.linalg_matrix_rank, rk)
    cpu_ms, _ = bench(tp.linalg_matrix_rank, rk_cpu)
    report("linalg_matrix_rank(1024x128x128)", npu_ms, cpu_ms)

    ps = tp.rand(4096, 256, device="npu").mul(2)
    pt = tp.rand(4096, 256, device="npu").mul(3)
    ps_cpu, pt_cpu = ps.cpu(), pt.cpu()
    npu_ms, _ = bench(tp.poisson_nll_loss, ps, pt, log_input=False, full=True,
                      reduction=1)
    cpu_ms, _ = bench(tp.poisson_nll_loss, ps_cpu, pt_cpu, log_input=False, full=True,
                      reduction=1)
    report("poisson_nll_loss(4096x256)", npu_ms, cpu_ms)

    ml = tp.randn(2048, 4096, device="npu")
    mt = tp.rand(2048, 4096, device="npu").round()
    ml_cpu, mt_cpu = ml.cpu(), mt.cpu()
    npu_ms, _ = bench(tp.multilabel_soft_margin_loss, ml, mt, 1)
    cpu_ms, _ = bench(tp.multilabel_soft_margin_loss, ml_cpu, mt_cpu, 1)
    report("multilabel_soft_margin_loss(2048x4096)", npu_ms, cpu_ms)

    ta = tp.randn(4096, 256, device="npu")
    tbb = tp.randn(4096, 256, device="npu")
    tc = tp.randn(4096, 256, device="npu")
    ta_cpu, tbb_cpu, tc_cpu = ta.cpu(), tbb.cpu(), tc.cpu()
    npu_ms, _ = bench(tp.triplet_margin_loss, ta, tbb, tc, 1.0, 2.0, 1e-6, True, 1)
    cpu_ms, _ = bench(tp.triplet_margin_loss, ta_cpu, tbb_cpu, tc_cpu, 1.0, 2.0, 1e-6,
                      True, 1)
    report("triplet_margin_loss(4096x256)", npu_ms, cpu_ms)

    lc = tp.randn(4096, 512, device="npu")
    lc_cpu = lc.cpu()
    npu_ms, _ = bench(tp.logcumsumexp, lc, 1)
    cpu_ms, _ = bench(tp.logcumsumexp, lc_cpu, 1)
    report("logcumsumexp(4096x512, dim=1)", npu_ms, cpu_ms)

    fr = tp.randn(1024, 128, 128, device="npu")
    fr_cpu = fr.cpu()
    npu_ms, _ = bench(tp.frobenius_norm, fr, [1, 2])
    cpu_ms, _ = bench(tp.frobenius_norm, fr_cpu, [1, 2])
    report("frobenius_norm(1024x128x128, dims=[1,2])", npu_ms, cpu_ms)

    st_a = tp.randn(256, 512, 512, device="npu").triu()
    st_a = st_a + tp.eye(512, device="npu").mul(8.0)
    st_b = tp.randn(256, 512, 128, device="npu")
    st_a_cpu, st_b_cpu = st_a.cpu(), st_b.cpu()
    npu_ms, _ = bench(tp.linalg.solve_triangular, st_a, st_b, True, True, False)
    cpu_ms, _ = bench(tp.linalg.solve_triangular, st_a_cpu, st_b_cpu, True, True, False)
    report("linalg.solve_triangular(256x512x512, 512x128)", npu_ms, cpu_ms)

    md = [tp.randn(512, 1024, device="npu"), tp.randn(1024, 256, device="npu"),
          tp.randn(256, 512, device="npu")]
    md_cpu = [t.cpu() for t in md]
    npu_ms, _ = bench(tp.linalg_multi_dot, md)
    cpu_ms, _ = bench(tp.linalg_multi_dot, md_cpu)
    report("linalg.multi_dot(512x1024, 1024x256, 256x512)", npu_ms, cpu_ms)

    cp_a = tp.randn(1024, device="npu")
    cp_b = tp.randn(512, device="npu")
    cp_c = tp.randn(64, device="npu")
    cp_a_cpu, cp_b_cpu, cp_c_cpu = cp_a.cpu(), cp_b.cpu(), cp_c.cpu()
    npu_ms, _ = bench(tp.cartesian_prod, cp_a, cp_b, cp_c)
    cpu_ms, _ = bench(tp.cartesian_prod, cp_a_cpu, cp_b_cpu, cp_c_cpu)
    report("cartesian_prod(1024, 512, 64)", npu_ms, cpu_ms)

    ic = tp.randn(64, 3 * 3 * 3, 126 * 126, device="npu")
    ic_cpu = ic.cpu()
    npu_ms, _ = bench(tp.im2col_backward, ic, [64, 3, 128, 128], [3, 3], [1, 1],
                      [0, 0], [1, 1])
    cpu_ms, _ = bench(tp.im2col_backward, ic_cpu, [64, 3, 128, 128], [3, 3],
                      [1, 1], [0, 0], [1, 1])
    report("im2col_backward(64x3x128x128, 3x3)", npu_ms, cpu_ms)

    ct = tp.randn(4096, 512, device="npu")
    ct_cpu = ct.cpu()
    npu_ms, _ = bench(tp.cumulative_trapezoid, ct, None, 1.0, 1)
    cpu_ms, _ = bench(tp.cumulative_trapezoid, ct_cpu, None, 1.0, 1)
    report("cumulative_trapezoid(4096x512, dim=1)", npu_ms, cpu_ms)

    bi_a = tp.rand(4096, 4, device="npu")
    bi_b = tp.rand(4096, 4, device="npu")
    bi_a = tp.stack([bi_a[:, 0], bi_a[:, 1], bi_a[:, 0] + 0.5, bi_a[:, 1] + 0.5], 1)
    bi_b = tp.stack([bi_b[:, 0], bi_b[:, 1], bi_b[:, 0] + 0.5, bi_b[:, 1] + 0.5], 1)
    bi_a_cpu, bi_b_cpu = bi_a.cpu(), bi_b.cpu()
    npu_ms, _ = bench(tp.box_iou, bi_a, bi_b)
    cpu_ms, _ = bench(tp.box_iou, bi_a_cpu, bi_b_cpu)
    report("box_iou(4096x4, 4096x4)", npu_ms, cpu_ms)

    ud = tp.randint(0, 1024, (256, 512, 64), device="npu")
    ud_cpu = ud.cpu()
    npu_ms, _ = bench(tp.unique_dim, ud, 1, True, True, True)
    cpu_ms, _ = bench(tp.unique_dim, ud_cpu, 1, True, True, True)
    report("unique_dim(256x512x64, dim=1)", npu_ms, cpu_ms)

    cg = tp.randn(4096, 256, device="npu")
    cs = tp.randn(4096, 256, device="npu")
    cg_cpu, cs_cpu = cg.cpu(), cs.cpu()
    npu_ms, _ = bench(tp.clamp_backward, cg, cs, -0.5, 0.5)
    cpu_ms, _ = bench(tp.clamp_backward, cg_cpu, cs_cpu, -0.5, 0.5)
    report("clamp_backward(4096x256)", npu_ms, cpu_ms)

    ce1 = tp.randn(4096, 256, device="npu")
    ce2 = tp.randn(4096, 256, device="npu")
    ce_lab = tp.ones(4096, dtype=tp.int64, device="npu")
    ce1_cpu, ce2_cpu, ce_lab_cpu = ce1.cpu(), ce2.cpu(), ce_lab.cpu()
    npu_ms, _ = bench(tp.cosine_embedding_loss, ce1, ce2, ce_lab, 0.5, 1)
    cpu_ms, _ = bench(tp.cosine_embedding_loss, ce1_cpu, ce2_cpu, ce_lab_cpu, 0.5, 1)
    report("cosine_embedding_loss(4096x256)", npu_ms, cpu_ms)
    ce_g = tp.randn(4096, device="npu")
    ce_g_cpu = ce_g.cpu()
    npu_ms, _ = bench(tp.tp_cosine_embedding_loss_backward, ce_g, ce1, ce2, ce_lab, 0.5, 0)
    cpu_ms, _ = bench(tp.tp_cosine_embedding_loss_backward, ce_g_cpu, ce1_cpu, ce2_cpu,
                      ce_lab_cpu, 0.5, 0)
    report("cosine_embedding_loss_backward(4096x256)", npu_ms, cpu_ms)

    lc_in = tp.randn(256, 128, 64, device="npu")
    lc_co = tp.randn(512, 256, device="npu")
    lc_in_cpu, lc_co_cpu = lc_in.cpu(), lc_co.cpu()
    npu_ms, _ = bench(tp._C._compute_linear_combination, lc_in, lc_co)
    cpu_ms, _ = bench(tp._C._compute_linear_combination, lc_in_cpu, lc_co_cpu)
    report("_compute_linear_combination(256x128x64, 512x256)", npu_ms, cpu_ms)

    ci = tp.randint(0, 4096, (100000,), device="npu")
    ci_cpu = ci.cpu()
    npu_ms, _ = bench(tp._C._convert_indices_from_coo_to_csr, ci, 4096)
    cpu_ms, _ = bench(tp._C._convert_indices_from_coo_to_csr, ci_cpu, 4096)
    report("_convert_indices_from_coo_to_csr(100000, 4096)", npu_ms, cpu_ms)

    nn_x = tp.randn(1024, 1024, device="npu")
    nn_x_cpu = nn_x.cpu()
    npu_ms, _ = bench(tp._C.native_norm, nn_x, 2.0)
    cpu_ms, _ = bench(tp.norm, nn_x_cpu, 2.0)
    report("native_norm(1024x1024)", npu_ms, cpu_ms)

    tb_g = tp.randn(1024, device="npu")
    tb_x = tp.randn(1025, device="npu")
    tb_g_cpu, tb_x_cpu = tb_g.cpu(), tb_x.cpu()
    npu_ms, _ = bench(tp._C._trapezoid_backward, tb_g, tb_x, [1024, 1025], 1.0, 1)
    cpu_ms, _ = bench(tp._C._trapezoid_backward, tb_g_cpu, tb_x_cpu, [1024, 1025], 1.0, 1)
    report("_trapezoid_backward(1024x1025)", npu_ms, cpu_ms)

    fma_a = tp.randn(1024, 1024, device="npu")
    fma_b = tp.randn(1024, 1024, device="npu")
    fma_c = tp.randn(1024, device="npu")
    fma_a_cpu, fma_b_cpu, fma_c_cpu = fma_a.cpu(), fma_b.cpu(), fma_c.cpu()
    npu_ms, _ = bench(tp._C.fused_mul_add, fma_a, fma_b, fma_c)
    cpu_ms, _ = bench(tp._C.fused_mul_add, fma_a_cpu, fma_b_cpu, fma_c_cpu)
    report("fused_mul_add(1024x1024)", npu_ms, cpu_ms)

    fp_base = tp.rand(1024, 1024, device="npu").add(0.1)
    fp_base_cpu = fp_base.cpu()
    npu_ms, _ = bench(lambda: fp_base.float_power_(1.0))
    cpu_ms, _ = bench(lambda: fp_base_cpu.float_power_(1.0))
    report("float_power_(1024x1024)", npu_ms, cpu_ms)

    fu_a = tp.randn(1024, 1024, device="npu")
    fu_d = tp.randn(1024, 1024, device="npu")
    fu_a_cpu, fu_d_cpu = fu_a.cpu(), fu_d.cpu()
    npu_ms, _ = bench(tp._C.forward_relu, fu_a, fu_d)
    cpu_ms, _ = bench(tp._C.forward_relu, fu_a_cpu, fu_d_cpu)
    report("forward_relu(1024x1024)", npu_ms, cpu_ms)

    fm_b = tp.rand(1024, 1024, device="npu").add(0.5)
    fm_db = tp.randn(1024, 1024, device="npu")
    fm_b_cpu, fm_db_cpu = fm_b.cpu(), fm_db.cpu()
    npu_ms, _ = bench(tp._C.forward_mul, fu_a, fu_d, fm_b, fm_db)
    cpu_ms, _ = bench(tp._C.forward_mul, fu_a_cpu, fu_d_cpu, fm_b_cpu, fm_db_cpu)
    report("forward_mul(1024x1024)", npu_ms, cpu_ms)

    fmm_a = tp.randn(512, 512, device="npu")
    fmm_da = tp.randn(512, 512, device="npu")
    fmm_b = tp.randn(512, 512, device="npu")
    fmm_db = tp.randn(512, 512, device="npu")
    fmm = (fmm_a.cpu(), fmm_da.cpu(), fmm_b.cpu(), fmm_db.cpu())
    npu_ms, _ = bench(tp._C.forward_mm, fmm_a, fmm_da, fmm_b, fmm_db)
    cpu_ms, _ = bench(tp._C.forward_mm, *fmm)
    report("forward_mm(512x512)", npu_ms, cpu_ms)

    pb_grad = tp.randn(1024, 1024, device="npu")
    pb_x = tp.randn(1024, 1024, device="npu")
    pb_w = tp.randn(1, 1024, device="npu")
    pb = (pb_grad.cpu(), pb_x.cpu(), pb_w.cpu())
    npu_ms, _ = bench(tp._C._prelu_kernel_backward, pb_grad, pb_x, pb_w)
    cpu_ms, _ = bench(tp._C._prelu_kernel_backward, *pb)
    report("_prelu_kernel_backward(1024x1024)", npu_ms, cpu_ms)

    ri_counts = tp.randint(0, 4, (1 << 20,), device="npu")
    ri_counts_cpu = ri_counts.cpu()
    npu_ms, _ = bench(tp.repeat_interleave, ri_counts)
    cpu_ms, _ = bench(tp.repeat_interleave, ri_counts_cpu)
    report("repeat_interleave.Tensor(1M)", npu_ms, cpu_ms)

    do_x = tp.randn(4096, 1024, device="npu")
    do_x_cpu = do_x.cpu()
    npu_ms, _ = bench(lambda: tp.native_dropout(do_x, 0.3, True))
    cpu_ms, _ = bench(lambda: tp.native_dropout(do_x_cpu, 0.3, True))
    report("native_dropout(4096x1024)", npu_ms, cpu_ms)

    ex_a = tp.empty(1 << 22, device="npu")
    ex_a_cpu = tp.empty(1 << 22)
    npu_ms, _ = bench(lambda: ex_a.exponential_(1.0))
    cpu_ms, _ = bench(lambda: ex_a_cpu.exponential_(1.0))
    report("exponential_(4M)", npu_ms, cpu_ms)

    svd_a = tp.randn(512, 512, device="npu")
    svd_a_cpu = svd_a.cpu()
    npu_ms, _ = bench(tp._C._linalg_svd, svd_a, False, True,
                      driver=None, U=tp.empty(1, 1, device="npu"),
                      S=tp.empty(1, device="npu"), Vh=tp.empty(1, 1, device="npu"))
    cpu_ms, _ = bench(tp._C._linalg_svd, svd_a_cpu, False, True,
                      driver=None, U=tp.empty(1, 1), S=tp.empty(1), Vh=tp.empty(1, 1))
    report("_linalg_svd.U(512x512)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()
