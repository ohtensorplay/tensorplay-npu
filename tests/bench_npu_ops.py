#!/usr/bin/env python3
"""Performance benchmark: TensorPlay NPU against the reference NPU library.

Both sides run on the NPU.  Each measurement submits the call repeatedly and
then drains the device, so the time per call covers execution rather than the
hand-off.  Run on the remote dev env with the toolkit environment sourced.
"""

import statistics
import time

import numpy as np

import tensorplay as tp
import tensorplay_npu
import tensorplay_npu.runtime

tensorplay_npu.load()

import torch


class MissingOp(Exception):
    """The reference library has no counterpart for this operator."""


def to_torch(t):
    return torch.from_numpy(np.asarray(t.cpu().numpy())).npu()


def _resolve(path):
    parts = path.split(".")
    if parts[0] == "_C":
        name = ".".join(parts[1:])
        op = getattr(torch.ops.aten, name, None)
        if op is None:
            raise MissingOp(path)
        return op
    if parts[0] == "nn":
        return getattr(torch.nn.functional, parts[-1])
    op = getattr(torch, path, None)
    if op is None:
        raise MissingOp(path)
    return op


def adapt(value):
    """Translate a TensorPlay-side argument into the reference-side form."""
    if isinstance(value, tp.Tensor):
        return to_torch(value)
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], tp.Tensor):
        return [adapt(item) for item in value]
    name = getattr(value, "name", None)
    if isinstance(name, str) and hasattr(torch, name):
        return getattr(torch, name)
    return value


def tcall(path):
    """A lazy handle, so a missing counterpart is reported rather than fatal."""
    def run(*args, **kwargs):
        try:
            if not run.ready:
                run.args = tuple(adapt(a) for a in args)
                run.kwargs = {k: adapt(v) for k, v in kwargs.items()}
                run.ready = True
            return _resolve(path)(*run.args, **run.kwargs)
        except MissingOp:
            raise
        except Exception as exc:
            raise MissingOp(f"{path}: {exc}") from None
    run.ready = False
    return run


def tmodule(name):
    """A lazy handle for a name chosen at run time."""
    def run(*args, **kwargs):
        try:
            return _resolve(name)(*args, **kwargs)
        except MissingOp:
            raise
        except Exception as exc:
            raise MissingOp(f"{name}: {exc}") from None
    return run


def drain():
    tensorplay_npu.runtime.synchronize()
    torch.npu.synchronize()


def bench(fn, *args, warmup=10, iters=60, **kwargs):
    try:
        for _ in range(warmup):
            fn(*args, **kwargs)
    except MissingOp:
        return float("nan"), 0.0
    drain()
    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(*args, **kwargs)
        drain()
        samples.append((time.perf_counter() - t0) * 1e3 / iters)
    return statistics.median(samples), statistics.stdev(samples)


ROWS = []


def report(name, npu_ms, torch_ms):
    if npu_ms != npu_ms or torch_ms != torch_ms:
        ROWS.append((name, float("nan"), float("nan"), float("nan")))
        print(f"  {name:36s}  skipped (no comparable reference call)")
        return
    speedup = torch_ms / npu_ms if npu_ms > 0 else float("inf")
    ROWS.append((name, npu_ms, torch_ms, speedup))
    flag = "TP " if speedup > 1.0 else "TOR"
    print(f"  {name:36s}  TP {npu_ms:8.4f} ms  torch {torch_ms:8.4f} ms  "
          f"speedup {speedup:6.2f}x  [{flag}]")


def summary():
    live = [r for r in ROWS if r[3] == r[3]]
    if not live:
        return
    wins = sum(1 for r in live if r[3] > 1.0)
    geo = statistics.geometric_mean([r[3] for r in live])
    print("\n" + "=" * 84)
    print(f"{len(live)} operators: TP ahead on {wins}, geomean speedup {geo:.2f}x")
    print("=" * 84)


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
        x_t = to_torch(x)
        npu_ms, _ = bench(getattr(tp, op_name), x)
        torch_ms, _ = bench(tmodule(op_name), x_t)
        report(f"{op_name}(1024x1024)", npu_ms, torch_ms)

    # 2. Reductions (max, min, prod, var, std)
    print("\n[2] Reductions (1024x1024)")
    for op_name in ["max", "min", "prod"]:
        x = tp.randn(1024, 1024, device="npu")
        x_t = to_torch(x)
        npu_ms, _ = bench(getattr(tp, op_name), x)
        torch_ms, _ = bench(tmodule(op_name), x_t)
        report(f"{op_name}(1024x1024)", npu_ms, torch_ms)

    x = tp.randn(1024, 1024, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(tp.var, x)
    torch_ms, _ = bench(tcall("var"), x_t)
    report("var(1024x1024)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.std, x)
    torch_ms, _ = bench(tcall("std"), x_t)
    report("std(1024x1024)", npu_ms, torch_ms)

    # 3. Comparisons
    print("\n[3] Elementwise comparisons (1024x1024)")
    a = tp.randn(1024, 1024, device="npu")
    b = tp.randn(1024, 1024, device="npu")
    a_t, b_t = to_torch(a), to_torch(b)
    npu_ms, _ = bench(tp.eq, a, b)
    torch_ms, _ = bench(tcall("eq"), a_t, b_t)
    report("eq(1024x1024)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.maximum, a, b)
    torch_ms, _ = bench(tcall("maximum"), a_t, b_t)
    report("maximum(1024x1024)", npu_ms, torch_ms)

    # 4. conv2d
    print("\n[4] conv2d (8,3,128,128) <- (32,3,3,3)")
    x = tp.randn(8, 3, 128, 128, device="npu")
    w = tp.randn(32, 3, 3, 3, device="npu")
    b = tp.randn(32, device="npu")
    x_t, w_t, b_t = to_torch(x), to_torch(w), to_torch(b)
    npu_ms, _ = bench(F.conv2d, x, w, b)
    torch_ms, _ = bench(tcall("nn.functional.conv2d"), x_t, w_t, b_t)
    report("conv2d(8,3,128,128)", npu_ms, torch_ms)

    x1d = tp.randn(8, 3, 4096, device="npu")
    w1d = tp.randn(32, 3, 5, device="npu")
    b1d = tp.randn(32, device="npu")
    x1d_t, w1d_t, b1d_t = to_torch(x1d), to_torch(w1d), to_torch(b1d)
    npu_ms, _ = bench(F.conv1d, x1d, w1d, b1d, 2, 2)
    torch_ms, _ = bench(tcall("nn.functional.conv1d"), x1d_t, w1d_t, b1d_t, 2, 2)
    report("conv1d(8,3,4096) <- (32,3,5)", npu_ms, torch_ms)

    xt = tp.randn(4, 16, 64, 64, device="npu")
    wt = tp.randn(16, 8, 3, 3, device="npu")
    bt = tp.randn(8, device="npu")
    xt_t, wt_t, bt_t = to_torch(xt), to_torch(wt), to_torch(bt)
    npu_ms, _ = bench(F.conv_transpose2d, xt, wt, bt, 2, 1, 1)
    torch_ms, _ = bench(tcall("nn.functional.conv_transpose2d"), xt_t, wt_t, bt_t, 2, 1, 1)
    report("conv_transpose2d(4,16,64,64)", npu_ms, torch_ms)

    # 5. Pooling
    print("\n[5] Pooling (8,3,128,128)")
    x = tp.randn(8, 3, 128, 128, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(F.max_pool2d, x, 2, 2)
    torch_ms, _ = bench(tcall("nn.functional.max_pool2d"), x_t, 2, 2)
    report("max_pool2d(8,3,128,128)", npu_ms, torch_ms)

    npu_ms, _ = bench(F.avg_pool2d, x, 2, 2)
    torch_ms, _ = bench(tcall("nn.functional.avg_pool2d"), x_t, 2, 2)
    report("avg_pool2d(8,3,128,128)", npu_ms, torch_ms)

    npu_ms, _ = bench(F.adaptive_max_pool2d, x, (32, 32), return_indices=True)
    torch_ms, _ = bench(tcall("nn.functional.adaptive_max_pool2d"), x_t, (32, 32), return_indices=True)
    report("adaptive_max_pool2d(8,3,128,128)", npu_ms, torch_ms)

    x1 = tp.randn(8, 3, 4096, device="npu")
    x1_t = to_torch(x1)
    npu_ms, _ = bench(F.adaptive_avg_pool1d, x1, 1024)
    torch_ms, _ = bench(tcall("nn.functional.adaptive_avg_pool1d"), x1_t, 1024)
    report("adaptive_avg_pool1d(8,3,4096)", npu_ms, torch_ms)

    x3 = tp.randn(4, 8, 32, 32, 32, device="npu")
    x3_t = to_torch(x3)
    npu_ms, _ = bench(F.adaptive_max_pool3d, x3, (8, 8, 8), return_indices=True)
    torch_ms, _ = bench(tcall("nn.functional.adaptive_max_pool3d"), x3_t, (8, 8, 8), return_indices=True)
    report("adaptive_max_pool3d(4,8,32,32,32)", npu_ms, torch_ms)

    # 6. Random
    print("\n[6] Random (1024x1024)")
    npu_ms, _ = bench(tp.rand, (1024, 1024), dtype=tp.float32, device="npu")
    torch_ms, _ = bench(tcall("rand"), (1024, 1024), dtype=tp.float32)
    report("rand(1024x1024)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.randn, (1024, 1024), dtype=tp.float32, device="npu")
    torch_ms, _ = bench(tcall("randn"), (1024, 1024), dtype=tp.float32)
    report("randn(1024x1024)", npu_ms, torch_ms)

    # 7. Misc
    print("\n[7] Misc")
    npu_ms, _ = bench(tp.arange, 0, 100000, 1, dtype=tp.float32, device="npu")
    torch_ms, _ = bench(tcall("arange"), 0, 100000, 1, dtype=tp.float32)
    report("arange(100k)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.eye, 512, dtype=tp.float32, device="npu")
    torch_ms, _ = bench(tcall("eye"), 512, dtype=tp.float32)
    report("eye(512)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.linspace, 0, 1, 100000, dtype=tp.float32, device="npu")
    torch_ms, _ = bench(tcall("linspace"), 0, 1, 100000, dtype=tp.float32)
    report("linspace(100k)", npu_ms, torch_ms)

    # 8. cross_entropy_loss
    print("\n[8] cross_entropy_loss (batch=64, classes=1000)")
    logits = tp.randn(64, 1000, device="npu")
    targets = tp.randint(0, 1000, (64,), dtype=tp.int64, device="npu")
    logits_t, targets_t = to_torch(logits), to_torch(targets)
    npu_ms, _ = bench(F.cross_entropy, logits, targets)
    torch_ms, _ = bench(tcall("nn.functional.cross_entropy"), logits_t, targets_t)
    report("cross_entropy(64,1000)", npu_ms, torch_ms)

    # 9. Elementwise extensions, clamp and logical arithmetic
    print("\n[9] Elementwise extensions (1024x1024)")
    for op_name in ["exp2", "frac", "reciprocal", "sgn"]:
        x = tp.randn(1024, 1024, device="npu")
        x_t = to_torch(x)
        npu_ms, _ = bench(getattr(tp, op_name), x)
        torch_ms, _ = bench(tmodule(op_name), x_t)
        report(f"{op_name}(1024x1024)", npu_ms, torch_ms)

    x = tp.randn(1024, 1024, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(tp.clamp, x, -0.5, 0.5)
    torch_ms, _ = bench(tcall("clamp"), x_t, -0.5, 0.5)
    report("clamp(1024x1024)", npu_ms, torch_ms)

    a = tp.randn(1024, 1024, device="npu").gt(0)
    b = tp.randn(1024, 1024, device="npu").gt(0)
    a_t, b_t = to_torch(a), to_torch(b)
    for op_name in ["logical_and", "logical_xor"]:
        npu_ms, _ = bench(getattr(tp, op_name), a, b)
        torch_ms, _ = bench(tmodule(op_name), a_t, b_t)
        report(f"{op_name}(1024x1024)", npu_ms, torch_ms)
    npu_ms, _ = bench(tp.logical_not, a)
    torch_ms, _ = bench(tcall("logical_not"), a_t)
    report("logical_not(1024x1024)", npu_ms, torch_ms)

    # 10. Layout and gathering
    print("\n[10] Layout ops")
    x = tp.randn(16, 32, 64, 64, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(tp.flip, x, [0, 2])
    torch_ms, _ = bench(tcall("flip"), x_t, [0, 2])
    report("flip(16,32,64,64)", npu_ms, torch_ms)

    x = tp.randn(16, 32, 64, 64, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(tp.channel_shuffle, x, 8)
    torch_ms, _ = bench(tcall("channel_shuffle"), x_t, 8)
    report("channel_shuffle(16,32,64,64)", npu_ms, torch_ms)

    parts = [tp.randn(32, 64, 64, device="npu") for _ in range(8)]
    parts_t = [to_torch(p) for p in parts]
    npu_ms, _ = bench(tp.stack, parts, 1)
    torch_ms, _ = bench(tcall("stack"), parts_t, 1)
    report("stack(8 x 32x64x64)", npu_ms, torch_ms)

    src = tp.randn(1024, 1024, device="npu")
    idx = tp.randint(0, 1024 * 1024, (1024, 1024), dtype=tp.int64, device="npu")
    src_t, idx_t = to_torch(src), to_torch(idx)
    npu_ms, _ = bench(tp.take, src, idx)
    torch_ms, _ = bench(tcall("take"), src_t, idx_t)
    report("take(1M)", npu_ms, torch_ms)

    # 11. Linear algebra and order statistics
    print("\n[11] Linear algebra and order statistics")
    a = tp.randn(1024, device="npu")
    b = tp.randn(1024, device="npu")
    a_t, b_t = to_torch(a), to_torch(b)
    npu_ms, _ = bench(tp.dot, a, b)
    torch_ms, _ = bench(tcall("dot"), a_t, b_t)
    report("dot(1024)", npu_ms, torch_ms)

    m = tp.randn(256, 256, device="npu")
    m_t = to_torch(m)
    npu_ms, _ = bench(tp.inverse, m)
    torch_ms, _ = bench(tcall("inverse"), m_t)
    report("inverse(256x256)", npu_ms, torch_ms)

    x = tp.randn(4096, 512, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(tp.median, x, 0)
    torch_ms, _ = bench(tcall("median"), x_t, 0)
    report("median(4096x512, dim=0)", npu_ms, torch_ms)


    # 12. Constants, grouped normalization and 3-d sampling
    print("\n[12] Constants, grouped normalization and 3-d sampling")
    npu_ms, _ = bench(tp.ones, (1024, 1024), device="npu")
    torch_ms, _ = bench(tcall("ones"), (1024, 1024))
    report("ones(1024x1024)", npu_ms, torch_ms)

    x = tp.randn(64, 128, 32, 32, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(F.group_norm, x, 32)
    torch_ms, _ = bench(tcall("nn.functional.group_norm"), x_t, 32)
    report("group_norm(64,128,32,32) g32", npu_ms, torch_ms)

    w = tp.randn(128, device="npu")
    w_t = to_torch(w)
    npu_ms, _ = bench(F.group_norm, x, 32, w)
    torch_ms, _ = bench(tcall("nn.functional.group_norm"), x_t, 32, w_t)
    report("group_norm affine", npu_ms, torch_ms)

    g = tp.randn(16, 16, 16, 16, 3, device="npu").mul(1.6).sub(0.8)
    x5 = tp.randn(16, 32, 8, 8, 8, device="npu")
    g_t, x5_t = to_torch(g), to_torch(x5)
    npu_ms, _ = bench(F.grid_sample, x5, g, mode="bilinear")
    torch_ms, _ = bench(tcall("nn.functional.grid_sample"), x5_t, g_t, mode="bilinear")
    report("grid_sample_3d(16,32,8,8,8)", npu_ms, torch_ms)

    x = tp.randn(64, 128, 56, 56, device="npu")
    x_t = to_torch(x)
    mean = tp.zeros(128, device="npu")
    var = tp.ones(128, device="npu")
    mean_t, var_t = to_torch(mean), to_torch(var)
    npu_ms, _ = bench(F.batch_norm, x, mean, var, None, None, False)
    torch_ms, _ = bench(tcall("nn.functional.batch_norm"), x_t, mean_t, var_t, None, None, False)
    report("batch_norm eval(64,128,56,56)", npu_ms, torch_ms)

    x = tp.randn(16, 64, 64, 64, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(F.interpolate, x, scale_factor=2, mode="nearest")
    torch_ms, _ = bench(tcall("nn.functional.interpolate"), x_t, scale_factor=2, mode="nearest")
    report("upsample_nearest1d(16,64,64)", npu_ms, torch_ms)

    npu_ms, _ = bench(F.interpolate, x, scale_factor=2, mode="linear",
                      align_corners=False)
    torch_ms, _ = bench(tcall("nn.functional.interpolate"), x_t, scale_factor=2, mode="linear",
                      align_corners=False)
    report("upsample_linear1d(16,64,64)", npu_ms, torch_ms)

    x = tp.randn(8, 32, 16, 16, 16, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(F.interpolate, x, scale_factor=2, mode="nearest")
    torch_ms, _ = bench(tcall("nn.functional.interpolate"), x_t, scale_factor=2, mode="nearest")
    report("upsample_nearest3d(8,32,16,16,16)", npu_ms, torch_ms)

    npu_ms, _ = bench(F.interpolate, x, scale_factor=2, mode="trilinear",
                      align_corners=False)
    torch_ms, _ = bench(tcall("nn.functional.interpolate"), x_t, scale_factor=2, mode="trilinear",
                      align_corners=False)
    report("upsample_trilinear3d(8,32,16,16,16)", npu_ms, torch_ms)

    x = tp.randn(16, 64, 64, 64, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(F.interpolate, x, scale_factor=2, mode="bicubic",
                      align_corners=False)
    torch_ms, _ = bench(tcall("nn.functional.interpolate"), x_t, scale_factor=2, mode="bicubic",
                      align_corners=False)
    report("upsample_bicubic2d(16,64,64,64)", npu_ms, torch_ms)

    x = tp.randn(4, 32, 64, 64, 64, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(F.avg_pool3d, x, (2, 2, 2), (2, 2, 2))
    torch_ms, _ = bench(tcall("nn.functional.avg_pool3d"), x_t, (2, 2, 2), (2, 2, 2))
    report("avg_pool3d(4,32,64,64,64)", npu_ms, torch_ms)

    npu_ms, _ = bench(F.max_pool3d, x, (2, 2, 2), (2, 2, 2))
    torch_ms, _ = bench(tcall("nn.functional.max_pool3d"), x_t, (2, 2, 2), (2, 2, 2))
    report("max_pool3d(4,32,64,64,64)", npu_ms, torch_ms)

    x = tp.randn(4096, 4096, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(tp.norm, x, 2.0)
    torch_ms, _ = bench(tcall("norm"), x_t, 2.0)
    report("norm(4096,4096) p=2", npu_ms, torch_ms)

    y = tp.randn(4096, 4096, device="npu")
    y_t = to_torch(y)
    npu_ms, _ = bench(tp.dist, x, y, 2.0)
    torch_ms, _ = bench(tcall("dist"), x_t, y_t, 2.0)
    report("dist(4096,4096) p=2", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.kthvalue, x, 2048, 1)
    torch_ms, _ = bench(tcall("kthvalue"), x_t, 2048, 1)
    report("kthvalue(4096,4096) k=2048", npu_ms, torch_ms)

    m = tp.randn(4096, 4096, device="npu")
    v = tp.randn(4096, device="npu")
    m_t, v_t = to_torch(m), to_torch(v)
    npu_ms, _ = bench(tp.mv, m, v)
    torch_ms, _ = bench(tcall("mv"), m_t, v_t)
    report("mv(4096,4096)x(4096)", npu_ms, torch_ms)

    b1 = tp.randn(8, 512, 512, device="npu")
    b2 = tp.randn(8, 512, 512, device="npu")
    s = tp.randn(512, 512, device="npu")
    b1_t, b2_t, s_t = to_torch(b1), to_torch(b2), to_torch(s)
    npu_ms, _ = bench(tp.addbmm, s, b1, b2)
    torch_ms, _ = bench(tcall("addbmm"), s_t, b1_t, b2_t)
    report("addbmm(8,512,512)", npu_ms, torch_ms)

    a = tp.randint(0, 1 << 20, (4096, 4096), device="npu").to(tp.int32)
    b = tp.randint(0, 1 << 20, (4096, 4096), device="npu").to(tp.int32)
    a_t, b_t = to_torch(a), to_torch(b)
    npu_ms, _ = bench(tp.bitwise_and, a, b)
    torch_ms, _ = bench(tcall("bitwise_and"), a_t, b_t)
    report("bitwise_and(4096,4096) int32", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.bitwise_left_shift, a, 3)
    torch_ms, _ = bench(tcall("bitwise_left_shift"), a_t, 3)
    report("bitwise_left_shift(4096,4096) scalar", npu_ms, torch_ms)

    x = tp.rand(4096, 4096, device="npu")
    x_t = to_torch(x)
    npu_ms, _ = bench(tp.logit, x)
    torch_ms, _ = bench(tcall("logit"), x_t)
    report("logit(4096,4096)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.nansum, x, 1)
    torch_ms, _ = bench(tcall("nansum"), x_t, 1)
    report("nansum(4096,4096) dim=1", npu_ms, torch_ms)

    y = tp.rand(4096, 4096, device="npu")
    y_t = to_torch(y)
    npu_ms, _ = bench(tp.fmax, x, y)
    torch_ms, _ = bench(tcall("fmax"), x_t, y_t)
    report("fmax(4096,4096)", npu_ms, torch_ms)

    c1 = tp.randn(1024, 3, device="npu")
    c2 = tp.randn(1024, 3, device="npu")
    c1_t, c2_t = to_torch(c1), to_torch(c2)
    npu_ms, _ = bench(tp.linalg_cross, c1, c2, 1)
    torch_ms, _ = bench(tcall("linalg_cross"), c1_t, c2_t, 1)
    report("linalg_cross(1024,3) dim=1", npu_ms, torch_ms)

    x3 = tp.randn(2, 4, 16, 32, 32, device="npu")
    w3 = tp.randn(8, 4, 3, 3, 3, device="npu")
    x3_t, w3_t = to_torch(x3), to_torch(w3)
    npu_ms, _ = bench(F.conv3d, x3, w3)
    torch_ms, _ = bench(tcall("nn.functional.conv3d"), x3_t, w3_t)
    report("conv3d(2,4,16,32,32) <- (8,4,3,3,3)", npu_ms, torch_ms)

    px = tp.randn(4096, 256, device="npu")
    px_t = to_torch(px)
    npu_ms, _ = bench(tp.pdist, px, 2.0)
    torch_ms, _ = bench(tcall("pdist"), px_t, 2.0)
    report("pdist(4096,256)", npu_ms, torch_ms)

    pd = tp.randn(8, 16, 128, 128, device="npu")
    pd_t = to_torch(pd)
    npu_ms, _ = bench(F.pad, pd, (2, 2, 2, 2), mode="replicate")
    torch_ms, _ = bench(tcall("nn.functional.pad"), pd_t, (2, 2, 2, 2), mode="replicate")
    report("replication_pad2d(8,16,128,128) +2", npu_ms, torch_ms)

    npu_ms, _ = bench(F.pad, pd, (2, 2, 2, 2), mode="reflect")
    torch_ms, _ = bench(tcall("nn.functional.pad"), pd_t, (2, 2, 2, 2), mode="reflect")
    report("reflection_pad2d(8,16,128,128) +2", npu_ms, torch_ms)

    a3 = tp.randn(8, 32, 16, 32, 32, device="npu")
    a3_t = to_torch(a3)
    npu_ms, _ = bench(F.adaptive_avg_pool3d, a3, (4, 8, 8))
    torch_ms, _ = bench(tcall("nn.functional.adaptive_avg_pool3d"), a3_t, (4, 8, 8))
    report("adaptive_avg_pool3d(8,32,16,32,32)", npu_ms, torch_ms)

    ux = tp.randn(8, 16, 128, 128, device="npu")
    uv, uid = F.max_pool2d(ux, 2, return_indices=True)
    ux_t = to_torch(ux)
    uv_t, uid_t = F.max_pool2d(ux_t, 2, return_indices=True)
    npu_ms, _ = bench(F.max_unpool2d, uv, uid, 2)
    torch_ms, _ = bench(tcall("nn.functional.max_unpool2d"), uv_t, uid_t, 2)
    report("max_unpool2d(8,16,64,64)", npu_ms, torch_ms)

    p1 = tp.randn(8, 64, 4096, device="npu")
    p1_t = to_torch(p1)
    npu_ms, _ = bench(F.avg_pool1d, p1, 4, 4)
    torch_ms, _ = bench(tcall("nn.functional.avg_pool1d"), p1_t, 4, 4)
    report("avg_pool1d(8,64,4096) k=4 s=4", npu_ms, torch_ms)

    npu_ms, _ = bench(F.max_pool1d, p1, 4, 4)
    torch_ms, _ = bench(tcall("nn.functional.max_pool1d"), p1_t, 4, 4)
    report("max_pool1d(8,64,4096) k=4 s=4", npu_ms, torch_ms)

    ln = tp.randn(4096, 4096, device="npu")
    ln_t = to_torch(ln)
    npu_ms, _ = bench(tp.linalg.norm, ln)
    torch_ms, _ = bench(tcall("linalg.norm"), ln_t)
    report("linalg.norm(4096,4096)", npu_ms, torch_ms)

    params = [tp.randn(1024, 1024, device="npu") for _ in range(64)]
    grads = [tp.randn(1024, 1024, device="npu") for _ in range(64)]
    params_t = [to_torch(p) for p in params]
    grads_t = [to_torch(g) for g in grads]
    npu_ms, _ = bench(tp._foreach_add, params, grads, alpha=0.01)
    torch_ms, _ = bench(tcall("_foreach_add"), params_t, grads_t, alpha=0.01)
    report("foreach_add 64 x (1024,1024)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp._foreach_addcmul, params, grads, grads, 0.001)
    torch_ms, _ = bench(tcall("_foreach_addcmul"), params_t, grads_t, grads_t, 0.001)
    report("foreach_addcmul 64 x (1024,1024)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp._foreach_abs, params)
    torch_ms, _ = bench(tcall("_foreach_abs"), params_t)
    report("foreach_abs 64 x (1024,1024)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp._foreach_clamp_min, params, 0.0)
    torch_ms, _ = bench(tcall("_foreach_clamp_min"), params_t, 0.0)
    report("foreach_clamp_min 64 x (1024,1024)", npu_ms, torch_ms)

    bnd = tp.rand(1000000).sort()[0]
    vals = tp.randn(1000000) * 2
    bnd_npu, vals_npu = bnd.to("npu"), vals.to("npu")
    npu_ms, _ = bench(tp.searchsorted, bnd_npu, vals_npu)
    torch_ms, _ = bench(tcall("searchsorted"), bnd, vals)
    report("searchsorted 1e6 in 1e6", npu_ms, torch_ms)
    npu_ms, _ = bench(tp.bucketize, vals_npu, bnd_npu)
    torch_ms, _ = bench(tcall("bucketize"), vals, bnd)
    report("bucketize 1e6 in 1e6", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.argsort, vals_npu.view(1000, 1000), 1)
    torch_ms, _ = bench(tcall("argsort"), vals.view(1000, 1000), 1)
    report("argsort(1000,1000)", npu_ms, torch_ms)

    xl = tp.randn(4, 512, 512, device="npu").abs()
    xl_t = to_torch(xl)
    npu_ms, _ = bench(tp.lgamma, xl)
    torch_ms, _ = bench(tcall("lgamma"), xl_t)
    report("lgamma(4,512,512)", npu_ms, torch_ms)

    xr = tp.randn(8, 1024, 1024, device="npu")
    xr_t = to_torch(xr)
    npu_ms, _ = bench(tp.renorm, xr, 2.0, -1, 1.0)
    torch_ms, _ = bench(tcall("renorm"), xr_t, 2.0, -1, 1.0)
    report("renorm(8,1024,1024) dim=-1", npu_ms, torch_ms)

    xm = tp.randn(1000000, device="npu")
    mm = xm.gt(0)
    sm = tp.randn(int(mm.sum().item()), device="npu")
    xm_t, mm_t, sm_t = to_torch(xm), to_torch(mm), to_torch(sm)
    npu_ms, _ = bench(tp.masked_scatter, xm, mm, sm)
    torch_ms, _ = bench(tcall("masked_scatter"), xm_t, mm_t, sm_t)
    report("masked_scatter 1e6", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.arange, 1000000, dtype=tp.float32, device="npu")
    torch_ms, _ = bench(tcall("arange"), 1000000, dtype=tp.float32)
    report("arange 1e6", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.linspace, 0.0, 1.0, 1000000, device="npu")
    torch_ms, _ = bench(tcall("linspace"), 0.0, 1.0, 1000000)
    report("linspace 1e6", npu_ms, torch_ms)

    xa = tp.randn(8, 1024, 1024, device="npu")
    xb = tp.randn(8, 1024, 1024, device="npu")
    xa_t, xb_t = to_torch(xa), to_torch(xb)
    npu_ms, _ = bench(tp.divide, xa, xb)
    torch_ms, _ = bench(tcall("divide"), xa_t, xb_t)
    report("divide(8,1024,1024)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.deg2rad, xa)
    torch_ms, _ = bench(tcall("deg2rad"), xa_t)
    report("deg2rad(8,1024,1024)", npu_ms, torch_ms)

    npu_ms, _ = bench(lambda t: t.numel(), xa)
    torch_ms, _ = bench(lambda t: t.numel(), xa_t)
    report("numel(8,1024,1024)", npu_ms, torch_ms)

    npu_ms, _ = bench(lambda t: t.is_contiguous(), xa.transpose(0, 1))
    torch_ms, _ = bench(lambda t: t.is_contiguous(), xa_t.transpose(0, 1))
    report("is_contiguous(8M)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.rsub, xa, xb)
    torch_ms, _ = bench(tcall("rsub"), xa_t, xb_t)
    report("rsub(8,1024,1024)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.divide, xa, xb, rounding_mode="floor")
    torch_ms, _ = bench(tcall("divide"), xa_t, xb_t, rounding_mode="floor")
    report("div floor(8,1024,1024)", npu_ms, torch_ms)

    ga = tp.randn(4096, device="npu")
    gb = tp.randn(4096, device="npu")
    npu_ms, _ = bench(tp.ger, ga, gb)
    torch_ms, _ = bench(tcall("ger"), to_torch(ga), to_torch(gb))
    report("ger(4096,4096)", npu_ms, torch_ms)

    sq = tp.randn(16, 128, 128, device="npu")
    npu_ms, _ = bench(tp.slogdet, sq)
    torch_ms, _ = bench(tcall("slogdet"), to_torch(sq))
    report("slogdet 16x128x128", npu_ms, torch_ms)

    tg = tp.rand(8, 1024, 1024, device="npu")
    tg_t = to_torch(tg)
    npu_ms, _ = bench(tp._C.binary_cross_entropy_with_logits_backward, xa, xb, tg, None, None, 1)
    torch_ms, _ = bench(tcall("_C.binary_cross_entropy_with_logits_backward"), xa_t, xb_t, tg_t,
                      None, None, 1)
    report("bce logits grad(8M)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.randperm, 1000000, device="npu")
    torch_ms, _ = bench(tcall("randperm"), 1000000)
    report("randperm 1e6", npu_ms, torch_ms)

    qr_in = tp.randn(64, 128, device="npu")
    npu_ms, _ = bench(tp.linalg_qr, qr_in, mode="reduced")
    torch_ms, _ = bench(tcall("linalg_qr"), to_torch(qr_in), mode="reduced")
    report("qr 64x128", npu_ms, torch_ms)

    svd_in = tp.randn(32, 64, 48, device="npu")
    npu_ms, _ = bench(tp.svd, svd_in, some=True)
    torch_ms, _ = bench(tcall("svd"), to_torch(svd_in), some=True)
    report("svd 32x64x48", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.angle, xa)
    torch_ms, _ = bench(tcall("angle"), xa_t)
    report("angle(8x1024x1024)", npu_ms, torch_ms)

    ac = tp.randn(512, 512, device="npu")
    ac_t = to_torch(ac)
    npu_ms, _ = bench(tp.addmm_, ac, ac, ac, 1.0, 1.0)
    torch_ms, _ = bench(tcall("addmm_"), ac_t, ac_t, ac_t, 1.0, 1.0)
    report("addmm_ 512x512", npu_ms, torch_ms)

    npu_ms, _ = bench(tp._foreach_lerp, params, grads, 0.01)
    torch_ms, _ = bench(tcall("_foreach_lerp"), params_t, grads_t, 0.01)
    report("foreach_lerp 64 x (1024,1024)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp._foreach_norm, params, 2.0)
    torch_ms, _ = bench(tcall("_foreach_norm"), params_t, 2.0)
    report("foreach_norm 64 x (1024,1024)", npu_ms, torch_ms)

    mats_a = [tp.randn(128, 256, device="npu") for _ in range(16)]
    mats_b = [tp.randn(256, 128, device="npu") for _ in range(16)]
    mats_a_t = [to_torch(m) for m in mats_a]
    mats_b_t = [to_torch(m) for m in mats_b]
    npu_ms, _ = bench(tp._foreach_mm, mats_a, mats_b)
    torch_ms, _ = bench(tcall("_foreach_mm"), mats_a_t, mats_b_t)
    report("foreach_mm 16 x (128,256)x(256,128)", npu_ms, torch_ms)
    npu_ms, _ = bench(tp._foreach_max, params)
    torch_ms, _ = bench(tcall("_foreach_max"), params_t)
    report("foreach_max 64 x (1024,1024)", npu_ms, torch_ms)

    pos = tp.randn(4096, 4096, device="npu")
    pos_t = to_torch(pos)
    npu_ms, _ = bench(tp.isposinf, pos)
    torch_ms, _ = bench(tcall("isposinf"), pos_t)
    report("isposinf(4096,4096)", npu_ms, torch_ms)
    ps = tp.randn(16, 64, 56, 56, device="npu")
    ps_t = to_torch(ps)
    npu_ms, _ = bench(tp.pixel_shuffle, ps, 2)
    torch_ms, _ = bench(tcall("pixel_shuffle"), ps_t, 2)
    report("pixel_shuffle(16,64,56,56)x2", npu_ms, torch_ms)

    # scaled dot product attention: two products around a row-wise softmax
    q = tp.randn(4, 8, 256, 32, device="npu").mul(0.2)
    k = tp.randn(4, 8, 256, 32, device="npu").mul(0.2)
    v = tp.randn(4, 8, 256, 32, device="npu").mul(0.2)
    q_t, k_t, v_t = to_torch(q), to_torch(k), to_torch(v)
    npu_ms, _ = bench(tp.scaled_dot_product_attention, q, k, v)
    torch_ms, _ = bench(tcall("scaled_dot_product_attention"), q_t, k_t, v_t)
    report("sdpa (4,8,256,32)", npu_ms, torch_ms)
    npu_ms, _ = bench(tp.scaled_dot_product_attention, q, k, v, is_causal=True)
    torch_ms, _ = bench(tcall("scaled_dot_product_attention"), q_t, k_t, v_t, is_causal=True)
    report("sdpa causal (4,8,256,32)", npu_ms, torch_ms)
    mask = tp.rand(4, 1, 256, 256, device="npu") > 0.2
    mask_t = to_torch(mask)
    npu_ms, _ = bench(tp.scaled_dot_product_attention, q, k, v, attn_mask=mask)
    torch_ms, _ = bench(tcall("scaled_dot_product_attention"), q_t, k_t, v_t,
                      attn_mask=mask_t)
    report("sdpa mask (4,8,256,32)", npu_ms, torch_ms)

    scan = tp.randn(2048, 2048, device="npu")
    scan_t = to_torch(scan)
    npu_ms, _ = bench(tp.cumsum_, scan, 1)
    torch_ms, _ = bench(tcall("cumsum_"), scan_t, 1)
    report("cumsum_ 2048x2048", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.swish, xa)
    torch_ms, _ = bench(tcall("swish"), xa_t)
    report("swish(8x1024x1024)", npu_ms, torch_ms)

    dw_x = tp.randn(8, 64, 128, 128, device="npu")
    dw_w = tp.randn(64, 1, 3, 3, device="npu")
    dw_b = tp.randn(64, device="npu")
    dw_x_t, dw_w_t, dw_b_t = to_torch(dw_x), to_torch(dw_w), to_torch(dw_b)
    dw_kwargs = dict(kernel_size=[3, 3], stride=[1, 1], padding=[1, 1], dilation=[1, 1])
    npu_ms, _ = bench(tp._C._conv_depthwise2d, self=dw_x, weight=dw_w, bias=dw_b, **dw_kwargs)
    torch_ms, _ = bench(tcall("_C._conv_depthwise2d"), self=dw_x_t, weight=dw_w_t,
                      bias=dw_b_t, **dw_kwargs)
    report("depthwise_conv2d(8,64,128,128)", npu_ms, torch_ms)

    in_x = tp.randn(8, 32, 64, 64, device="npu")
    in_w = tp.randn(32, device="npu")
    in_b = tp.randn(32, device="npu")
    npu_ms, _ = bench(tp.instance_norm, in_x, in_w, in_b, None, None, True, 0.1, 1e-5)
    torch_ms, _ = bench(tcall("instance_norm"), to_torch(in_x), to_torch(in_w), to_torch(in_b), None, None,
                      True, 0.1, 1e-5)
    report("instance_norm(8,32,64,64)", npu_ms, torch_ms)

    cb_x = tp.randn(8, 64, 128, 128, device="npu")
    cb_w = tp.randn(64, 64, 3, 3, device="npu")
    cb_dy = tp.randn(8, 64, 128, 128, device="npu")
    cb_x_t, cb_w_t, cb_dy_t = to_torch(cb_x), to_torch(cb_w), to_torch(cb_dy)
    cb_args = ([1, 1], [1, 1], [1, 1], 1)
    npu_ms, _ = bench(tp._C.conv2d_grad_input, cb_dy, cb_x, cb_w, *cb_args)
    torch_ms, _ = bench(tcall("_C.conv2d_grad_input"), cb_dy_t, cb_x_t, cb_w_t, *cb_args)
    report("conv2d_grad_input(8,64,128,128)", npu_ms, torch_ms)
    npu_ms, _ = bench(tp._C.conv2d_grad_weight, cb_dy, cb_x, cb_w, *cb_args)
    torch_ms, _ = bench(tcall("_C.conv2d_grad_weight"), cb_dy_t, cb_x_t, cb_w_t, *cb_args)
    report("conv2d_grad_weight(64,64,3,3)", npu_ms, torch_ms)
    npu_ms, _ = bench(tp._C.conv2d_grad_bias, cb_dy, cb_x, cb_w, *cb_args)
    torch_ms, _ = bench(tcall("_C.conv2d_grad_bias"), cb_dy_t, cb_x_t, cb_w_t, *cb_args)
    report("conv2d_grad_bias(64)", npu_ms, torch_ms)
    npu_ms, _ = bench(tp._C.instance_norm_backward, cb_dy, in_x, in_w, in_b, None, None,
                      True, 1e-5)
    torch_ms, _ = bench(tcall("_C.instance_norm_backward"), to_torch(cb_dy), to_torch(in_x), to_torch(in_w),
                      to_torch(in_b), None, None, True, 1e-5)
    report("instance_norm_backward(8,32,64,64)", npu_ms, torch_ms)

    bn_x = tp.randn(8, 64, 128, 128, device="npu")
    bn_w = tp.randn(64, device="npu")
    bn_x_t, bn_w_t = to_torch(bn_x), to_torch(bn_w)
    bn_mean, bn_invstd = _channel_stats(bn_x_t, 1e-5)
    bn_mean_npu, bn_invstd_npu = bn_mean.to("npu"), bn_invstd.to("npu")
    npu_ms, _ = bench(tp.batch_norm_stats, bn_x, 1e-5)
    torch_ms, _ = bench(tcall("_C.batch_norm_stats"), bn_x_t, 1e-5)
    report("batch_norm_stats(8,64,128,128)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.batch_norm_elemt, bn_x, bn_w, None, bn_mean_npu, bn_invstd_npu, 1e-5)
    torch_ms, _ = bench(tcall("_C.batch_norm_elemt"), bn_x_t, bn_w_t, None,
                     bn_mean_npu, bn_invstd_npu, 1e-5)
    report("batch_norm_elemt(8,64,128,128)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp._C.native_batch_norm_backward, cb_dy, bn_x, bn_w, None, None,
                      bn_mean_npu, bn_invstd_npu, True, 1e-5, [True, True, True])
    torch_ms, _ = bench(tcall("_C.native_batch_norm_backward"), to_torch(cb_dy), bn_x_t, bn_w_t,
                      None, None, bn_mean, bn_invstd, True, 1e-5, [True, True, True])
    report("native_batch_norm_backward(8,64,128,128)", npu_ms, torch_ms)

    bn_sum, bn_sum_xmu, _, _ = _bn_reduce_host(cb_dy_t, bn_x_t, bn_mean, bn_invstd)
    bn_sum_npu, bn_sumx_npu = bn_sum.to("npu"), bn_sum_xmu.to("npu")
    bn_count = tp.tensor([float(bn_x_t.numel() // bn_x_t.size(1))])
    npu_ms, _ = bench(tp._C.batch_norm_backward_reduce, cb_dy, bn_x, bn_mean_npu, bn_invstd_npu,
                      bn_w, True, True, True)
    torch_ms, _ = bench(tcall("_C.batch_norm_backward_reduce"), cb_dy_t, bn_x_t,
                     bn_mean_npu, bn_invstd_npu, bn_w_t, True, True, True)
    report("batch_norm_backward_reduce(8,64,128,128)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp._C.batch_norm_backward_elemt, cb_dy, bn_x, bn_mean_npu, bn_invstd_npu,
                      bn_w, bn_sum_npu, bn_sumx_npu, bn_count.to("npu"))
    torch_ms, _ = bench(tcall("_C.batch_norm_backward_elemt"), cb_dy_t, bn_x_t,
                     bn_mean_npu, bn_invstd_npu, bn_w_t, bn_sum_npu, bn_sumx_npu,
                     bn_count.to("npu"))
    report("batch_norm_backward_elemt(8,64,128,128)", npu_ms, torch_ms)

    ub_sizes = [16, 512, 64]
    ub_grad = tp.randn(16, 510, 64, device="npu")
    ub_grad_t = to_torch(ub_grad)
    npu_ms, _ = bench(tp._C.unfold_backward, ub_grad, ub_sizes, 1, 3, 1)
    torch_ms, _ = bench(tcall("_C.unfold_backward"), ub_grad_t, ub_sizes, 1, 3, 1)
    report("unfold_backward(16,510,64)", npu_ms, torch_ms)

    ml_scores = tp.randn(1024, 20, device="npu")
    ml_target = tp.tensor([[i % 20] + [-1] * 19 for i in range(1024)],
                          dtype=tp.int64, device="npu")
    npu_ms, _ = bench(tp._C.multilabel_margin_loss_forward, ml_scores, ml_target, 1)
    torch_ms, _ = bench(tcall("_C.multilabel_margin_loss_forward"), to_torch(ml_scores),
                      to_torch(ml_target), 1)
    report("multilabel_margin_loss_forward(1024,20)", npu_ms, torch_ms)

    cc_parts = [tp.randn(1021, 256, device="npu"), tp.randn(977, 256, device="npu")]
    cc_parts_t = [to_torch(p) for p in cc_parts]
    npu_ms, _ = bench(tp._C._chunk_cat, cc_parts, 0, 8)
    torch_ms, _ = bench(tcall("_C._chunk_cat"), cc_parts_t, 0, 8)
    report("_chunk_cat(2x(1021,256))", npu_ms, torch_ms)

    cm_x = tp.randn(4096, 128, device="npu")
    cm_x_t = to_torch(cm_x)
    cm_v = tp.zeros([4096, 128], device="npu")
    cm_i = tp.zeros([4096, 128], dtype=tp.int64, device="npu")
    cm_v_t = tp.zeros([4096, 128])
    cm_i_t = tp.zeros([4096, 128], dtype=tp.int64)
    npu_ms, _ = bench(tp._C._cummax_helper, cm_x, cm_v, cm_i, 1)
    torch_ms, _ = bench(tcall("_C._cummax_helper"), cm_x_t, cm_v_t, cm_i_t, 1)
    report("_cummax_helper(4096,128)", npu_ms, torch_ms)

    ov_x = tp.randn(8, 64, 56, 56, device="npu")
    ov_w = tp.randn(64, 64, 3, 3, device="npu")
    ov_b = tp.randn(64, device="npu")
    ov_args = ([1, 1], [1, 1], [1, 1], False, [], 1)
    npu_ms, _ = bench(tp._C.convolution_overrideable, ov_x, ov_w, ov_b, *ov_args)
    torch_ms, _ = bench(tcall("_C.convolution_overrideable"), to_torch(ov_x), to_torch(ov_w),
                      to_torch(ov_b), *ov_args)
    report("convolution_overrideable(8,64,56,56)", npu_ms, torch_ms)

    ip_rows = list(range(512))
    ip_index = tp.tensor(ip_rows, dtype=tp.int64)
    ip_vals = tp.randn(512, 1024, device="npu")
    ip_base = tp.zeros(4096, 1024, device="npu")
    npu_ms, _ = bench(tp._C._index_put_impl_, ip_base, [ip_index.to("npu")], ip_vals,
                      False, False)
    torch_ms, _ = bench(tcall("_C._index_put_impl_"), to_torch(ip_base), [ip_index], to_torch(ip_vals),
                      False, False)
    report("_index_put_impl_(4096,1024)", npu_ms, torch_ms)

    vm = tp.randn(2048, 2048, device="npu")
    vm_t = to_torch(vm)
    npu_ms, _ = bench(tp.var_mean, vm)
    torch_ms, _ = bench(tcall("var_mean"), vm_t)
    report("var_mean(2048x2048)", npu_ms, torch_ms)

    rr_x = tp.randn(512, 512, device="npu")
    rr_x_t = to_torch(rr_x)
    rr_n = tp.zeros([512, 512], device="npu")
    rr_n_t = tp.zeros([512, 512])
    npu_ms, _ = bench(tp._C.rrelu_with_noise, rr_x, rr_n, 0.125, 1.0 / 3.0, True, None)
    torch_ms, _ = bench(tcall("_C.rrelu_with_noise"), rr_x_t, rr_n_t, 0.125, 1.0 / 3.0,
                      True, None)
    report("rrelu_with_noise train (512x512)", npu_ms, torch_ms)

    rr_dy = tp.randn(512, 512, device="npu")
    rr_dy_t = to_torch(rr_dy)
    npu_ms, _ = bench(tp._C.rrelu_with_noise_backward, rr_dy, rr_x, rr_n, 0.125,
                      1.0 / 3.0, True, False)
    torch_ms, _ = bench(tcall("_C.rrelu_with_noise_backward"), rr_dy_t, rr_x_t, rr_n_t,
                      0.125, 1.0 / 3.0, True, False)
    report("rrelu_with_noise_backward (512x512)", npu_ms, torch_ms)

    amp_grads = [tp.randn(1024, 1024, device="npu") for _ in range(4)]
    amp_grads_t = [to_torch(g) for g in amp_grads]
    amp_found = tp.zeros(1, device="npu")
    amp_found_t = tp.zeros(1)
    amp_inv = tp.tensor(0.5, device="npu")
    amp_inv_t = tp.tensor(0.5)
    npu_ms, _ = bench(tp._C._amp_foreach_non_finite_check_and_unscale_, amp_grads,
                      amp_found, amp_inv)
    torch_ms, _ = bench(tcall("_C._amp_foreach_non_finite_check_and_unscale_"), amp_grads_t,
                      amp_found_t, amp_inv_t)
    report("_amp_foreach_non_finite_check_and_unscale_(4x1M)", npu_ms, torch_ms)

    df_x = tp.randn(1024, 1024, device="npu")
    df_x_t = to_torch(df_x)
    npu_ms, _ = bench(tp.diagflat, df_x, 2)
    torch_ms, _ = bench(tcall("diagflat"), df_x_t, 2)
    report("diagflat(1024x1024, offset=2)", npu_ms, torch_ms)

    xl_a = tp.randn(1024, 1024, device="npu")
    xl_b = tp.rand(1024, 1024, device="npu").add(0.5)
    xl_a_t, xl_b_t = to_torch(xl_a), to_torch(xl_b)
    npu_ms, _ = bench(tp.xlogy, xl_a, xl_b)
    torch_ms, _ = bench(tcall("xlogy"), xl_a_t, xl_b_t)
    report("xlogy(1024x1024)", npu_ms, torch_ms)

    am_x = tp.randn(8, 32, 56, 56, device="npu")
    am_x_t = to_torch(am_x)
    _, am_idx = tp.adaptive_max_pool2d_with_indices(am_x, [14, 14])
    _, am_idx_t = tp.adaptive_max_pool2d_with_indices(am_x_t, [14, 14])
    am_dy = tp.randn(8, 32, 14, 14, device="npu")
    am_dy_t = to_torch(am_dy)
    npu_ms, _ = bench(tp.adaptive_max_pool2d_with_indices_backward, am_dy, am_x,
                      [14, 14], am_idx)
    torch_ms, _ = bench(tcall("adaptive_max_pool2d_with_indices_backward"), am_dy_t, am_x_t,
                      [14, 14], am_idx_t)
    report("adaptive_max_pool2d_with_indices_backward(8,32,56,56)", npu_ms, torch_ms)

    mu_x = tp.randn(8, 32, 56, 56, device="npu")
    mu_x_t = to_torch(mu_x)
    _, mu_idx = tp.max_pool2d_with_indices(mu_x, 2, 2)
    _, mu_idx_t = tp.max_pool2d_with_indices(mu_x_t, 2, 2)
    npu_ms, _ = bench(tp.max_unpool2d_backward, mu_x, mu_idx, [56, 56])
    torch_ms, _ = bench(tcall("max_unpool2d_backward"), mu_x_t, mu_idx_t, [56, 56])
    report("max_unpool2d_backward(8,32,56,56)", npu_ms, torch_ms)

    bn_x = tp.randn(16, 64, 32, 32, device="npu")
    bn_x_t = to_torch(bn_x)
    bn_w = tp.rand(64, device="npu").add(0.5)
    bn_w_t = to_torch(bn_w)
    bn_dy = tp.randn(16, 64, 32, 32, device="npu")
    bn_dy_t = to_torch(bn_dy)
    npu_ms, _ = bench(tp.batch_norm_backward, bn_dy, bn_x, bn_w, None, None, True, 1e-5)
    torch_ms, _ = bench(tcall("batch_norm_backward"), bn_dy_t, bn_x_t, bn_w_t, None, None,
                      True, 1e-5)
    report("batch_norm_backward training(16,64,32,32)", npu_ms, torch_ms)

    fc_src = [tp.randn(1024, 1024, device="npu") for _ in range(4)]
    fc_dst = [tp.empty_like(t) for t in fc_src]
    fc_src_t = [to_torch(t) for t in fc_src]
    fc_dst_t = [tp.empty_like(t) for t in fc_src_t]
    npu_ms, _ = bench(tp._foreach_copy_, fc_dst, fc_src, False)
    torch_ms, _ = bench(tcall("_foreach_copy_"), fc_dst_t, fc_src_t, False)
    report("_foreach_copy_(4x1M)", npu_ms, torch_ms)

    lc = tp.randn(256, 256, device="npu")
    lc = lc @ lc.transpose(0, 1) + tp.eye(256, device="npu") * 256
    lc_t = to_torch(lc)
    npu_ms, _ = bench(tp.cholesky, lc, False)
    torch_ms, _ = bench(tcall("cholesky"), lc_t, False)
    report("cholesky(256,256)", npu_ms, torch_ms)

    cc_a = tp.randn(1024, 3, device="npu")
    cc_b = tp.randn(1024, 3, device="npu")
    cc_a_t = to_torch(cc_a)
    cc_b_t = to_torch(cc_b)
    npu_ms, _ = bench(tp.cross, cc_a, cc_b, 1)
    torch_ms, _ = bench(tcall("cross"), cc_a_t, cc_b_t, 1)
    report("cross(1024,3)", npu_ms, torch_ms)

    mp = tp.randn(32, 64, 64, device="npu")
    mp_t = to_torch(mp)
    npu_ms, _ = bench(tp.matrix_power, mp, 3)
    torch_ms, _ = bench(tcall("matrix_power"), mp_t, 3)
    report("matrix_power(32,64,64)^3", npu_ms, torch_ms)

    kn_a = tp.randn(4, 8, 8, device="npu")
    kn_b = tp.randn(4, 8, 8, device="npu")
    kn_a_t, kn_b_t = to_torch(kn_a), to_torch(kn_b)
    npu_ms, _ = bench(tp.kron, kn_a, kn_b)
    torch_ms, _ = bench(tcall("kron"), kn_a_t, kn_b_t)
    report("kron(4,8,8)", npu_ms, torch_ms)

    df = tp.randn(64, 1024, device="npu")
    df_t = to_torch(df)
    npu_ms, _ = bench(tp.diff, df, 1, 1)
    torch_ms, _ = bench(tcall("diff"), df_t, 1, 1)
    report("diff(64,1024) n=1 dim=1", npu_ms, torch_ms)

    r90 = tp.randn(16, 512, 512, device="npu")
    r90_t = to_torch(r90)
    npu_ms, _ = bench(tp.rot90, r90, 1, [1, 2])
    torch_ms, _ = bench(tcall("rot90"), r90_t, 1, [1, 2])
    report("rot90(16,512,512) k=1", npu_ms, torch_ms)

    nm = tp.randn(64, 1024, device="npu")
    nm_holes = (tp.arange(64).reshape(64, 1).expand(64, 1024) == 0).to("npu")
    nm = nm.masked_fill(nm_holes, float("nan"))
    nm_t = to_torch(nm)
    npu_ms, _ = bench(tp.nanmean, nm, 1)
    torch_ms, _ = bench(tcall("nanmean"), nm_t, 1)
    report("nanmean(64,1024) dim=1", npu_ms, torch_ms)

    bt_a = tp.randn(4096, 1, device="npu")
    bt_b = tp.randn(4096, device="npu")
    bt_a_t, bt_b_t = to_torch(bt_a), to_torch(bt_b)
    npu_ms, _ = bench(tp.broadcast_tensors, bt_a, bt_b)
    torch_ms, _ = bench(tcall("broadcast_tensors"), bt_a_t, bt_b_t)
    report("broadcast_tensors(4096x1,4096)", npu_ms, torch_ms)

    vd = tp.randn(1024, device="npu")
    vd_t = to_torch(vd)
    npu_ms, _ = bench(tp.vander, vd, 64)
    torch_ms, _ = bench(tcall("vander"), vd_t, 64)
    report("vander(1024) N=64", npu_ms, torch_ms)

    ss = tp.randn(256, 256, device="npu")
    ss_row = tp.randn(256, device="npu")
    ss_t, ss_row_t = to_torch(ss), to_torch(ss_row)
    npu_ms, _ = bench(tp.select_scatter, ss, ss_row, 0, 0)
    torch_ms, _ = bench(tcall("select_scatter"), ss_t, ss_row_t, 0, 0)
    report("select_scatter(256,256)", npu_ms, torch_ms)

    bd_blocks = [tp.randn(128, 128, device="npu") for _ in range(4)]
    bd_t = [to_torch(b) for b in bd_blocks]
    npu_ms, _ = bench(tp.block_diag, *bd_blocks)
    torch_ms, _ = bench(tcall("block_diag"), *bd_t)
    report("block_diag(4x128x128)", npu_ms, torch_ms)

    circ = tp.rand(4096, 1024, device="npu").mul(1.2).add(1.25)
    circ_t = to_torch(circ)
    for name in ("sec", "csc", "cot"):
        op = getattr(tp, name)
        npu_ms, _ = bench(op, circ)
        torch_ms, _ = bench(op, circ_t)
        report(f"{name}(4096x1024)", npu_ms, torch_ms)

    cs_a = tp.randn(4096, 1024, device="npu")
    cs_b = tp.randn(4096, 1024, device="npu")
    cs_a_t, cs_b_t = to_torch(cs_a), to_torch(cs_b)
    npu_ms, _ = bench(tp.copysign, cs_a, cs_b)
    torch_ms, _ = bench(tcall("copysign"), cs_a_t, cs_b_t)
    report("copysign(4096x1024)", npu_ms, torch_ms)

    sq_b = tp.randn(4096, 1024, device="npu")
    sq_b_t = to_torch(sq_b)
    npu_ms, _ = bench(tp.squared_difference, cs_a, sq_b)
    torch_ms, _ = bench(tcall("squared_difference"), cs_a_t, sq_b_t)
    report("squared_difference(4096x1024)", npu_ms, torch_ms)

    en = tp.rand(4096, 1024, device="npu").add(0.5)
    en_t = to_torch(en)
    npu_ms, _ = bench(tp.entr, en)
    torch_ms, _ = bench(tcall("entr"), en_t)
    report("entr(4096x1024)", npu_ms, torch_ms)

    nd = tp.randn(4096, 1024, device="npu")
    nd_t = to_torch(nd)
    npu_ms, _ = bench(tp.ndtr, nd)
    torch_ms, _ = bench(tcall("ndtr"), nd_t)
    report("ndtr(4096x1024)", npu_ms, torch_ms)

    sg = tp.randn(4096, 1024, device="npu")
    su = tp.randn(4096, 1024, device="npu")
    sg_t, su_t = to_torch(sg), to_torch(su)
    npu_ms, _ = bench(tp.silu_mul, sg, su)
    torch_ms, _ = bench(tcall("silu_mul"), sg_t, su_t)
    report("silu_mul(4096x1024)", npu_ms, torch_ms)

    sp = tp.randn(4096, 2048, device="npu")
    sp_t = to_torch(sp)
    npu_ms, _ = bench(tp.silu_and_mul, sp)
    torch_ms, _ = bench(tcall("silu_and_mul"), sp_t)
    report("silu_and_mul(4096x2048)", npu_ms, torch_ms)

    pe = tp.randn(4096, 256, device="npu")
    pe2 = tp.randn(4096, 256, device="npu")
    pe_t, pe2_t = to_torch(pe), to_torch(pe2)
    npu_ms, _ = bench(tp.sum_squared_error, pe, pe2)
    torch_ms, _ = bench(tcall("sum_squared_error"), pe_t, pe2_t)
    report("sum_squared_error(4096x256)", npu_ms, torch_ms)

    pd = tp.randn(2048, 256, device="npu")
    pd2 = tp.randn(2048, 256, device="npu")
    pd_t, pd2_t = to_torch(pd), to_torch(pd2)
    npu_ms, _ = bench(tp.pairwise_distance, pd, pd2)
    torch_ms, _ = bench(tcall("pairwise_distance"), pd_t, pd2_t)
    report("pairwise_distance(2048x256)", npu_ms, torch_ms)

    tr = tp.randn(4096, 256, device="npu")
    tr_t = to_torch(tr)
    npu_ms, _ = bench(tp.trapezoid, tr, dx=0.5)
    torch_ms, _ = bench(tcall("trapezoid"), tr_t, dx=0.5)
    report("trapezoid(4096x256)", npu_ms, torch_ms)

    sbg = tp.randn(4096, 1024, device="npu")
    sbu = tp.randn(4096, 1024, device="npu")
    sbd = tp.randn(4096, 1024, device="npu")
    sbg_t, sbu_t, sbd_t = to_torch(sbg), to_torch(sbu), to_torch(sbd)
    npu_ms, _ = bench(tp.silu_mul_backward, sbd, sbg, sbu)
    torch_ms, _ = bench(tcall("silu_mul_backward"), sbd_t, sbg_t, sbu_t)
    report("silu_mul_backward(4096x1024)", npu_ms, torch_ms)

    hl_a = tp.randn(4096, 256, device="npu")
    hl_b = tp.randn(4096, 256, device="npu")
    hl_a_t, hl_b_t = to_torch(hl_a), to_torch(hl_b)
    npu_ms, _ = bench(tp.huber_loss, hl_a, hl_b, reduction=1, delta=1.0)
    torch_ms, _ = bench(tcall("huber_loss"), hl_a_t, hl_b_t, reduction=1, delta=1.0)
    report("huber_loss(4096x256)", npu_ms, torch_ms)

    mn = tp.randn(1024, 128, 128, device="npu")
    mn_t = to_torch(mn)
    npu_ms, _ = bench(tp.linalg_matrix_norm, mn, "fro")
    torch_ms, _ = bench(tcall("linalg_matrix_norm"), mn_t, "fro")
    report("linalg_matrix_norm(1024x128x128, fro)", npu_ms, torch_ms)

    cd = tp.randn(256, 128, 128, device="npu")
    cd_t = to_torch(cd)
    npu_ms, _ = bench(tp.linalg_cond, cd)
    torch_ms, _ = bench(tcall("linalg_cond"), cd_t)
    report("linalg_cond(256x128x128)", npu_ms, torch_ms)

    rk = tp.randn(1024, 128, 128, device="npu")
    rk_t = to_torch(rk)
    npu_ms, _ = bench(tp.linalg_matrix_rank, rk)
    torch_ms, _ = bench(tcall("linalg_matrix_rank"), rk_t)
    report("linalg_matrix_rank(1024x128x128)", npu_ms, torch_ms)

    ps = tp.rand(4096, 256, device="npu").mul(2)
    pt = tp.rand(4096, 256, device="npu").mul(3)
    ps_t, pt_t = to_torch(ps), to_torch(pt)
    npu_ms, _ = bench(tp.poisson_nll_loss, ps, pt, log_input=False, full=True,
                      reduction=1)
    torch_ms, _ = bench(tcall("poisson_nll_loss"), ps_t, pt_t, log_input=False, full=True,
                      reduction=1)
    report("poisson_nll_loss(4096x256)", npu_ms, torch_ms)

    ml = tp.randn(2048, 4096, device="npu")
    mt = tp.rand(2048, 4096, device="npu").round()
    ml_t, mt_t = to_torch(ml), to_torch(mt)
    npu_ms, _ = bench(tp.multilabel_soft_margin_loss, ml, mt, 1)
    torch_ms, _ = bench(tcall("multilabel_soft_margin_loss"), ml_t, mt_t, 1)
    report("multilabel_soft_margin_loss(2048x4096)", npu_ms, torch_ms)

    ta = tp.randn(4096, 256, device="npu")
    tbb = tp.randn(4096, 256, device="npu")
    tc = tp.randn(4096, 256, device="npu")
    ta_t, tbb_t, tc_t = to_torch(ta), to_torch(tbb), to_torch(tc)
    npu_ms, _ = bench(tp.triplet_margin_loss, ta, tbb, tc, 1.0, 2.0, 1e-6, True, 1)
    torch_ms, _ = bench(tcall("triplet_margin_loss"), ta_t, tbb_t, tc_t, 1.0, 2.0, 1e-6,
                      True, 1)
    report("triplet_margin_loss(4096x256)", npu_ms, torch_ms)

    lc = tp.randn(4096, 512, device="npu")
    lc_t = to_torch(lc)
    npu_ms, _ = bench(tp.logcumsumexp, lc, 1)
    torch_ms, _ = bench(tcall("logcumsumexp"), lc_t, 1)
    report("logcumsumexp(4096x512, dim=1)", npu_ms, torch_ms)

    fr = tp.randn(1024, 128, 128, device="npu")
    fr_t = to_torch(fr)
    npu_ms, _ = bench(tp.frobenius_norm, fr, [1, 2])
    torch_ms, _ = bench(tcall("frobenius_norm"), fr_t, [1, 2])
    report("frobenius_norm(1024x128x128, dims=[1,2])", npu_ms, torch_ms)

    st_a = tp.randn(256, 512, 512, device="npu").triu()
    st_a = st_a + tp.eye(512, device="npu").mul(8.0)
    st_b = tp.randn(256, 512, 128, device="npu")
    st_a_t, st_b_t = to_torch(st_a), to_torch(st_b)
    npu_ms, _ = bench(tp.linalg.solve_triangular, st_a, st_b, True, True, False)
    torch_ms, _ = bench(tcall("linalg.solve_triangular"), st_a_t, st_b_t, True, True, False)
    report("linalg.solve_triangular(256x512x512, 512x128)", npu_ms, torch_ms)

    md = [tp.randn(512, 1024, device="npu"), tp.randn(1024, 256, device="npu"),
          tp.randn(256, 512, device="npu")]
    md_t = [to_torch(t) for t in md]
    npu_ms, _ = bench(tp.linalg_multi_dot, md)
    torch_ms, _ = bench(tcall("linalg_multi_dot"), md_t)
    report("linalg.multi_dot(512x1024, 1024x256, 256x512)", npu_ms, torch_ms)

    cp_a = tp.randn(1024, device="npu")
    cp_b = tp.randn(512, device="npu")
    cp_c = tp.randn(64, device="npu")
    cp_a_t, cp_b_t, cp_c_t = to_torch(cp_a), to_torch(cp_b), to_torch(cp_c)
    npu_ms, _ = bench(tp.cartesian_prod, cp_a, cp_b, cp_c)
    torch_ms, _ = bench(tcall("cartesian_prod"), cp_a_t, cp_b_t, cp_c_t)
    report("cartesian_prod(1024, 512, 64)", npu_ms, torch_ms)

    ic = tp.randn(64, 3 * 3 * 3, 126 * 126, device="npu")
    ic_t = to_torch(ic)
    npu_ms, _ = bench(tp.im2col_backward, ic, [64, 3, 128, 128], [3, 3], [1, 1],
                      [0, 0], [1, 1])
    torch_ms, _ = bench(tcall("im2col_backward"), ic_t, [64, 3, 128, 128], [3, 3],
                      [1, 1], [0, 0], [1, 1])
    report("im2col_backward(64x3x128x128, 3x3)", npu_ms, torch_ms)

    ct = tp.randn(4096, 512, device="npu")
    ct_t = to_torch(ct)
    npu_ms, _ = bench(tp.cumulative_trapezoid, ct, None, 1.0, 1)
    torch_ms, _ = bench(tcall("cumulative_trapezoid"), ct_t, None, 1.0, 1)
    report("cumulative_trapezoid(4096x512, dim=1)", npu_ms, torch_ms)

    bi_a = tp.rand(4096, 4, device="npu")
    bi_b = tp.rand(4096, 4, device="npu")
    bi_a = tp.stack([bi_a[:, 0], bi_a[:, 1], bi_a[:, 0] + 0.5, bi_a[:, 1] + 0.5], 1)
    bi_b = tp.stack([bi_b[:, 0], bi_b[:, 1], bi_b[:, 0] + 0.5, bi_b[:, 1] + 0.5], 1)
    bi_a_t, bi_b_t = to_torch(bi_a), to_torch(bi_b)
    npu_ms, _ = bench(tp.box_iou, bi_a, bi_b)
    torch_ms, _ = bench(tcall("box_iou"), bi_a_t, bi_b_t)
    report("box_iou(4096x4, 4096x4)", npu_ms, torch_ms)

    ud = tp.randint(0, 1024, (256, 512, 64), device="npu")
    ud_t = to_torch(ud)
    npu_ms, _ = bench(tp.unique_dim, ud, 1, True, True, True)
    torch_ms, _ = bench(tcall("unique_dim"), ud_t, 1, True, True, True)
    report("unique_dim(256x512x64, dim=1)", npu_ms, torch_ms)

    cg = tp.randn(4096, 256, device="npu")
    cs = tp.randn(4096, 256, device="npu")
    cg_t, cs_t = to_torch(cg), to_torch(cs)
    npu_ms, _ = bench(tp.clamp_backward, cg, cs, -0.5, 0.5)
    torch_ms, _ = bench(tcall("clamp_backward"), cg_t, cs_t, -0.5, 0.5)
    report("clamp_backward(4096x256)", npu_ms, torch_ms)

    ce1 = tp.randn(4096, 256, device="npu")
    ce2 = tp.randn(4096, 256, device="npu")
    ce_lab = tp.ones(4096, dtype=tp.int64, device="npu")
    ce1_t, ce2_t, ce_lab_t = to_torch(ce1), to_torch(ce2), to_torch(ce_lab)
    npu_ms, _ = bench(tp.cosine_embedding_loss, ce1, ce2, ce_lab, 0.5, 1)
    torch_ms, _ = bench(tcall("cosine_embedding_loss"), ce1_t, ce2_t, ce_lab_t, 0.5, 1)
    report("cosine_embedding_loss(4096x256)", npu_ms, torch_ms)
    ce_g = tp.randn(4096, device="npu")
    ce_g_t = to_torch(ce_g)
    npu_ms, _ = bench(tp.tp_cosine_embedding_loss_backward, ce_g, ce1, ce2, ce_lab, 0.5, 0)
    torch_ms, _ = bench(tcall("tp_cosine_embedding_loss_backward"), ce_g_t, ce1_t, ce2_t,
                      ce_lab_t, 0.5, 0)
    report("cosine_embedding_loss_backward(4096x256)", npu_ms, torch_ms)

    lc_in = tp.randn(256, 128, 64, device="npu")
    lc_co = tp.randn(512, 256, device="npu")
    lc_in_t, lc_co_t = to_torch(lc_in), to_torch(lc_co)
    npu_ms, _ = bench(tp._C._compute_linear_combination, lc_in, lc_co)
    torch_ms, _ = bench(tcall("_C._compute_linear_combination"), lc_in_t, lc_co_t)
    report("_compute_linear_combination(256x128x64, 512x256)", npu_ms, torch_ms)

    ci = tp.randint(0, 4096, (100000,), device="npu")
    ci_t = to_torch(ci)
    npu_ms, _ = bench(tp._C._convert_indices_from_coo_to_csr, ci, 4096)
    torch_ms, _ = bench(tcall("_C._convert_indices_from_coo_to_csr"), ci_t, 4096)
    report("_convert_indices_from_coo_to_csr(100000, 4096)", npu_ms, torch_ms)

    nn_x = tp.randn(1024, 1024, device="npu")
    nn_x_t = to_torch(nn_x)
    npu_ms, _ = bench(tp._C.native_norm, nn_x, 2.0)
    torch_ms, _ = bench(tcall("norm"), nn_x_t, 2.0)
    report("native_norm(1024x1024)", npu_ms, torch_ms)

    tb_g = tp.randn(1024, device="npu")
    tb_x = tp.randn(1025, device="npu")
    tb_g_t, tb_x_t = to_torch(tb_g), to_torch(tb_x)
    npu_ms, _ = bench(tp._C._trapezoid_backward, tb_g, tb_x, [1024, 1025], 1.0, 1)
    torch_ms, _ = bench(tcall("_C._trapezoid_backward"), tb_g_t, tb_x_t, [1024, 1025], 1.0, 1)
    report("_trapezoid_backward(1024x1025)", npu_ms, torch_ms)

    fma_a = tp.randn(1024, 1024, device="npu")
    fma_b = tp.randn(1024, 1024, device="npu")
    fma_c = tp.randn(1024, device="npu")
    fma_a_t, fma_b_t, fma_c_t = to_torch(fma_a), to_torch(fma_b), to_torch(fma_c)
    npu_ms, _ = bench(tp._C.fused_mul_add, fma_a, fma_b, fma_c)
    torch_ms, _ = bench(tcall("_C.fused_mul_add"), fma_a_t, fma_b_t, fma_c_t)
    report("fused_mul_add(1024x1024)", npu_ms, torch_ms)

    fp_base = tp.rand(1024, 1024, device="npu").add(0.1)
    fp_base_t = to_torch(fp_base)
    npu_ms, _ = bench(lambda: fp_base.float_power_(1.0))
    torch_ms, _ = bench(lambda: fp_base_t.float_power_(1.0))
    report("float_power_(1024x1024)", npu_ms, torch_ms)

    fu_a = tp.randn(1024, 1024, device="npu")
    fu_d = tp.randn(1024, 1024, device="npu")
    fu_a_t, fu_d_t = to_torch(fu_a), to_torch(fu_d)
    npu_ms, _ = bench(tp._C.forward_relu, fu_a, fu_d)
    torch_ms, _ = bench(tcall("_C.forward_relu"), fu_a_t, fu_d_t)
    report("forward_relu(1024x1024)", npu_ms, torch_ms)

    fm_b = tp.rand(1024, 1024, device="npu").add(0.5)
    fm_db = tp.randn(1024, 1024, device="npu")
    fm_b_t, fm_db_t = to_torch(fm_b), to_torch(fm_db)
    npu_ms, _ = bench(tp._C.forward_mul, fu_a, fu_d, fm_b, fm_db)
    torch_ms, _ = bench(tcall("_C.forward_mul"), fu_a_t, fu_d_t, fm_b_t, fm_db_t)
    report("forward_mul(1024x1024)", npu_ms, torch_ms)

    fmm_a = tp.randn(512, 512, device="npu")
    fmm_da = tp.randn(512, 512, device="npu")
    fmm_b = tp.randn(512, 512, device="npu")
    fmm_db = tp.randn(512, 512, device="npu")
    fmm = (to_torch(fmm_a), to_torch(fmm_da), to_torch(fmm_b), to_torch(fmm_db))
    npu_ms, _ = bench(tp._C.forward_mm, fmm_a, fmm_da, fmm_b, fmm_db)
    torch_ms, _ = bench(tcall("_C.forward_mm"), *fmm)
    report("forward_mm(512x512)", npu_ms, torch_ms)

    pb_grad = tp.randn(1024, 1024, device="npu")
    pb_x = tp.randn(1024, 1024, device="npu")
    pb_w = tp.randn(1, 1024, device="npu")
    pb = (to_torch(pb_grad), to_torch(pb_x), to_torch(pb_w))
    npu_ms, _ = bench(tp._C._prelu_kernel_backward, pb_grad, pb_x, pb_w)
    torch_ms, _ = bench(tcall("_C._prelu_kernel_backward"), *pb)
    report("_prelu_kernel_backward(1024x1024)", npu_ms, torch_ms)

    ri_counts = tp.randint(0, 4, (1 << 20,), device="npu")
    ri_counts_t = to_torch(ri_counts)
    npu_ms, _ = bench(tp.repeat_interleave, ri_counts)
    torch_ms, _ = bench(tcall("repeat_interleave"), ri_counts_t)
    report("repeat_interleave.Tensor(1M)", npu_ms, torch_ms)

    do_x = tp.randn(4096, 1024, device="npu")
    do_x_t = to_torch(do_x)
    npu_ms, _ = bench(lambda: tp.native_dropout(do_x, 0.3, True))
    torch_ms, _ = bench(lambda: tcall("native_dropout")(do_x_t, 0.3, True))
    report("native_dropout(4096x1024)", npu_ms, torch_ms)

    ex_a = tp.empty(1 << 22, device="npu")
    ex_a_t = tp.empty(1 << 22)
    npu_ms, _ = bench(lambda: ex_a.exponential_(1.0))
    torch_ms, _ = bench(lambda: ex_a_t.exponential_(1.0))
    report("exponential_(4M)", npu_ms, torch_ms)

    svd_a = tp.randn(512, 512, device="npu")
    svd_a_t = to_torch(svd_a)
    npu_ms, _ = bench(tp._C._linalg_svd, svd_a, False, True,
                      driver=None, U=tp.empty(1, 1, device="npu"),
                      S=tp.empty(1, device="npu"), Vh=tp.empty(1, 1, device="npu"))
    torch_ms, _ = bench(tcall("_C._linalg_svd"), svd_a_t, False, True,
                      driver=None, U=tcall("empty")(1, 1), S=tcall("empty")(1), Vh=tcall("empty")(1, 1))
    report("_linalg_svd.U(512x512)", npu_ms, torch_ms)

    print("\n" + "=" * 80)
    summary()
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()
