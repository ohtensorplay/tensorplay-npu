"""Device kernels for the CANN-Bench operator set, against the host.

Every check recomputes the same expression on the host, so the comparison is
the operator contract rather than a second device run.  The operators come
from the CANN-Bench tasks (RMSNorm, LayerNorm, NLLLoss, ArgMax, CumMin,
Gather, Scatter, IndexSelect, Sort, TopK, GCD); needs an NPU and the toolkit.
"""

import os

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_npu = pytest.importorskip("tensorplay_npu")

if not os.path.isfile(os.path.join(tensorplay_npu.ascend_home(), "include", "acl", "acl.h")):
    pytest.skip("CANN toolkit not installed", allow_module_level=True)

tensorplay_npu.load()
if not tp.npu.is_available():
    pytest.skip("no NPU device", allow_module_level=True)

F = tp.nn.functional

# (dtype, absolute tolerance) pairs for the accumulated reductions.
DTYPES = [(tp.float32, 1e-4), (tp.float16, 4e-3), (tp.bfloat16, 3e-2)]


def close(actual, expected, tol=1e-4, name="value"):
    assert actual.device.type == "npu", actual.device
    got = actual.cpu().to(tp.float64)
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))
    if got.numel() == 0:
        return
    err = (got - want).abs().max().item()
    scale = want.abs().max().item()
    assert err <= tol or (scale > 0 and err / scale <= tol), (
        f"{name}: max error {err} on scale {scale} (tolerance {tol})")


def rand(*shape, seed=0, dtype=tp.float32):
    tp.manual_seed(seed)
    return tp.randn(*shape).to(dtype)


# -- normalization ----------------------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("shape,norm", [((4, 8, 16), (16,)), ((2, 3, 2, 16), (2, 16))])
def test_rms_norm_forward(shape, norm, dtype, tol):
    x, w = rand(*shape, dtype=dtype), rand(*norm, seed=1, dtype=dtype)
    close(F.rms_norm(x.to("npu"), norm, w.to("npu"), 1e-6), F.rms_norm(x, norm, w, 1e-6),
          tol, "rms_norm")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_rms_norm_backward(dtype, tol):
    x, w = rand(4, 8, 16, dtype=dtype), rand(16, seed=1, dtype=dtype)
    dn = x.to("npu").requires_grad_(True)
    dw = w.to("npu").requires_grad_(True)
    F.rms_norm(dn, (16,), dw, 1e-6).sum().backward()
    hn = x.clone().requires_grad_(True)
    hw = w.clone().requires_grad_(True)
    F.rms_norm(hn, (16,), hw, 1e-6).sum().backward()
    close(dn.grad, hn.grad, tol, "rms_norm grad_input")
    close(dw.grad, hw.grad, tol, "rms_norm grad_weight")


def test_rms_norm_without_weight():
    x = rand(4, 8, 16)
    close(F.rms_norm(x.to("npu"), (16,), None, 1e-6), F.rms_norm(x, (16,), None, 1e-6))


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_layer_norm_forward_backward(dtype, tol):
    x, w, b = rand(4, 8, 16, dtype=dtype), rand(16, seed=1, dtype=dtype), \
        rand(16, seed=2, dtype=dtype)
    dn = x.to("npu").requires_grad_(True)
    dw = w.to("npu").requires_grad_(True)
    db = b.to("npu").requires_grad_(True)
    F.layer_norm(dn, (16,), dw, db, 1e-5).sum().backward()
    hn = x.clone().requires_grad_(True)
    hw = w.clone().requires_grad_(True)
    hb = b.clone().requires_grad_(True)
    F.layer_norm(hn, (16,), hw, hb, 1e-5).sum().backward()
    close(dn.grad, hn.grad, tol, "layer_norm grad_input")
    close(dw.grad, hw.grad, tol, "layer_norm grad_weight")
    close(db.grad, hb.grad, tol, "layer_norm grad_bias")


# -- losses -----------------------------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("logits_shape,target_shape",
                         [((64, 100), (64,)),
                          ((8, 10, 6), (8, 6)),
                          ((4, 5, 3, 2), (4, 3, 2))])
def test_cross_entropy_forward_backward(reduction, logits_shape, target_shape, dtype, tol):
    logits = rand(*logits_shape, dtype=dtype)
    labels = tp.randint(0, logits_shape[1], target_shape)
    dn = logits.to("npu").requires_grad_(True)
    got = F.cross_entropy(dn, labels.to("npu"), reduction=reduction)
    got.sum().backward()
    hn = logits.clone().requires_grad_(True)
    want = F.cross_entropy(hn, labels, reduction=reduction)
    want.sum().backward()
    close(got, want, tol, f"cross_entropy {reduction}")
    close(dn.grad, hn.grad, tol, f"cross_entropy {reduction} grad")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_cross_entropy_class_weights(dtype, tol):
    logits, labels = rand(32, 10, dtype=dtype), tp.randint(0, 10, (32,))
    weight = rand(10, seed=3, dtype=dtype)
    dn = logits.to("npu").requires_grad_(True)
    F.cross_entropy(dn, labels.to("npu"), weight=weight.to("npu")).sum().backward()
    hn = logits.clone().requires_grad_(True)
    F.cross_entropy(hn, labels, weight=weight).sum().backward()
    close(dn.grad, hn.grad, tol, "cross_entropy weighted grad")


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_cross_entropy_ignore_index(reduction):
    logits, labels = rand(9, 7), tp.randint(0, 7, (9,))
    labels[::3] = -5
    dn = logits.to("npu")
    got = F.cross_entropy(dn, labels.to("npu"), ignore_index=-5, reduction=reduction)
    want = F.cross_entropy(logits, labels, ignore_index=-5, reduction=reduction)
    close(got, want, 1e-6, f"cross_entropy ignore_index {reduction}")


def test_cross_entropy_all_ignored():
    logits, labels = rand(6, 5), tp.full((6,), -5, dtype=tp.int64)
    dn = logits.to("npu")
    got = F.cross_entropy(dn, labels.to("npu"), ignore_index=-5, reduction="sum")
    want = F.cross_entropy(logits, labels, ignore_index=-5, reduction="sum")
    close(got, want, name="cross_entropy all ignored")


# -- scans ------------------------------------------------------------------

def test_cumsum_and_cum_arith():
    x = rand(5, 7)
    d = x.to("npu")
    close(tp.cumsum(d, 1), tp.cumsum(x, 1), name="cumsum")
    v, i = tp.cummin(d, 1)
    rv, ri = tp.cummin(x, 1)
    close(v, rv, name="cummin values")
    close(i, ri, name="cummin indices")
    v, i = tp.cummax(d, 0)
    rv, ri = tp.cummax(x, 0)
    close(v, rv, name="cummax values")
    close(i, ri, name="cummax indices")


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.int32, tp.int64])
def test_scan_dtypes(dtype):
    import numpy as np

    if dtype in (tp.int32, tp.int64):
        x = tp.from_numpy((np.arange(35).reshape(5, 7) - 17).astype(np.int64)).to(dtype)
    else:
        x = rand(5, 7, dtype=dtype)
    d = x.to("npu")
    tol = 4e-3 if dtype in (tp.float16, tp.bfloat16) else 0
    for dim in (0, 1, -1):
        close(tp.cumsum(d, dim), tp.cumsum(x, dim), tol, f"cumsum {dtype} d{dim}")
    for dim in (0, 1):
        v, i = tp.cummin(d, dim)
        rv, ri = tp.cummin(x, dim)
        close(v, rv, tol, f"cummin values {dtype} d{dim}")
        close(i, ri, name=f"cummin indices {dtype} d{dim}")
        v, i = tp.cummax(d, dim)
        rv, ri = tp.cummax(x, dim)
        close(v, rv, tol, f"cummax values {dtype} d{dim}")
        close(i, ri, name=f"cummax indices {dtype} d{dim}")


def test_argmax_argmin():
    x = rand(5, 7)
    d = x.to("npu")
    close(d.argmax(), x.argmax(), name="argmax")
    close(d.argmax(1), x.argmax(1), name="argmax dim")
    close(d.argmin(0), x.argmin(0), name="argmin dim")


@pytest.mark.parametrize("dtype", [tp.int8, tp.int32, tp.int64])
def test_argmax_argmin_integer(dtype):
    import numpy as np

    x = tp.from_numpy(np.arange(-10, 25).reshape(5, 7).astype(np.int64)).to(dtype)
    d = x.to("npu")
    close(d.argmax(), x.argmax(), name=f"argmax {dtype}")
    close(d.argmax(1), x.argmax(1), name=f"argmax dim {dtype}")
    close(d.argmin(0), x.argmin(0), name=f"argmin dim {dtype}")


# -- indexing ---------------------------------------------------------------

def test_gather_index_select():
    x = rand(5, 7)
    d = x.to("npu")
    idx = tp.randint(0, 7, (5, 3))
    close(tp.gather(d, 1, idx.to("npu")), tp.gather(x, 1, idx), name="gather")
    sel = tp.tensor([0, 2, 4], dtype=tp.int64)
    close(tp.index_select(d, 0, sel.to("npu")), tp.index_select(x, 0, sel), name="index_select")


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.int32, tp.int64])
def test_gather_index_select_dtypes(dtype):
    import numpy as np

    if dtype in (tp.int32, tp.int64):
        x = tp.from_numpy((np.arange(35).reshape(5, 7) - 17).astype(np.int64)).to(dtype)
    else:
        x = rand(5, 7, dtype=dtype)
    d = x.to("npu")
    tol = 0 if dtype in (tp.int32, tp.int64) else 0  # gather copies values exactly
    idx = tp.randint(0, 7, (5, 3))
    close(tp.gather(d, 1, idx.to("npu")), tp.gather(x, 1, idx), tol,
          f"gather {dtype}")
    idx0 = tp.randint(0, 5, (4, 7))
    close(tp.gather(d, 0, idx0.to("npu")), tp.gather(x, 0, idx0), tol,
          f"gather dim0 {dtype}")
    sel = tp.tensor([0, 2, 4], dtype=tp.int64)
    close(tp.index_select(d, 0, sel.to("npu")), tp.index_select(x, 0, sel), tol,
          f"index_select {dtype}")


def test_scatter():
    base, src = tp.zeros(5, 7), rand(5, 3)
    idx = tp.randint(0, 7, (5, 3))
    close(base.to("npu").scatter(1, idx.to("npu"), src.to("npu")),
          base.scatter(1, idx, src), name="scatter.src")
    close(base.to("npu").scatter(1, idx.to("npu"), 2.0),
          base.scatter(1, idx, 2.0), name="scatter.value")


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.int32, tp.int64])
def test_scatter_dtypes(dtype):
    import numpy as np

    base = tp.zeros(6, 9).to(dtype)
    src = tp.from_numpy(np.arange(18).reshape(6, 3).astype(np.float64)).to(dtype)
    idx = tp.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8]],
                    dtype=tp.int64)
    close(base.to("npu").scatter(1, idx.to("npu"), src.to("npu")),
          base.scatter(1, idx, src), name=f"scatter.src {dtype}")


@pytest.mark.parametrize("reduce", ["sum", "prod", "amax", "amin"])
def test_scatter_reduce(reduce):
    base, src = rand(5, 7), rand(5, 3, seed=1)
    idx = tp.randint(0, 7, (5, 3))
    got = tp.scatter_reduce(base.to("npu"), 1, idx.to("npu"), src.to("npu"), reduce,
                            include_self=True)
    want = tp.scatter_reduce(base, 1, idx, src, reduce, include_self=True)
    close(got, want, 1e-5, f"scatter_reduce {reduce}")


def test_gcd():
    a = tp.tensor([12, 18, 24], dtype=tp.int32)
    b = tp.tensor([8, 12, 36], dtype=tp.int32)
    close(tp.gcd(a.to("npu"), b.to("npu")), tp.gcd(a, b), name="gcd")


@pytest.mark.parametrize("dtype", [tp.int16, tp.int32])
def test_gcd_broadcast(dtype):
    import numpy as np

    a = tp.from_numpy(np.random.default_rng(0).integers(1, 1000, (7, 9)).astype(
        np.int16 if dtype == tp.int16 else np.int32)).to(dtype)
    b = tp.from_numpy(np.random.default_rng(1).integers(1, 100, (1, 9)).astype(
        np.int16 if dtype == tp.int16 else np.int32)).to(dtype)
    close(tp.gcd(a.to("npu"), b.to("npu")), tp.gcd(a, b), name=f"gcd broadcast {dtype}")


# -- ordering ---------------------------------------------------------------

def test_sort_and_topk():
    x = rand(5, 7)
    d = x.to("npu")
    close(tp.sort(d, 1)[0], tp.sort(x, 1)[0], name="sort values")
    close(tp.sort(d, 1)[1], tp.sort(x, 1)[1], name="sort indices")
    close(tp.topk(d, 3, 1)[0], tp.topk(x, 3, 1)[0], name="topk values")
    close(tp.topk(d, 3, 1)[1], tp.topk(x, 3, 1)[1], name="topk indices")


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.int8, tp.int32, tp.int64])
def test_sort_and_topk_dtypes(dtype):
    import numpy as np

    if dtype in (tp.int8, tp.int32, tp.int64):
        # Distinct values keep the index order unambiguous.
        values = np.arange(35, dtype=np.int64).reshape(5, 7) - 17
        x = tp.from_numpy(values.astype(np.int64)).to(dtype)
    else:
        x = rand(5, 7, dtype=dtype)
    d = x.to("npu")
    for dim in (0, 1):
        close(tp.sort(d, dim)[0], tp.sort(x, dim)[0], 4e-3, f"sort values {dtype} d{dim}")
        close(tp.sort(d, dim)[1], tp.sort(x, dim)[1], 0, f"sort indices {dtype} d{dim}")
    close(tp.topk(d, 3, 1)[0], tp.topk(x, 3, 1)[0], 4e-3, f"topk values {dtype}")
    close(tp.topk(d, 3, 1)[1], tp.topk(x, 3, 1)[1], name=f"topk indices {dtype}")
    v, i = tp.topk(d, 4, 0, largest=False)
    rv, ri = tp.topk(x, 4, 0, largest=False)
    close(v, rv, 4e-3, f"topk min values {dtype}")
    close(i, ri, name=f"topk min indices {dtype}")