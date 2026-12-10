"""Tests for the P0–P2 operator additions: unary extensions, reductions,
comparison, cross-entropy, add_relu, embedding.  Needs an NPU and the toolkit.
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


# -- P0a: unary extensions ---------------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("op", ["sin", "cos", "tan", "atan",
                                "sinh", "cosh", "asinh"])
def test_trig_hyp(dtype, tol, op):
    x = rand(8, 16, dtype=dtype)
    d = x.to("npu")
    close(getattr(d, op)(), getattr(x, op)(), tol, op)


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("op", ["asin", "acos"])
def test_trig_bounded(dtype, tol, op):
    tp.manual_seed(0)
    x = tp.rand(8, 16, dtype=dtype).mul(2).sub(1)  # [-1, 1]
    d = x.to("npu")
    close(getattr(d, op)(), getattr(x, op)(), tol, op)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_acosh(dtype, tol):
    tp.manual_seed(0)
    x = tp.rand(8, 16, dtype=dtype).add(1.1)  # [1.1, 2.1]
    d = x.to("npu")
    close(d.acosh(), x.acosh(), tol, "acosh")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_atanh(dtype, tol):
    tp.manual_seed(0)
    x = tp.rand(8, 16, dtype=dtype).mul(1.8).sub(0.9)  # [-0.9, 0.9]
    d = x.to("npu")
    close(d.atanh(), x.atanh(), tol, "atanh")


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("op", ["ceil", "floor", "round", "trunc"])
def test_rounding(dtype, tol, op):
    x = rand(8, 16, dtype=dtype)
    d = x.to("npu")
    close(getattr(d, op)(), getattr(x, op)(), tol, op)


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("op", ["expm1", "sign", "erf", "erfc", "sinc"])
def test_remaining_unary(dtype, tol, op):
    x = rand(8, 16, dtype=dtype)
    d = x.to("npu")
    close(getattr(d, op)(), getattr(x, op)(), tol, op)


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("op", ["log1p", "log2", "log10"])
def test_log_variants(dtype, tol, op):
    tp.manual_seed(0)
    x = tp.rand(8, 16, dtype=dtype).add(0.5)  # positive
    d = x.to("npu")
    close(getattr(d, op)(), getattr(x, op)(), tol, op)


# -- P0b: reductions ---------------------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_global_max_min(dtype, tol):
    x = rand(8, 16, dtype=dtype)
    d = x.to("npu")
    close(d.max(), x.max(), tol, "max")
    close(d.min(), x.min(), tol, "min")


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("keepdim", [True, False])
def test_max_min_dim(dtype, tol, keepdim):
    x = rand(4, 8, dtype=dtype)
    d = x.to("npu")
    v, i = d.max(0, keepdim=keepdim)
    rv, ri = x.max(0, keepdim=keepdim)
    close(v, rv, tol, "max_dim values")
    close(i, ri, 0, "max_dim indices")
    v, i = d.min(1, keepdim=keepdim)
    rv, ri = x.min(1, keepdim=keepdim)
    close(v, rv, tol, "min_dim values")
    close(i, ri, 0, "min_dim indices")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_prod(dtype, tol):
    x = rand(4, 8, dtype=dtype)
    d = x.to("npu")
    close(d.prod(), x.prod(), tol, "prod")
    close(d.prod(0), x.prod(0), tol, "prod dim")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_var_std(dtype, tol):
    x = rand(4, 8, dtype=dtype)
    d = x.to("npu")
    close(d.var(), x.var(), tol, "var")
    close(d.std(), x.std(), tol, "std")
    close(d.var(0), x.var(0), tol, "var dim")
    close(d.std(1), x.std(1), tol, "std dim")


# -- P0c: comparison --------------------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_eq_ne_lt_gt(dtype, tol):
    x = rand(8, 16, dtype=dtype)
    y = rand(8, 16, seed=1, dtype=dtype)
    d, e = x.to("npu"), y.to("npu")
    close(tp.eq(d, e), tp.eq(x, y), 0, "eq")
    close(tp.ne(d, e), tp.ne(x, y), 0, "ne")
    close(tp.lt(d, e), tp.lt(x, y), 0, "lt")
    close(tp.gt(d, e), tp.gt(x, y), 0, "gt")
    close(tp.ge(d, e), tp.ge(x, y), 0, "ge")
    close(tp.le(d, e), tp.le(x, y), 0, "le")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_eq_ne_scalar(dtype, tol):
    x = rand(8, dtype=dtype)
    d = x.to("npu")
    close(tp.eq(d, 0.5), tp.eq(x, 0.5), 0, "eq scalar")
    close(tp.ne(d, 0.5), tp.ne(x, 0.5), 0, "ne scalar")
    close(tp.lt(d, 0.5), tp.lt(x, 0.5), 0, "lt scalar")
    close(tp.gt(d, 0.5), tp.gt(x, 0.5), 0, "gt scalar")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_maximum_minimum(dtype, tol):
    x = rand(8, 16, dtype=dtype)
    y = rand(8, 16, seed=1, dtype=dtype)
    d, e = x.to("npu"), y.to("npu")
    close(tp.maximum(d, e), tp.maximum(x, y), tol, "maximum")
    close(tp.minimum(d, e), tp.minimum(x, y), tol, "minimum")


# -- P1: cross-entropy + add_relu -------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_cross_entropy(dtype, tol, reduction):
    logits = rand(32, 10, dtype=dtype)
    labels = tp.randint(0, 10, (32,))
    d = logits.to("npu")
    got = F.cross_entropy(d, labels.to("npu"), reduction=reduction)
    want = F.cross_entropy(logits, labels, reduction=reduction)
    close(got, want, tol, f"cross_entropy {reduction}")


def test_add_relu():
    a = rand(4, 4)
    b = rand(4, 4, seed=1)
    d, e = a.to("npu"), b.to("npu")
    close(tp.add_relu(d, e), tp.relu(a + b), 1e-5, "add_relu")


# -- P2: embedding ------------------------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_embedding(dtype, tol):
    weight = rand(100, 16, dtype=dtype)
    indices = tp.tensor([0, 5, 10, 99, 42], dtype=tp.int64)
    d = weight.to("npu")
    got = F.embedding(indices.to("npu"), d)
    want = F.embedding(indices, weight)
    close(got, want, tol, "embedding")


# -- P3: conv2d, avg_pool2d, mse_loss, arange, eye, linspace -------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_conv2d(dtype, tol):
    x = rand(2, 3, 8, 8, dtype=dtype)
    w = rand(6, 3, 3, 3, seed=1, dtype=dtype)
    b = rand(6, seed=2, dtype=dtype)
    d = x.to("npu")
    got = F.conv2d(d, w.to("npu"), b.to("npu"))
    want = F.conv2d(x, w, b)
    close(got, want, tol, "conv2d")


def test_avg_pool2d():
    # aclnnAvgPool2d only supports float32 on this CANN version.
    x = rand(2, 3, 8, 8, dtype=tp.float32)
    d = x.to("npu")
    close(F.avg_pool2d(d, 2, 2), F.avg_pool2d(x, 2, 2), 1e-4, "avg_pool2d")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_mse_loss(dtype, tol):
    pred = rand(8, dtype=dtype)
    target = rand(8, seed=1, dtype=dtype)
    d, t = pred.to("npu"), target.to("npu")
    close(F.mse_loss(d, t, reduction="none"), F.mse_loss(pred, target, reduction="none"),
          tol, "mse_loss none")
    close(F.mse_loss(d, t), F.mse_loss(pred, target), tol, "mse_loss mean")


def test_arange():
    d = tp.arange(0, 10, 1, dtype=tp.float32, device="npu")
    close(d, tp.arange(0, 10, 1, dtype=tp.float32), 0, "arange")


def test_eye():
    d = tp.eye(4, dtype=tp.float32, device="npu")
    close(d, tp.eye(4, dtype=tp.float32), 0, "eye")


def test_linspace():
    d = tp.linspace(0, 1, 5, dtype=tp.float32, device="npu")
    close(d, tp.linspace(0, 1, 5, dtype=tp.float32), 1e-5, "linspace")


# -- max_pool2d ---------------------------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_max_pool2d(dtype, tol):
    # aclnnMaxPool2dWithMask only supports float32 on this CANN version.
    if dtype != tp.float32:
        pytest.skip("max_pool2d: float32 only")
    x = rand(2, 3, 8, 8, dtype=dtype)
    d = x.to("npu")
    close(F.max_pool2d(d, 2, 2), F.max_pool2d(x, 2, 2), tol, "max_pool2d")


# -- mse_loss mean/sum (0-d output) -------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_mse_loss_mean(dtype, tol):
    pred = rand(8, dtype=dtype)
    target = rand(8, seed=1, dtype=dtype)
    d, t = pred.to("npu"), target.to("npu")
    close(F.mse_loss(d, t), F.mse_loss(pred, target), tol, "mse_loss mean")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_mse_loss_sum(dtype, tol):
    pred = rand(8, dtype=dtype)
    target = rand(8, seed=1, dtype=dtype)
    d, t = pred.to("npu"), target.to("npu")
    close(F.mse_loss(d, t, reduction="sum"), F.mse_loss(pred, target, reduction="sum"),
          tol, "mse_loss sum")


# -- random operators --------------------------------------------------------

def test_rand():
    d = tp.rand(10, dtype=tp.float32, device="npu")
    assert d.shape == tp.Size([10])
    assert d.dtype == tp.float32
    assert (d >= 0).all() and (d < 1).all()


def test_randn():
    d = tp.randn(10, dtype=tp.float32, device="npu")
    assert d.shape == tp.Size([10])
    assert d.dtype == tp.float32


def test_randint():
    d = tp.randint(0, 10, (5,), dtype=tp.int64, device="npu")
    assert d.shape == tp.Size([5])
    assert d.dtype == tp.int64
    assert (d >= 0).all() and (d < 10).all()


def test_bernoulli():
    x = tp.randn(10, device="npu")
    d = tp.bernoulli(x)
    assert d.shape == tp.Size([10])
    assert d.dtype == tp.float32
    assert set(d.cpu().tolist()).issubset({0.0, 1.0})


def test_normal_():
    x = tp.randn(10, device="npu")
    x.normal_(0, 1)
    assert x.shape == tp.Size([10])


def test_uniform_():
    x = tp.randn(10, device="npu")
    x.uniform_(0, 1)
    assert x.shape == tp.Size([10])
    assert (x >= 0).all() and (x < 1).all()


def test_random_():
    x = tp.randn(10, device="npu")
    x.random_()
    assert x.shape == tp.Size([10])
    assert (x >= 0).all() and (x < 1).all()


# -- shape, layout and view operators ----------------------------------------

def same(actual, expected, name="value"):
    assert actual.device.type == "npu", actual.device
    assert tuple(actual.shape) == tuple(expected.shape), (
        name, tuple(actual.shape), tuple(expected.shape))
    assert actual.cpu().tolist() == expected.cpu().tolist(), name


def test_constant_pad_nd():
    x = rand(2, 3, dtype=tp.float32)
    close(tp.constant_pad_nd(x.to("npu"), (1, 2, 1, 0), 0.5),
          tp.constant_pad_nd(x, (1, 2, 1, 0), 0.5), 1e-5, "constant_pad_nd")


def test_repeat():
    x = rand(2, 3, dtype=tp.float32)
    close(x.to("npu").repeat(2, 3, 1), x.repeat(2, 3, 1), 1e-5, "repeat")


def test_tril_triu():
    x = rand(4, 5, dtype=tp.float32)
    d = x.to("npu")
    close(tp.tril(d, 1), tp.tril(x, 1), 1e-5, "tril")
    close(tp.triu(d, -1), tp.triu(x, -1), 1e-5, "triu")


def test_roll():
    x = rand(3, 4, dtype=tp.float32)
    d = x.to("npu")
    close(tp.roll(d, 2, 1), tp.roll(x, 2, 1), 1e-5, "roll dim")
    close(tp.roll(d, (1, -2), (0, 1)), tp.roll(x, (1, -2), (0, 1)), 1e-5,
          "roll dims")
    close(tp.roll(d, (3, -2), (0, 1)), tp.roll(x, (3, -2), (0, 1)), 1e-5,
          "roll skips a whole extent")
    close(tp.roll(d, 5), tp.roll(x, 5), 1e-5, "roll flat")
    unchanged = tp.roll(d, (3, -4), (0, 1))
    close(unchanged, x, 1e-5, "roll copies on a no-op")
    unchanged.zero_()
    close(d, x, 1e-5, "roll keeps independent storage")


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("dims", [(1,), (0, 1)])
@pytest.mark.parametrize("keepdim", [False, True])
def test_logsumexp_strided(dtype, tol, dims, keepdim):
    x = rand(7, 5, dtype=dtype)
    expected = tp.logsumexp(x.transpose(0, 1), dims, keepdim)
    actual = tp.logsumexp(x.to("npu").transpose(0, 1), dims, keepdim)
    assert actual.dtype == expected.dtype
    close(actual, expected, tol, "logsumexp")


def test_diagonal_trace():
    x = rand(5, 5, dtype=tp.float32)
    d = x.to("npu")
    close(tp.diagonal(d, 1), tp.diagonal(x, 1), 1e-5, "diagonal")
    close(tp.diagonal(d, -2, 0, 1), tp.diagonal(x, -2, 0, 1), 1e-5,
          "diagonal neg")
    close(tp.trace(d), tp.trace(x), 1e-5, "trace")


def test_diag_diag_embed():
    v = rand(4, dtype=tp.float32)
    d = v.to("npu")
    close(tp.diag(d, 1), tp.diag(v, 1), 1e-5, "diag")
    close(tp.diag_embed(d, 1), tp.diag_embed(v, 1), 1e-5, "diag_embed")


def test_expand_broadcast_to():
    x = rand(1, 4, dtype=tp.float32)
    d = x.to("npu")
    close(d.expand(3, 4), x.expand(3, 4), 1e-5, "expand")
    close(tp.broadcast_to(d, (2, 3, 4)), tp.broadcast_to(x, (2, 3, 4)), 1e-5,
          "broadcast_to")


def test_im2col():
    x = rand(1, 2, 5, 5, dtype=tp.float32)
    close(tp.im2col(x.to("npu"), (3, 3), (1, 1), (1, 1), (2, 2)),
          tp.im2col(x, (3, 3), (1, 1), (1, 1), (2, 2)), 1e-5, "im2col")


# -- pooling and upsampling --------------------------------------------------

def test_max_pool2d_with_indices():
    x = rand(2, 3, 8, 8, dtype=tp.float32)
    dv, di = F.max_pool2d(x.to("npu"), 2, 2, return_indices=True)
    hv, hi = F.max_pool2d(x, 2, 2, return_indices=True)
    close(dv, hv, 1e-5, "max_pool2d values")
    same(di, hi, "max_pool2d indices")


def test_max_pool2d_backward():
    x = rand(2, 3, 8, 8, dtype=tp.float32)
    dn = x.to("npu").requires_grad_(True)
    F.max_pool2d(dn, 2, 2).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.max_pool2d(hn, 2, 2).sum().backward()
    close(dn.grad, hn.grad, 1e-5, "max_pool2d grad")


def test_adaptive_avg_pool2d():
    x = rand(2, 3, 8, 8, dtype=tp.float32)
    close(F.adaptive_avg_pool2d(x.to("npu"), (4, 4)),
          F.adaptive_avg_pool2d(x, (4, 4)), 1e-5, "adaptive_avg_pool2d")
    dn = x.to("npu").requires_grad_(True)
    F.adaptive_avg_pool2d(dn, (4, 4)).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.adaptive_avg_pool2d(hn, (4, 4)).sum().backward()
    close(dn.grad, hn.grad, 1e-5, "adaptive_avg_pool2d grad")


def test_adaptive_max_pool2d():
    x = rand(2, 3, 8, 8, dtype=tp.float32)
    close(F.adaptive_max_pool2d(x.to("npu"), (4, 4)),
          F.adaptive_max_pool2d(x, (4, 4)), 1e-5, "adaptive_max_pool2d")


def test_upsample_nearest2d():
    x = rand(2, 3, 4, 4, dtype=tp.float32)
    close(F.interpolate(x.to("npu"), scale_factor=2, mode="nearest"),
          F.interpolate(x, scale_factor=2, mode="nearest"), 1e-5,
          "upsample_nearest2d")
    dn = x.to("npu").requires_grad_(True)
    F.interpolate(dn, scale_factor=2, mode="nearest").sum().backward()
    hn = x.clone().requires_grad_(True)
    F.interpolate(hn, scale_factor=2, mode="nearest").sum().backward()
    close(dn.grad, hn.grad, 1e-5, "upsample_nearest2d grad")


@pytest.mark.parametrize("scale_factor", [2, 1.5])
def test_upsample_nearest_exact2d(scale_factor):
    x = rand(2, 3, 4, 4, dtype=tp.float32)
    close(F.interpolate(x.to("npu"), scale_factor=scale_factor, mode="nearest-exact"),
          F.interpolate(x, scale_factor=scale_factor, mode="nearest-exact"), 1e-5,
          "upsample_nearest_exact2d")


@pytest.mark.parametrize("scale_factor", [2, 1.5])
@pytest.mark.parametrize("shape", [(2, 3, 8), (2, 3, 8, 6)])
def test_upsample_nearest_exact_backward(shape, scale_factor):
    x = rand(*shape, dtype=tp.float32)
    cpu = x.clone().requires_grad_(True)
    npu = x.to("npu").requires_grad_(True)
    expected = F.interpolate(cpu, scale_factor=scale_factor, mode="nearest-exact")
    actual = F.interpolate(npu, scale_factor=scale_factor, mode="nearest-exact")
    weights = rand(*expected.shape, seed=1, dtype=tp.float32)
    (expected * weights).sum().backward()
    (actual * weights.to("npu")).sum().backward()
    close(npu.grad, cpu.grad, 1e-5, "nearest-exact backward")


def test_upsample_bilinear2d():
    x = rand(2, 3, 4, 4, dtype=tp.float32)
    close(F.interpolate(x.to("npu"), scale_factor=2, mode="bilinear",
                        align_corners=False),
          F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False),
          1e-5, "upsample_bilinear2d")
    dn = x.to("npu").requires_grad_(True)
    F.interpolate(dn, scale_factor=2, mode="bilinear",
                  align_corners=False).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.interpolate(hn, scale_factor=2, mode="bilinear",
                  align_corners=False).sum().backward()
    close(dn.grad, hn.grad, 1e-5, "upsample_bilinear2d grad")


# -- selection and counting --------------------------------------------------

def test_masked_select():
    x = rand(2, 3, dtype=tp.float32)
    mask = rand(2, 3, seed=1, dtype=tp.float32).gt(0)
    close(tp.masked_select(x.to("npu"), mask.to("npu")),
          tp.masked_select(x, mask), 1e-5, "masked_select")


def test_nonzero():
    x = tp.tensor([[0.0, 1.0], [2.0, 0.0]], dtype=tp.float32)
    same(tp.nonzero(x.to("npu")), tp.nonzero(x), "nonzero")


def test_one_hot():
    labels = tp.tensor([0, 2, 1], dtype=tp.int64)
    d = labels.to("npu")
    same(tp.one_hot(d, 3), tp.one_hot(labels, 3), "one_hot depth")
    same(tp.one_hot(d), tp.one_hot(labels), "one_hot inferred")


def test_bincount():
    counts = tp.tensor([1, 1, 2, 2, 2], dtype=tp.int64)
    d = counts.to("npu")
    same(tp.bincount(d), tp.bincount(counts), "bincount")
    weights = tp.tensor([0.5, 0.5, 1.0, 1.0, 1.0], dtype=tp.float32)
    close(tp.bincount(d, weights.to("npu")), tp.bincount(counts, weights),
          1e-5, "bincount weights")


def test_bincount_minlength():
    counts = tp.tensor([1, 1], dtype=tp.int64)
    same(tp.bincount(counts.to("npu"), None, 5), tp.bincount(counts, None, 5),
         "bincount minlength")


def test_count_nonzero():
    x = tp.tensor([[0.0, 1.0], [2.0, 0.0]], dtype=tp.float32)
    d = x.to("npu")
    same(tp.count_nonzero(d), tp.count_nonzero(x), "count_nonzero")
    same(tp.count_nonzero(d, 0), tp.count_nonzero(x, 0), "count_nonzero dim")


def test_unique():
    x = tp.tensor([3, 1, 2, 1, 3], dtype=tp.int64)
    d = x.to("npu")
    dv, di, dc = tp.unique(d, return_inverse=True, return_counts=True)
    hv, hi, hc = tp.unique(x, return_inverse=True, return_counts=True)
    same(dv, hv, "unique values")
    same(di, hi, "unique inverse")
    same(dc, hc, "unique counts")


# -- P4: elementwise, logical, shape, selection ------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("op", ["exp2", "frac", "reciprocal"])
def test_more_unary(dtype, tol, op):
    tp.manual_seed(0)
    x = tp.rand(8, 16, dtype=dtype).mul(2).add(0.5)
    d = x.to("npu")
    close(getattr(d, op)(), getattr(x, op)(), tol, op)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_erfinv(dtype, tol):
    tp.manual_seed(0)
    x = tp.rand(8, 16, dtype=dtype).mul(1.5).sub(0.75)  # (-0.75, 0.75)
    d = x.to("npu")
    close(d.erfinv(), x.erfinv(), tol, "erfinv")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_sgn(dtype, tol):
    x = tp.tensor([[-2.0, -0.0, 0.0, 3.0]], dtype=dtype)
    close(x.to("npu").sgn(), x.sgn(), tol, "sgn")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_clamp_scalar(dtype, tol):
    x = rand(4, 8, dtype=dtype)
    d = x.to("npu")
    close(tp.clamp(d, -0.5, 0.5), tp.clamp(x, -0.5, 0.5), tol, "clamp")
    close(tp.clamp_min(d, 0.0), tp.clamp_min(x, 0.0), tol, "clamp_min")
    close(tp.clamp_max(d, 0.0), tp.clamp_max(x, 0.0), tol, "clamp_max")
    close(tp.clamp(d, None, 0.25), tp.clamp(x, None, 0.25), tol, "clamp upper")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_clamp_tensor(dtype, tol):
    x = rand(4, 8, dtype=dtype)
    lo = rand(8, seed=1, dtype=dtype)
    hi = rand(4, 1, seed=2, dtype=dtype).abs()
    d, dlo, dhi = x.to("npu"), lo.to("npu"), hi.to("npu")
    close(tp.clamp_min(d, dlo), tp.clamp_min(x, lo), tol, "clamp_min.Tensor")
    close(tp.clamp_max(d, dhi), tp.clamp_max(x, hi), tol, "clamp_max.Tensor")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 0.0)])
def test_logical_ops(dtype, tol):
    a = rand(4, 8, dtype=dtype)
    b = rand(8, seed=1, dtype=dtype)
    da, db = a.to("npu"), b.to("npu")
    same(tp.logical_and(da, db), tp.logical_and(a, b), "logical_and")
    same(tp.logical_xor(da, db), tp.logical_xor(a, b), "logical_xor")
    same(tp.logical_not(da), tp.logical_not(a), "logical_not")
    mask = a.gt(0)
    same(tp.bitwise_not(mask.to("npu")), tp.bitwise_not(mask), "bitwise_not")


def test_isfinite_isclose():
    x = tp.tensor([1.0, float("inf"), float("nan"), -2.0], dtype=tp.float32)
    same(tp.isfinite(x.to("npu")), tp.isfinite(x), "isfinite")
    a = rand(4, 8, dtype=tp.float32)
    b = a.clone()
    b[0, 0] = b[0, 0] + 0.5
    same(tp.isclose(a.to("npu"), b.to("npu")), tp.isclose(a, b), "isclose")
    same(tp.isclose(a.to("npu"), a.to("npu"), 1e-5, 1e-8, True),
         tp.isclose(a, a, 1e-5, 1e-8, True), "isclose equal_nan")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 0.0)])
def test_flip(dtype, tol):
    x = rand(2, 3, 4, dtype=dtype)
    d = x.to("npu")
    for dims in ([0], [-1], [0, 2], [2, 0], []):
        same(tp.flip(d, dims), tp.flip(x, dims), f"flip{dims}")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 0.0)])
def test_channel_shuffle(dtype, tol):
    x = rand(2, 6, 3, 3, dtype=dtype)
    same(tp.channel_shuffle(x.to("npu"), 3), tp.channel_shuffle(x, 3),
         "channel_shuffle")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 0.0)])
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_stack(dtype, tol, dim):
    parts = [rand(2, 3, seed=i, dtype=dtype) for i in range(4)]
    dparts = [p.to("npu") for p in parts]
    same(tp.stack(dparts, dim), tp.stack(parts, dim), f"stack dim={dim}")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 0.0)])
def test_take(dtype, tol):
    x = rand(5, 6, dtype=dtype)
    for index in ([0, 4, 2], [[0, 1], [7, 29]]):
        idx = tp.tensor(index, dtype=tp.int64)
        same(tp.take(x.to("npu"), idx.to("npu")), tp.take(x, idx), "take")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
def test_dot_inverse(dtype, tol):
    a = rand(16, dtype=dtype)
    b = rand(16, seed=1, dtype=dtype)
    close(tp.dot(a.to("npu"), b.to("npu")), tp.dot(a, b), tol, "dot")

    m = rand(8, 8, seed=2, dtype=dtype)
    dm = m.to("npu")
    close(tp.inverse(dm), tp.inverse(m), tol, "inverse")
    want = tp.eye(8, dtype=dtype)
    close(tp.matmul(dm, tp.inverse(dm)), want, 5 * tol, "inverse identity")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_median(dtype, tol):
    x = rand(4, 7, dtype=dtype)
    d = x.to("npu")
    close(tp.median(d), tp.median(x), tol, "median")
    dv, di = tp.median(d, 1)
    hv, hi = tp.median(x, 1)
    close(dv, hv, tol, "median.dim values")
    same(di, hi, "median.dim indices")
    close(tp.median(d, 0, True), tp.median(x, 0, True), tol, "median keepdim")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4)])
def test_nanmedian(dtype, tol):
    x = rand(4, 7, dtype=dtype)
    x[0, 0] = float("nan")
    x[2, 3] = float("nan")
    d = x.to("npu")
    close(tp.nanmedian(d), tp.nanmedian(x), tol, "nanmedian")
    dv, di = tp.nanmedian(d, 1)
    hv, hi = tp.nanmedian(x, 1)
    close(dv, hv, tol, "nanmedian.dim values")
    same(di, hi, "nanmedian.dim indices")


# -- P5: writing forms -------------------------------------------------------

def _inplace(x, op, *args):
    d = x.to("npu")
    h = x.clone()
    getattr(d, op)(*args)
    getattr(h, op)(*args)
    return d, h


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("op", ["exp_", "log_", "sqrt_", "rsqrt_", "neg_", "abs_",
                                "sin_", "cos_", "tan_", "atan_", "sinh_", "cosh_",
                                "ceil_", "floor_", "round_", "trunc_", "frac_",
                                "exp2_", "reciprocal_", "sgn_", "sigmoid_", "tanh_",
                                "expm1_", "log1p_"])
def test_unary_inplace(dtype, tol, op):
    tp.manual_seed(0)
    x = tp.rand(4, 6, dtype=dtype).mul(1.4).add(0.3)  # (0.3, 1.7)
    d, h = _inplace(x, op)
    close(d, h, tol, op)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_erfinv_inplace(dtype, tol):
    tp.manual_seed(0)
    x = tp.rand(4, 6, dtype=dtype).mul(1.6).sub(0.8)  # (-0.8, 0.8)
    d, h = _inplace(x, "erfinv_")
    close(d, h, tol, "erfinv_")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5)])
def test_unary_inplace_strided(dtype, tol):
    x = rand(4, 6, dtype=dtype)
    d, h = _inplace(x.t(), "exp_")
    close(d, h, tol, "strided exp_")
    assert d.is_contiguous() is False


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("op,args", [("elu_", ()), ("celu_", ()), ("leaky_relu_", ()),
                                     ("mish_", ()), ("selu_", ()), ("relu6_", ()),
                                     ("hardsigmoid_", ()), ("hardswish_", ()),
                                     ("hardtanh_", ())])
def test_activation_inplace(dtype, tol, op, args):
    x = rand(4, 6, dtype=dtype).mul(4).sub(2)
    d, h = _inplace(x, op, *args)
    close(d, h, tol, op)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_activation_inplace_args(dtype, tol):
    x = rand(4, 6, dtype=dtype).mul(4).sub(2)
    for op, args in (("elu_", (1.5, 2.0, 1.2)), ("celu_", (0.7,)),
                     ("leaky_relu_", (0.2,)), ("hardtanh_", (-0.5, 0.5)),
                     ("threshold_", (0.3, -1.0))):
        d, h = _inplace(x, op, *args)
        close(d, h, tol, op)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_clamp_inplace(dtype, tol):
    x = rand(4, 6, dtype=dtype).mul(2).sub(1)
    for op, args in (("clamp_", (-0.5, 0.5)), ("clamp_min_", (0.0,)),
                     ("clamp_max_", (0.25,)), ("clamp_", (None, 0.1))):
        d, h = _inplace(x, op, *args)
        close(d, h, tol, op)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_clamp_inplace_tensor(dtype, tol):
    x = rand(4, 6, dtype=dtype).mul(2).sub(1)
    lo = rand(6, seed=1, dtype=dtype)
    hi = rand(4, 1, seed=2, dtype=dtype).abs()
    d, h = _inplace(x, "clamp_min_", lo)
    close(d, h, tol, "clamp_min_.Tensor")
    d, h = _inplace(x, "clamp_max_", hi)
    close(d, h, tol, "clamp_max_.Tensor")


# -- P6: losses --------------------------------------------------------------

@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_l1_loss(dtype, tol, reduction):
    x = rand(4, 8, dtype=dtype)
    t = rand(4, 8, seed=1, dtype=dtype)
    close(F.l1_loss(x.to("npu"), t.to("npu"), reduction=reduction),
          F.l1_loss(x, t, reduction=reduction), tol, f"l1_loss {reduction}")


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_soft_margin_loss(reduction):
    x = rand(4, 8, dtype=tp.float32)
    t = rand(4, 8, seed=1, dtype=tp.float32).ge(0).to(tp.float32).mul(2).sub(1)
    close(F.soft_margin_loss(x.to("npu"), t.to("npu"), reduction=reduction),
          F.soft_margin_loss(x, t, reduction=reduction), 1e-5,
          f"soft_margin_loss {reduction}")


@pytest.mark.parametrize("log_target", [False, True])
def test_kl_div(log_target):
    x = rand(4, 8, dtype=tp.float32)
    if log_target:
        t = tp.log(tp.rand(4, 8, seed=1, dtype=tp.float32).add(0.1))
    else:
        t = tp.rand(4, 8, seed=1, dtype=tp.float32).add(0.1)
    for reduction in ("none", "mean", "sum"):
        close(F.kl_div(x.to("npu"), t.to("npu"), reduction=reduction,
                       log_target=log_target),
              F.kl_div(x, t, reduction=reduction, log_target=log_target), 1e-5,
              f"kl_div {reduction} log_target={log_target}")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_binary_cross_entropy(dtype, tol, reduction):
    x = rand(4, 8, dtype=dtype).sigmoid()
    t = rand(4, 8, seed=1, dtype=dtype).ge(0).to(dtype)
    close(F.binary_cross_entropy(x.to("npu"), t.to("npu"), reduction=reduction),
          F.binary_cross_entropy(x, t, reduction=reduction), tol,
          f"binary_cross_entropy {reduction}")


def test_binary_cross_entropy_weight():
    x = rand(4, 8, dtype=tp.float32).sigmoid()
    t = rand(4, 8, seed=1, dtype=tp.float32).ge(0).to(tp.float32)
    w = rand(4, 8, seed=2, dtype=tp.float32).abs().add(0.1)
    close(F.binary_cross_entropy(x.to("npu"), t.to("npu"), w.to("npu"),
                                 reduction="mean"),
          F.binary_cross_entropy(x, t, w, reduction="mean"), 1e-5,
          "binary_cross_entropy weight")


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_binary_cross_entropy_with_logits(reduction):
    x = rand(4, 8, dtype=tp.float32).mul(2)
    t = rand(4, 8, seed=1, dtype=tp.float32).ge(0).to(tp.float32)
    close(F.binary_cross_entropy_with_logits(x.to("npu"), t.to("npu"),
                                             reduction=reduction),
          F.binary_cross_entropy_with_logits(x, t, reduction=reduction), 1e-5,
          f"bce_with_logits {reduction}")
    pw = tp.tensor([1.0, 2.0, 0.5, 1.5, 1.0, 0.75, 2.0, 0.5], dtype=tp.float32)
    close(F.binary_cross_entropy_with_logits(x.to("npu"), t.to("npu"),
                                             pos_weight=pw.to("npu"),
                                             reduction=reduction),
          F.binary_cross_entropy_with_logits(x, t, pos_weight=pw,
                                             reduction=reduction), 1e-5,
          f"bce_with_logits pos_weight {reduction}")


def test_binary_cross_entropy_backward():
    x = rand(4, 8, dtype=tp.float32).sigmoid()
    t = rand(4, 8, seed=1, dtype=tp.float32).ge(0).to(tp.float32)
    dn = x.to("npu").requires_grad_(True)
    F.binary_cross_entropy(dn, t.to("npu")).backward()
    hn = x.clone().requires_grad_(True)
    F.binary_cross_entropy(hn, t).backward()
    close(dn.grad, hn.grad, 1e-5, "binary_cross_entropy grad")


def test_mse_loss_backward():
    x = rand(4, 8, dtype=tp.float32)
    t = rand(4, 8, seed=1, dtype=tp.float32)
    for reduction in ("none", "mean", "sum"):
        dn = x.to("npu").requires_grad_(True)
        F.mse_loss(dn, t.to("npu"), reduction=reduction).sum().backward()
        hn = x.clone().requires_grad_(True)
        F.mse_loss(hn, t, reduction=reduction).sum().backward()
        close(dn.grad, hn.grad, 1e-5, f"mse_loss grad {reduction}")


# -- P6b: addressing, copies and in-place layout ------------------------------

@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_logaddexp(dtype, tol):
    a = rand(4, 8, dtype=dtype)
    b = rand(8, seed=1, dtype=dtype)
    close(tp.logaddexp(a.to("npu"), b.to("npu")), tp.logaddexp(a, b), tol, "logaddexp")
    close(tp.logaddexp2(a.to("npu"), b.to("npu")), tp.logaddexp2(a, b), tol,
          "logaddexp2")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_addr(dtype, tol):
    m = rand(4, 6, dtype=dtype)
    v1 = rand(4, seed=1, dtype=dtype)
    v2 = rand(6, seed=2, dtype=dtype)
    dm, d1, d2 = m.to("npu"), v1.to("npu"), v2.to("npu")
    close(tp.addr(dm, d1, d2), tp.addr(m, v1, v2), tol, "addr")
    close(tp.addr(dm, d1, d2, beta=0.5, alpha=2.0),
          tp.addr(m, v1, v2, beta=0.5, alpha=2.0), tol, "addr scaled")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5)])
def test_addr_inplace(dtype, tol):
    m = rand(4, 6, dtype=dtype)
    v1 = rand(4, seed=1, dtype=dtype)
    v2 = rand(6, seed=2, dtype=dtype)
    d = m.to("npu")
    h = m.clone()
    d.addr_(v1.to("npu"), v2.to("npu"), beta=0.5, alpha=2.0)
    h.addr_(v1, v2, beta=0.5, alpha=2.0)
    close(d, h, tol, "addr_")


def test_logical_inplace():
    a = rand(4, 8, dtype=tp.float32).gt(0)
    b = rand(8, seed=1, dtype=tp.float32).gt(-0.5)
    d = a.to("npu")
    h = a.clone()
    d.logical_and_(b.to("npu"))
    h.logical_and_(b)
    same(d, h, "logical_and_")
    d.logical_not_()
    h.logical_not_()
    same(d, h, "logical_not_")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 0.0)])
@pytest.mark.parametrize("diagonal", [0, 1, -2])
def test_tril_triu_inplace(dtype, tol, diagonal):
    x = rand(5, 6, dtype=dtype)
    d = x.to("npu")
    h = x.clone()
    d.tril_(diagonal)
    h.tril_(diagonal)
    same(d, h, f"tril_ {diagonal}")
    d = x.to("npu")
    h = x.clone()
    d.triu_(diagonal)
    h.triu_(diagonal)
    same(d, h, f"triu_ {diagonal}")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 0.0)])
@pytest.mark.parametrize("wrap", [False, True])
def test_fill_diagonal_inplace(dtype, tol, wrap):
    x = rand(4, 5, dtype=dtype)
    d = x.to("npu")
    h = x.clone()
    d.fill_diagonal_(2.5, wrap)
    h.fill_diagonal_(2.5, wrap)
    same(d, h, f"fill_diagonal_ wrap={wrap}")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 0.0)])
def test_index_copy(dtype, tol):
    x = rand(4, 3, dtype=dtype)
    index = tp.tensor([0, 2, 1], dtype=tp.int64)
    source = rand(3, 3, seed=1, dtype=dtype)
    same(tp.index_copy(x.to("npu"), 0, index.to("npu"), source.to("npu")),
         tp.index_copy(x, 0, index, source), "index_copy")

    d = x.to("npu")
    h = x.clone()
    d.index_copy_(0, index.to("npu"), source.to("npu"))
    h.index_copy_(0, index, source)
    same(d, h, "index_copy_")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_vdot(dtype, tol):
    a = rand(32, dtype=dtype)
    b = rand(32, seed=1, dtype=dtype)
    close(tp.vdot(a.to("npu"), b.to("npu")), tp.vdot(a, b), tol, "vdot")


# -- P7: pooled training paths -----------------------------------------------

@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_adaptive_avg_pool3d(dtype, tol):
    x = rand(2, 3, 6, 6, 6, dtype=dtype)
    close(F.adaptive_avg_pool3d(x.to("npu"), (3, 3, 3)),
          F.adaptive_avg_pool3d(x, (3, 3, 3)), tol, "adaptive_avg_pool3d")
    dn = x.to("npu").requires_grad_(True)
    F.adaptive_avg_pool3d(dn, (3, 3, 3)).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.adaptive_avg_pool3d(hn, (3, 3, 3)).sum().backward()
    close(dn.grad, hn.grad, tol, "adaptive_avg_pool3d grad")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_embedding_backward(dtype, tol):
    w = rand(6, 4, dtype=dtype)
    indices = tp.tensor([[0, 2], [5, 2]], dtype=tp.int64)
    dw = w.to("npu").requires_grad_(True)
    F.embedding(indices.to("npu"), dw).sum().backward()
    hw = w.clone().requires_grad_(True)
    F.embedding(indices, hw).sum().backward()
    close(dw.grad, hw.grad, tol, "embedding_dense_backward")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_prelu(dtype, tol):
    x = rand(2, 4, 5, dtype=dtype)
    w = rand(4, seed=1, dtype=dtype)
    close(F.prelu(x.to("npu"), w.to("npu")), F.prelu(x, w), tol, "prelu")
    dn = x.to("npu").requires_grad_(True)
    wn = w.to("npu").requires_grad_(True)
    F.prelu(dn, wn).sum().backward()
    hx = x.clone().requires_grad_(True)
    hw = w.clone().requires_grad_(True)
    F.prelu(hx, hw).sum().backward()
    close(dn.grad, hx.grad, tol, "prelu input grad")
    close(wn.grad, hw.grad, tol, "prelu weight grad")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_glu_backward(dtype, tol):
    x = rand(3, 8, 5, dtype=dtype)
    dn = x.to("npu").requires_grad_(True)
    F.glu(dn, 1).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.glu(hn, 1).sum().backward()
    close(dn.grad, hn.grad, tol, "glu_backward")
    dn = x.to("npu").requires_grad_(True)
    F.glu(dn, -1).sum().backward()
    close(dn.grad, hn.grad, tol, "glu_backward last axis")


@pytest.mark.parametrize("mode,padding_mode,align", [
    ("bilinear", "zeros", False), ("bilinear", "border", True),
    ("nearest", "zeros", False), ("nearest", "border", True)])
def test_grid_sample(mode, padding_mode, align):
    x = rand(2, 3, 8, 8, dtype=tp.float32)
    grid = rand(2, 4, 5, 2, seed=1, dtype=tp.float32).mul(1.6).sub(0.8)
    close(F.grid_sample(x.to("npu"), grid.to("npu"), mode=mode,
                        padding_mode=padding_mode, align_corners=align),
          F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode,
                        align_corners=align), 1e-5,
          f"grid_sample {mode} {padding_mode} align={align}")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_col2im(dtype, tol):
    patches = rand(2, 3 * 3 * 3, 4, dtype=dtype)
    args = ((4, 4), (3, 3), (1, 1), (0, 0), (1, 1))
    close(tp.col2im(patches.to("npu"), *args), tp.col2im(patches, *args), tol, "col2im")
    x = rand(2, 3, 4, 4, dtype=dtype)
    close(tp.col2im(tp.im2col(x.to("npu"), (3, 3), (1, 1), (0, 0), (1, 1)),
                    (4, 4), (3, 3), (1, 1), (0, 0), (1, 1)),
          tp.col2im(tp.im2col(x, (3, 3), (1, 1), (0, 0), (1, 1)),
                    (4, 4), (3, 3), (1, 1), (0, 0), (1, 1)), tol, "col2im round trip")


# -- P8: reductions and the acceptance report --------------------------------

@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_aminmax(dtype, tol):
    x = rand(4, 8, dtype=dtype)
    dmin, dmax = tp.aminmax(x.to("npu"))
    hmin, hmax = tp.aminmax(x)
    close(dmin, hmin, tol, "aminmax min")
    close(dmax, hmax, tol, "aminmax max")


def test_host_fallback_report():
    """The host-call counter finds the operators still short a native kernel."""
    tensorplay_npu.set_host_call_counting(True)
    tensorplay_npu.reset_host_call_counts()
    x = rand(4, 8, dtype=tp.float32)
    x.to("npu").relu().sum().cpu()
    counts = dict(tensorplay_npu.host_call_counts())
    tensorplay_npu.set_host_call_counting(False)
    tensorplay_npu.reset_host_call_counts()
    for native in ("relu", "sum"):
        assert native not in counts, (native, counts)


# -- P9: constants, group normalization and 3-d sampling ---------------------

@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-6), (tp.float16, 1e-3)])
def test_constant_factories(dtype, tol):
    close(tp.zeros(3, 4, dtype=dtype).to("npu"), tp.zeros(3, 4, dtype=dtype), tol, "zeros")
    close(tp.ones(3, 4, dtype=dtype).to("npu"), tp.ones(3, 4, dtype=dtype), tol, "ones")
    close(tp.full((3, 4), 2.5, dtype=dtype).to("npu"),
          tp.full((3, 4), 2.5, dtype=dtype), tol, "full")
    like = rand(2, 3, dtype=dtype)
    close(tp.zeros_like(like.to("npu")), tp.zeros_like(like), tol, "zeros_like")
    close(tp.ones_like(like.to("npu")), tp.ones_like(like), tol, "ones_like")
    close(tp.full_like(like.to("npu"), -1.5), tp.full_like(like, -1.5), tol, "full_like")
    same(tp.ones(2, 5, dtype=dtype).to("npu").shape, tp.Size([2, 5]), "ones shape")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_group_norm(dtype, tol):
    x = rand(2, 6, 4, 5, dtype=dtype)
    w = rand(6, seed=1, dtype=dtype)
    b = rand(6, seed=2, dtype=dtype)
    close(F.group_norm(x.to("npu"), 3, w.to("npu"), b.to("npu"), 1e-5),
          F.group_norm(x, 3, w, b, 1e-5), tol, "group_norm")
    dn = x.to("npu").requires_grad_(True)
    wn = w.to("npu").requires_grad_(True)
    bn = b.to("npu").requires_grad_(True)
    F.group_norm(dn, 3, wn, bn, 1e-5).sum().backward()
    hx = x.clone().requires_grad_(True)
    hw = w.clone().requires_grad_(True)
    hb = b.clone().requires_grad_(True)
    F.group_norm(hx, 3, hw, hb, 1e-5).sum().backward()
    close(dn.grad, hx.grad, tol, "group_norm grad_input")
    close(wn.grad, hw.grad, tol, "group_norm grad_weight")
    close(bn.grad, hb.grad, tol, "group_norm grad_bias")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_group_norm_without_parameters(dtype, tol):
    x = rand(2, 6, 4, 5, dtype=dtype)
    close(F.group_norm(x.to("npu"), 3), F.group_norm(x, 3), tol, "group_norm plain")
    dn = x.to("npu").requires_grad_(True)
    F.group_norm(dn, 3).sum().backward()
    hx = x.clone().requires_grad_(True)
    F.group_norm(hx, 3).sum().backward()
    close(dn.grad, hx.grad, tol, "group_norm plain grad")


@pytest.mark.parametrize("mode,padding_mode,align", [
    ("bilinear", "zeros", False), ("bilinear", "border", True),
    ("nearest", "zeros", False), ("nearest", "border", True)])
def test_grid_sample_3d(mode, padding_mode, align):
    x = rand(2, 3, 4, 5, 6, dtype=tp.float32)
    grid = rand(2, 4, 5, 6, 3, seed=1, dtype=tp.float32).mul(1.6).sub(0.8)
    close(F.grid_sample(x.to("npu"), grid.to("npu"), mode=mode,
                        padding_mode=padding_mode, align_corners=align),
          F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode,
                        align_corners=align), 1e-5,
          f"grid_sample 3d {mode} {padding_mode} align={align}")


def test_grid_sample_backward():
    x = rand(2, 3, 8, 8, dtype=tp.float32)
    grid = rand(2, 4, 5, 2, seed=1, dtype=tp.float32).mul(1.6).sub(0.8)
    dn = x.to("npu").requires_grad_(True)
    gn = grid.to("npu").requires_grad_(True)
    F.grid_sample(dn, gn).sum().backward()
    hx = x.clone().requires_grad_(True)
    hg = grid.clone().requires_grad_(True)
    F.grid_sample(hx, hg).sum().backward()
    close(dn.grad, hx.grad, 1e-5, "grid_sample grad_input")
    close(gn.grad, hg.grad, 1e-5, "grid_sample grad_grid")


# -- P10: writing forms and the remaining scalar arithmetic overloads --------

@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-6), (tp.float16, 1e-3)])
def test_modulo(dtype, tol):
    a = rand(3, 4, dtype=dtype).mul(3).sub(1.5)
    b = rand(3, 4, seed=1, dtype=dtype).mul(2).add(0.5)
    close(tp.fmod(a.to("npu"), b.to("npu")), tp.fmod(a, b), tol, "fmod tensor")
    close(tp.fmod(a.to("npu"), 2.0), tp.fmod(a, 2.0), tol, "fmod scalar")
    close(tp.remainder(a.to("npu"), b.to("npu")), tp.remainder(a, b), tol, "remainder tensor")
    close(tp.remainder(a.to("npu"), 2.0), tp.remainder(a, 2.0), tol, "remainder scalar")
    close(tp.remainder(2.0, a.to("npu")), tp.remainder(2.0, a), tol, "remainder scalar tensor")
    y = a.to("npu").clone()
    y.fmod_(2.0)
    z = a.clone()
    z.fmod_(2.0)
    close(y, z, tol, "fmod_ scalar")
    y = a.to("npu").clone()
    y.remainder_(2.0)
    z = a.clone()
    z.remainder_(2.0)
    close(y, z, tol, "remainder_ scalar")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_power_overloads(dtype, tol):
    a = rand(3, 4, dtype=dtype).mul(0.5).add(0.5)
    b = rand(3, 4, seed=1, dtype=dtype).mul(2).sub(1)
    close(tp.pow(a.to("npu"), b.to("npu")), tp.pow(a, b), tol, "pow tensor tensor")
    close(tp.pow(2.0, a.to("npu")), tp.pow(2.0, a), tol, "pow scalar tensor")
    y = a.to("npu").clone()
    y.pow_(1.5)
    z = a.clone()
    z.pow_(1.5)
    close(y, z, tol, "pow_ scalar")
    y = a.to("npu").clone()
    y.pow_(b.to("npu"))
    z = a.clone()
    z.pow_(b)
    close(y, z, tol, "pow_ tensor")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-6), (tp.float16, 1e-3)])
def test_inplace_scalar_sub(dtype, tol):
    a = rand(3, 4, dtype=dtype)
    y = a.to("npu").clone()
    y.sub_(1.25)
    z = a.clone()
    z.sub_(1.25)
    close(y, z, tol, "sub_ scalar")


def test_comparison_aliases():
    a = rand(3, 4, dtype=tp.float32).mul(2)
    b = rand(3, 4, seed=1, dtype=tp.float32).mul(2)
    for name, call in (
        ("greater", tp.greater), ("less", tp.less),
        ("greater_equal", tp.greater_equal), ("less_equal", tp.less_equal),
        ("not_equal", tp.not_equal),
    ):
        dn = call(a.to("npu"), b.to("npu"))
        hn = call(a, b)
        assert dn.dtype == hn.dtype, (name, dn.dtype, hn.dtype)
        same(dn, hn, name)


def test_boolean_writing_form():
    mask = tp.tensor([True, False, True, False])
    dn = mask.to("npu").clone()
    dn.bitwise_not_()
    hn = mask.clone()
    hn.bitwise_not_()
    same(dn, hn, "bitwise_not_")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-6), (tp.float16, 1e-3)])
def test_scatter_add_writing_form(dtype, tol):
    index = tp.tensor([[0, 1], [2, 0]])
    src = rand(2, 2, dtype=dtype)
    base = rand(3, 3, dtype=dtype)
    dn = base.to("npu").clone()
    dn.scatter_add_(1, index.to("npu"), src.to("npu"))
    hn = base.clone()
    hn.scatter_add_(1, index, src)
    close(dn, hn, tol, "scatter_add_")


# -- P11: batch normalization ------------------------------------------------

@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_batch_norm_eval(dtype, tol):
    x = rand(4, 6, 5, 7, dtype=dtype)
    weight = rand(6, seed=1, dtype=dtype)
    bias = rand(6, seed=2, dtype=dtype)
    mean = rand(6, seed=3, dtype=dtype)
    var = rand(6, seed=4, dtype=dtype).abs().add(1)
    close(F.batch_norm(x.to("npu"), mean.to("npu"), var.to("npu"), weight.to("npu"),
                       bias.to("npu"), False),
          F.batch_norm(x, mean, var, weight, bias, False), tol, "batch_norm eval")
    close(F.batch_norm(x.to("npu"), mean.to("npu"), var.to("npu"), training=False),
          F.batch_norm(x, mean, var, training=False), tol, "batch_norm eval plain")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 4e-3)])
def test_batch_norm_train(dtype, tol):
    x = rand(4, 6, 5, 7, dtype=dtype)
    weight = rand(6, seed=1, dtype=dtype)
    bias = rand(6, seed=2, dtype=dtype)
    mean = rand(6, seed=3, dtype=dtype)
    var = rand(6, seed=4, dtype=dtype).abs().add(1)
    dn, vn = mean.clone().to("npu"), var.clone().to("npu")
    out_n = F.batch_norm(x.to("npu"), dn, vn, weight.to("npu"), bias.to("npu"), True, 0.1)
    dh, vh = mean.clone(), var.clone()
    out_h = F.batch_norm(x, dh, vh, weight, bias, True, 0.1)
    close(out_n, out_h, tol, "batch_norm train")
    close(dn, dh, tol, "running_mean update")
    close(vn, vh, tol, "running_var update")


def test_batch_norm_backward():
    x = rand(4, 6, 5, 7, dtype=tp.float32)
    weight = rand(6, seed=1, dtype=tp.float32)
    bias = rand(6, seed=2, dtype=tp.float32)
    mean = rand(6, seed=3, dtype=tp.float32)
    var = rand(6, seed=4, dtype=tp.float32).abs().add(1)
    dn = x.to("npu").requires_grad_(True)
    wn = weight.to("npu").requires_grad_(True)
    bn = bias.to("npu").requires_grad_(True)
    F.batch_norm(dn, mean.to("npu"), var.to("npu"), wn, bn, True).sum().backward()
    hx = x.clone().requires_grad_(True)
    hw = weight.clone().requires_grad_(True)
    hb = bias.clone().requires_grad_(True)
    F.batch_norm(hx, mean.clone(), var.clone(), hw, hb, True).sum().backward()
    close(dn.grad, hx.grad, 1e-5, "batch_norm grad_input")
    close(wn.grad, hw.grad, 1e-5, "batch_norm grad_weight")
    close(bn.grad, hb.grad, 1e-5, "batch_norm grad_bias")


# -- P12: one- and three-dimensional upsampling -------------------------------

def test_upsample_nearest1d():
    x = rand(2, 3, 8, dtype=tp.float32)
    close(F.interpolate(x.to("npu"), scale_factor=2, mode="nearest"),
          F.interpolate(x, scale_factor=2, mode="nearest"), 1e-5,
          "upsample_nearest1d")
    dn = x.to("npu").requires_grad_(True)
    F.interpolate(dn, scale_factor=2, mode="nearest").sum().backward()
    hn = x.clone().requires_grad_(True)
    F.interpolate(hn, scale_factor=2, mode="nearest").sum().backward()
    close(dn.grad, hn.grad, 1e-5, "upsample_nearest1d grad")


@pytest.mark.parametrize("scale_factor", [2, 1.5])
def test_upsample_nearest_exact1d(scale_factor):
    x = rand(2, 3, 8, dtype=tp.float32)
    close(F.interpolate(x.to("npu"), scale_factor=scale_factor, mode="nearest-exact"),
          F.interpolate(x, scale_factor=scale_factor, mode="nearest-exact"), 1e-5,
          "upsample_nearest_exact1d")


def test_upsample_linear1d():
    x = rand(2, 3, 8, dtype=tp.float32)
    close(F.interpolate(x.to("npu"), scale_factor=2, mode="linear",
                        align_corners=False),
          F.interpolate(x, scale_factor=2, mode="linear", align_corners=False),
          1e-5, "upsample_linear1d")
    dn = x.to("npu").requires_grad_(True)
    F.interpolate(dn, scale_factor=2, mode="linear",
                  align_corners=False).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.interpolate(hn, scale_factor=2, mode="linear",
                  align_corners=False).sum().backward()
    close(dn.grad, hn.grad, 1e-5, "upsample_linear1d grad")


def test_upsample_nearest3d():
    x = rand(2, 3, 4, 4, 4, dtype=tp.float32)
    close(F.interpolate(x.to("npu"), scale_factor=2, mode="nearest"),
          F.interpolate(x, scale_factor=2, mode="nearest"), 1e-5,
          "upsample_nearest3d")
    dn = x.to("npu").requires_grad_(True)
    F.interpolate(dn, scale_factor=2, mode="nearest").sum().backward()
    hn = x.clone().requires_grad_(True)
    F.interpolate(hn, scale_factor=2, mode="nearest").sum().backward()
    close(dn.grad, hn.grad, 1e-5, "upsample_nearest3d grad")


def test_upsample_nearest_exact3d():
    x = rand(2, 3, 4, 4, 4, dtype=tp.float32)
    close(F.interpolate(x.to("npu"), scale_factor=2, mode="nearest-exact"),
          F.interpolate(x, scale_factor=2, mode="nearest-exact"), 1e-5,
          "upsample_nearest_exact3d")
    dn = x.to("npu").requires_grad_(True)
    F.interpolate(dn, scale_factor=2, mode="nearest-exact").sum().backward()
    hn = x.clone().requires_grad_(True)
    F.interpolate(hn, scale_factor=2, mode="nearest-exact").sum().backward()
    close(dn.grad, hn.grad, 1e-5, "upsample_nearest_exact3d grad")


def test_upsample_trilinear3d():
    x = rand(2, 3, 4, 4, 4, dtype=tp.float32)
    close(F.interpolate(x.to("npu"), scale_factor=2, mode="trilinear",
                        align_corners=False),
          F.interpolate(x, scale_factor=2, mode="trilinear",
                        align_corners=False), 1e-5, "upsample_trilinear3d")
    dn = x.to("npu").requires_grad_(True)
    F.interpolate(dn, scale_factor=2, mode="trilinear",
                  align_corners=False).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.interpolate(hn, scale_factor=2, mode="trilinear",
                  align_corners=False).sum().backward()
    close(dn.grad, hn.grad, 1e-5, "upsample_trilinear3d grad")


def test_upsample_bicubic2d():
    x = rand(2, 3, 4, 4, dtype=tp.float32)
    close(F.interpolate(x.to("npu"), scale_factor=2, mode="bicubic",
                        align_corners=False),
          F.interpolate(x, scale_factor=2, mode="bicubic",
                        align_corners=False), 1e-5, "upsample_bicubic2d")
    dn = x.to("npu").requires_grad_(True)
    F.interpolate(dn, scale_factor=2, mode="bicubic",
                  align_corners=False).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.interpolate(hn, scale_factor=2, mode="bicubic",
                  align_corners=False).sum().backward()
    close(dn.grad, hn.grad, 1e-5, "upsample_bicubic2d grad")


# -- P13: three-dimensional pooling -------------------------------------------

def test_avg_pool3d():
    x = rand(2, 3, 8, 8, 8, dtype=tp.float32)
    close(F.avg_pool3d(x.to("npu"), (2, 2, 2), (2, 2, 2)),
          F.avg_pool3d(x, (2, 2, 2), (2, 2, 2)), 1e-5, "avg_pool3d")
    close(F.avg_pool3d(x.to("npu"), (3, 3, 3), (2, 2, 2), (1, 1, 1),
                       ceil_mode=True),
          F.avg_pool3d(x, (3, 3, 3), (2, 2, 2), (1, 1, 1), ceil_mode=True),
          1e-5, "avg_pool3d ceil")
    dn = x.to("npu").requires_grad_(True)
    F.avg_pool3d(dn, (2, 2, 2), (2, 2, 2)).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.avg_pool3d(hn, (2, 2, 2), (2, 2, 2)).sum().backward()
    close(dn.grad, hn.grad, 1e-5, "avg_pool3d grad")


def test_max_pool3d():
    x = rand(2, 3, 8, 8, 8, dtype=tp.float32)
    close(F.max_pool3d(x.to("npu"), (2, 2, 2), (2, 2, 2)),
          F.max_pool3d(x, (2, 2, 2), (2, 2, 2)), 1e-5, "max_pool3d")
    close(F.max_pool3d(x.to("npu"), (3, 3, 3), (2, 2, 2), (1, 1, 1),
                       ceil_mode=True),
          F.max_pool3d(x, (3, 3, 3), (2, 2, 2), (1, 1, 1), ceil_mode=True),
          1e-5, "max_pool3d ceil")
    dn = x.to("npu").requires_grad_(True)
    F.max_pool3d(dn, (2, 2, 2), (2, 2, 2)).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.max_pool3d(hn, (2, 2, 2), (2, 2, 2)).sum().backward()
    close(dn.grad, hn.grad, 1e-5, "max_pool3d grad")


def test_max_pool3d_with_indices():
    x = rand(2, 3, 8, 8, 8, dtype=tp.float32)
    vn, in_ = F.max_pool3d_with_indices(x.to("npu"), (2, 2, 2), (2, 2, 2))
    vh, ih = F.max_pool3d_with_indices(x, (2, 2, 2), (2, 2, 2))
    close(vn, vh, 1e-5, "max_pool3d_with_indices")
    assert tuple(in_.shape) == tuple(ih.shape), (in_.shape, ih.shape)
    dn = x.to("npu").requires_grad_(True)
    F.max_pool3d_with_indices(dn, (2, 2, 2), (2, 2, 2))[0].sum().backward()
    hn = x.clone().requires_grad_(True)
    F.max_pool3d_with_indices(hn, (2, 2, 2), (2, 2, 2))[0].sum().backward()
    close(dn.grad, hn.grad, 1e-5, "max_pool3d_with_indices grad")


# -- P14: norms, distances and special-value rewriting ------------------------

@pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
def test_norm(p):
    x = rand(4, 6, dtype=tp.float32)
    close(tp.norm(x.to("npu"), p), tp.norm(x, p), 1e-5, f"norm p={p}")
    close(tp.norm(x.to("npu"), p, [1], True), tp.norm(x, p, [1], True), 1e-5,
          f"norm dim keep p={p}")
    close(tp.norm(x.to("npu"), p, [0, 1], False), tp.norm(x, p, [0, 1], False),
          1e-5, f"norm all dims p={p}")


def test_linalg_vector_norm():
    x = rand(4, 6, dtype=tp.float32)
    close(tp.linalg.vector_norm(x.to("npu")), tp.linalg.vector_norm(x), 1e-5,
          "vector_norm")
    close(tp.linalg.vector_norm(x.to("npu"), 1.0, [0], True),
          tp.linalg.vector_norm(x, 1.0, [0], True), 1e-5, "vector_norm dim")
    close(tp.linalg_vector_norm(x.to("npu"), 2.0, None, False, dtype=tp.float64),
          tp.linalg_vector_norm(x, 2.0, None, False, dtype=tp.float64), 1e-5,
          "vector_norm accumulation type")


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
def test_dist(p):
    a = rand(4, 6, dtype=tp.float32)
    b = rand(4, 6, seed=1, dtype=tp.float32)
    close(tp.dist(a.to("npu"), b.to("npu"), p), tp.dist(a, b, p), 1e-5,
          f"dist p={p}")


def test_nan_to_num():
    x = tp.tensor([float("nan"), float("inf"), float("-inf"), 1.5, -2.0])
    close(tp.nan_to_num(x.to("npu")), tp.nan_to_num(x), 1e-5, "nan_to_num")
    close(tp.nan_to_num(x.to("npu"), 1.5, 20.0, -20.0),
          tp.nan_to_num(x, 1.5, 20.0, -20.0), 1e-5, "nan_to_num explicit")
    d = x.clone().to("npu")
    d.nan_to_num_()
    h = x.clone()
    h.nan_to_num_()
    close(d, h, 1e-5, "nan_to_num_")


def test_kthvalue():
    x = rand(4, 6, dtype=tp.float32)
    vn, inn = tp.kthvalue(x.to("npu"), 3, 1)
    vh, ih = tp.kthvalue(x, 3, 1)
    close(vn, vh, 1e-5, "kthvalue values")
    same(inn, ih, "kthvalue indices")
    vn, inn = tp.kthvalue(x.to("npu"), 2, 0, True)
    vh, ih = tp.kthvalue(x, 2, 0, True)
    close(vn, vh, 1e-5, "kthvalue keepdim values")
    same(inn, ih, "kthvalue keepdim indices")


# -- P15: matrix-vector products and batched products with an addend ----------

def test_mv():
    m = rand(5, 4, dtype=tp.float32)
    v = rand(4, seed=1, dtype=tp.float32)
    close(tp.mv(m.to("npu"), v.to("npu")), tp.mv(m, v), 1e-5, "mv")
    close(tp.mv(m.to("npu"), v.to("npu")).to(tp.float16),
          tp.mv(m, v).to(tp.float16), 4e-3, "mv half result")


def test_addmv():
    m = rand(5, 4, dtype=tp.float32)
    v = rand(4, seed=1, dtype=tp.float32)
    row = rand(5, seed=2, dtype=tp.float32)
    close(tp.addmv(row.to("npu"), m.to("npu"), v.to("npu")),
          tp.addmv(row, m, v), 1e-5, "addmv row addend")
    close(tp.addmv(tp.tensor(2.0).to("npu"), m.to("npu"), v.to("npu"), beta=0.5, alpha=2.0),
          tp.addmv(tp.tensor(2.0), m, v, beta=0.5, alpha=2.0), 1e-5,
          "addmv scalar addend")
    dn = row.clone().to("npu")
    dn.addmv_(m.to("npu"), v.to("npu"))
    hn = row.clone()
    hn.addmv_(m, v)
    close(dn, hn, 1e-5, "addmv_")


def test_addbmm_baddbmm():
    b1 = rand(3, 5, 4, dtype=tp.float32)
    b2 = rand(3, 4, 6, seed=1, dtype=tp.float32)
    small = rand(5, 6, seed=2, dtype=tp.float32)
    full = rand(3, 5, 6, seed=3, dtype=tp.float32)
    close(tp.addbmm(small.to("npu"), b1.to("npu"), b2.to("npu")),
          tp.addbmm(small, b1, b2), 1e-5, "addbmm broadcast addend")
    close(tp.addbmm(tp.tensor(1.5).to("npu"), b1.to("npu"), b2.to("npu"), beta=0.5,
                    alpha=2.0),
          tp.addbmm(tp.tensor(1.5), b1, b2, beta=0.5, alpha=2.0), 1e-5,
          "addbmm scalar addend")
    close(tp.baddbmm(full.to("npu"), b1.to("npu"), b2.to("npu")),
          tp.baddbmm(full, b1, b2), 1e-5, "baddbmm")
    dn = full.clone().to("npu")
    dn.baddbmm_(b1.to("npu"), b2.to("npu"))
    hn = full.clone()
    hn.baddbmm_(b1, b2)
    close(dn, hn, 1e-5, "baddbmm_")
    dm = small.clone().to("npu")
    dm.addbmm_(b1.to("npu"), b2.to("npu"))
    hm = small.clone()
    hm.addbmm_(b1, b2)
    close(dm, hm, 1e-5, "addbmm_")


# -- P16: bitwise products and shifts -----------------------------------------

def _int_pair():
    a = (rand(4, 6) * 10).to(tp.int32)
    b = (rand(4, 6, seed=1) * 10).to(tp.int32)
    return a, b


def test_bitwise_binary():
    a, b = _int_pair()
    for name in ("bitwise_and", "bitwise_or", "bitwise_xor"):
        fn = getattr(tp, name)
        same(fn(a.to("npu"), b.to("npu")), fn(a, b), name)
        same(fn(a.to("npu"), 3), fn(a, 3), name + " scalar")
        same(fn(3, b.to("npu")), fn(3, b), name + " scalar first")
    same(tp.bitwise_and(a.to("npu"), b[:1].to("npu")),
         tp.bitwise_and(a, b[:1]), "bitwise_and broadcast")
    boo = tp.tensor([[True, False, True], [False, True, False]])
    same(tp.bitwise_and(boo.to("npu"), boo.to("npu")),
         tp.bitwise_and(boo, boo), "bitwise_and bool")


def test_bitwise_writing():
    a, b = _int_pair()
    dn = a.clone().to("npu")
    dn.bitwise_and_(b.to("npu"))
    hn = a.clone()
    hn.bitwise_and_(b)
    same(dn, hn, "bitwise_and_")
    dn = a.clone().to("npu")
    dn.bitwise_or_(3)
    hn = a.clone()
    hn.bitwise_or_(3)
    same(dn, hn, "bitwise_or_")
    dn = a.clone().to("npu")
    dn.bitwise_xor_(b.to("npu"))
    hn = a.clone()
    hn.bitwise_xor_(b)
    same(dn, hn, "bitwise_xor_")


def test_bitwise_shifts():
    a, b = _int_pair()
    same(tp.bitwise_left_shift(a.to("npu"), b.to("npu")),
         tp.bitwise_left_shift(a, b), "left_shift tensor")
    same(tp.bitwise_right_shift(a.to("npu"), 2),
         tp.bitwise_right_shift(a, 2), "right_shift scalar")
    dn = a.clone().to("npu")
    dn.bitwise_left_shift_(2)
    hn = a.clone()
    hn.bitwise_left_shift_(2)
    same(dn, hn, "left_shift_")
    dn = a.clone().to("npu")
    dn.bitwise_right_shift_(b.to("npu"))
    hn = a.clone()
    hn.bitwise_right_shift_(b)
    same(dn, hn, "right_shift_ tensor")


def test_bitwise_operator_spellings():
    a, b = _int_pair()
    an, bn = a.to("npu"), b.to("npu")
    same(an << 2, a << 2, "__lshift__.Scalar")
    same(an >> bn, a >> b, "__rshift__.Tensor")
    same(an & bn, a & b, "__and__")
    same(an | 5, a | 5, "__or__ scalar")
    same(an ^ bn, a ^ b, "__xor__")
    dn = an.clone()
    dn <<= 3
    hn = a.clone()
    hn <<= 3
    same(dn, hn, "__ilshift__")
    dn = an.clone()
    dn >>= bn
    hn = a.clone()
    hn >>= b
    same(dn, hn, "__irshift__ tensor")
    dn = an.clone()
    dn &= bn
    hn = a.clone()
    hn &= b
    same(dn, hn, "__iand__")
    dn = an.clone()
    dn |= 7
    hn = a.clone()
    hn |= 7
    same(dn, hn, "__ior__")
    dn = an.clone()
    dn ^= bn
    hn = a.clone()
    hn ^= b
    same(dn, hn, "__ixor__")


# -- P17: logit, not-a-number aware folds, nan-skipping sums, cross products --

def test_logit():
    x = rand(4, 5, dtype=tp.float32)
    close(tp.logit(x.to("npu")), tp.logit(x), 1e-5, "logit")
    close(tp.logit(x.to("npu"), 1e-6), tp.logit(x, 1e-6), 1e-5, "logit eps")
    dx = rand(4, 5, seed=1, dtype=tp.float32)
    close(tp.logit_backward(dx.to("npu"), x.to("npu")),
          tp.logit_backward(dx, x), 1e-5, "logit_backward")


def test_fmax_fmin():
    a = rand(4, 6, dtype=tp.float32)
    b = rand(4, 6, seed=1, dtype=tp.float32)
    a[0, 0] = float("nan")
    b[1, 1] = float("nan")
    close(tp.fmax(a.to("npu"), b.to("npu")), tp.fmax(a, b), 1e-5, "fmax")
    close(tp.fmin(a.to("npu"), b.to("npu")), tp.fmin(a, b), 1e-5, "fmin")


def test_nansum():
    x = rand(4, 6, dtype=tp.float32)
    x[1, 2] = float("nan")
    x[3, 0] = float("nan")
    close(tp.nansum(x.to("npu")), tp.nansum(x), 1e-5, "nansum all")
    close(tp.nansum(x.to("npu"), dim=1), tp.nansum(x, dim=1), 1e-5,
          "nansum dim")
    close(tp.nansum(x.to("npu"), dim=(0, 1), keepdim=True),
          tp.nansum(x, dim=(0, 1), keepdim=True), 1e-5, "nansum dims keepdim")


def test_linalg_cross():
    a = rand(2, 3, dtype=tp.float32)
    b = rand(2, 3, seed=1, dtype=tp.float32)
    close(tp.linalg.cross(a.to("npu"), b.to("npu")),
          tp.linalg.cross(a, b), 1e-5, "linalg.cross")
    x = rand(2, 1, 3, dtype=tp.float32)
    y = rand(1, 4, 3, seed=1, dtype=tp.float32)
    close(tp.linalg_cross(x.to("npu"), y.to("npu"), dim=2),
          tp.linalg_cross(x, y, dim=2), 1e-5, "linalg_cross broadcast")


# -- P18: three-dimensional convolution and pairwise distances ----------------

def test_conv3d(dtype, tol):
    x = rand(2, 3, 6, 7, 8, dtype=dtype)
    w = rand(4, 3, 3, 3, 3, seed=1, dtype=dtype)
    b = rand(4, seed=2, dtype=dtype)
    got = F.conv3d(x.to("npu"), w.to("npu"), b.to("npu"), stride=2, padding=1)
    want = F.conv3d(x, w, b, stride=2, padding=1)
    close(got, want, tol, "conv3d")

    got = F.conv3d(x.to("npu"), w.to("npu"), None, dilation=2)
    want = F.conv3d(x, w, None, dilation=2)
    close(got, want, tol, "conv3d dilation")


def test_pdist():
    x = rand(8, 5, dtype=tp.float32)
    for p in (1.0, 2.0, 3.0, float("inf")):
        close(tp.pdist(x.to("npu"), p), tp.pdist(x, p), 1e-4, "pdist p=%s" % p)
    close(tp.pdist(x[:1].to("npu"), 2), tp.pdist(x[:1], 2), 1e-4, "pdist single row")


# -- P19: replication and reflection padding ----------------------------------

def _pad_round(mode, sizes, pad):
    x = rand(*sizes, dtype=tp.float32)
    dn = x.to("npu").requires_grad_(True)
    F.pad(dn, pad, mode=mode).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.pad(hn, pad, mode=mode).sum().backward()
    close(dn.grad, hn.grad, 1e-5, mode + " backward")


def test_pad_replicate():
    x = rand(2, 3, 7, dtype=tp.float32)
    close(F.pad(x.to("npu"), (2, 2), mode="replicate"),
          F.pad(x, (2, 2), mode="replicate"), 1e-5, "replicate pad1d")
    close(F.pad(x.to("npu"), (2, 2), mode="replicate"), F.pad(x, (2, 2), mode="replicate"),
          1e-5, "replicate pad1d again")
    _pad_round("replicate", (2, 3, 8, 9), (1, 2, 2, 1))
    _pad_round("replicate", (2, 3, 5, 6, 7), (1, 1, 1, 1, 1, 1))


def test_pad_reflect():
    x = rand(2, 3, 7, dtype=tp.float32)
    close(F.pad(x.to("npu"), (2, 2), mode="reflect"),
          F.pad(x, (2, 2), mode="reflect"), 1e-5, "reflect pad1d")
    _pad_round("reflect", (2, 3, 8, 9), (1, 2, 2, 1))
    _pad_round("reflect", (2, 3, 6, 7, 8), (1, 1, 1, 1, 1, 1))


# -- P20: adaptive average pooling in 3-D and circular padding ---------------

def test_adaptive_avg_pool3d():
    x = rand(2, 3, 6, 7, 8, dtype=tp.float32)
    close(F.adaptive_avg_pool3d(x.to("npu"), (3, 3, 4)),
          F.adaptive_avg_pool3d(x, (3, 3, 4)), 1e-4, "adaptive_avg_pool3d")
    dn = x.to("npu").requires_grad_(True)
    F.adaptive_avg_pool3d(dn, (2, 2, 2)).sum().backward()
    hn = x.clone().requires_grad_(True)
    F.adaptive_avg_pool3d(hn, (2, 2, 2)).sum().backward()
    close(dn.grad, hn.grad, 1e-4, "adaptive_avg_pool3d backward")


def test_circular_pad():
    x = rand(2, 3, 6, 7, dtype=tp.float32)
    close(F.pad(x.to("npu"), (1, 2, 2, 1), mode="circular"),
          F.pad(x, (1, 2, 2, 1), mode="circular"), 1e-5, "circular pad2d")
    x3 = rand(2, 3, 5, 6, 7, dtype=tp.float32)
    close(F.pad(x3.to("npu"), (1, 1, 1, 1, 1, 1), mode="circular"),
          F.pad(x3, (1, 1, 1, 1, 1, 1), mode="circular"), 1e-5, "circular pad3d")
    dn = x.to("npu").requires_grad_(True)
    F.pad(dn, (1, 1, 1, 1), mode="circular").sum().backward()
    hn = x.clone().requires_grad_(True)
    F.pad(hn, (1, 1, 1, 1), mode="circular").sum().backward()
    close(dn.grad, hn.grad, 1e-5, "circular pad backward")


# -- P21: masked fill with a constant and with a tensor value -----------------

def test_masked_fill_value_forms():
    x = rand(4, 6, dtype=tp.float32)
    mask = x > 0
    dn = x.to("npu")
    hn = x.clone()
    close(tp.masked_fill(dn, mask.to("npu"), -1.5), tp.masked_fill(hn, mask, -1.5),
          1e-5, "masked_fill.Scalar")
    close(tp.masked_fill(dn, mask.to("npu"), tp.tensor(2.5).to("npu")),
          tp.masked_fill(hn, mask, tp.tensor(2.5)), 1e-5, "masked_fill.Tensor")
    dn2 = x.to("npu")
    dn2.masked_fill_(mask.to("npu"), -1.5)
    hn2 = x.clone()
    hn2.masked_fill_(mask, -1.5)
    close(dn2, hn2, 1e-5, "masked_fill_.Scalar")
    dn3 = x.to("npu")
    dn3.masked_fill_(mask.to("npu"), tp.tensor(2.5).to("npu"))
    hn3 = x.clone()
    hn3.masked_fill_(mask, tp.tensor(2.5))
    close(dn3, hn3, 1e-5, "masked_fill_.Tensor")


# -- P22: the plain layer-norm spelling ---------------------------------------

def test_layer_norm_spelling():
    x = rand(4, 5, 6, dtype=tp.float32)
    w = rand(6, seed=1, dtype=tp.float32)
    b = rand(6, seed=2, dtype=tp.float32)
    close(tp.layer_norm(x.to("npu"), [6], w.to("npu"), b.to("npu")),
          tp.layer_norm(x, [6], w, b), 1e-5, "layer_norm weighted")
    close(tp.layer_norm(x.to("npu"), [5, 6], None, None, 1e-3),
          tp.layer_norm(x, [5, 6], None, None, 1e-3), 1e-5, "layer_norm plain")


# -- P23: max unpooling --------------------------------------------------------

def test_max_unpool():
    x = rand(2, 3, 8, 8, dtype=tp.float32)
    v, idx = F.max_pool2d(x, 2, return_indices=True)
    dv, didx = F.max_pool2d(x.to("npu"), 2, return_indices=True)
    close(F.max_unpool2d(dv, didx, 2), F.max_unpool2d(v, idx, 2), 1e-5,
          "max_unpool2d")
    close(F.max_unpool2d(dv, didx, 2, output_size=(9, 9)),
          F.max_unpool2d(v, idx, 2, output_size=(9, 9)), 1e-5,
          "max_unpool2d output size")

    y = rand(2, 3, 4, 4, 4, dtype=tp.float32)
    v3, idx3 = F.max_pool3d(y, 2, return_indices=True)
    dv3, didx3 = F.max_pool3d(y.to("npu"), 2, return_indices=True)
    close(F.max_unpool3d(dv3, didx3, 2), F.max_unpool3d(v3, idx3, 2), 1e-5,
          "max_unpool3d")


# -- P24: pooling in one dimension --------------------------------------------

def test_pool1d():
    x = rand(2, 3, 33, dtype=tp.float32)
    close(F.avg_pool1d(x.to("npu"), 3, 2, 1), F.avg_pool1d(x, 3, 2, 1), 1e-5,
          "avg_pool1d")
    close(F.avg_pool1d(x.to("npu"), 4, ceil_mode=True),
          F.avg_pool1d(x, 4, ceil_mode=True), 1e-5, "avg_pool1d ceil")
    close(F.max_pool1d(x.to("npu"), 3, 2, 1), F.max_pool1d(x, 3, 2, 1), 1e-5,
          "max_pool1d")
    dv, didx = F.max_pool1d(x.to("npu"), 3, 2, 1, return_indices=True)
    hv, hidx = F.max_pool1d(x, 3, 2, 1, return_indices=True)
    close(dv, hv, 1e-5, "max_pool1d values")
    same(didx, hidx, "max_pool1d indices")
    close(F.max_pool1d(x.to("npu"), 2, dilation=2), F.max_pool1d(x, 2, dilation=2),
          1e-5, "max_pool1d dilation")


# -- P25: the general linalg norm ---------------------------------------------

def test_linalg_norm():
    x = rand(4, 5, dtype=tp.float32)
    close(tp.linalg.norm(x.to("npu")), tp.linalg.norm(x), 1e-4, "linalg.norm")
    close(tp.linalg.norm(x.to("npu"), dim=1), tp.linalg.norm(x, dim=1), 1e-4,
          "linalg.norm dim")
    close(tp.linalg.norm(x.to("npu"), ord=1, dim=0),
          tp.linalg.norm(x, ord=1, dim=0), 1e-4, "linalg.norm ord dim")
    close(tp.linalg.norm(x.to("npu"), dim=1, keepdim=True),
          tp.linalg.norm(x, dim=1, keepdim=True), 1e-4, "linalg.norm keepdim")
    close(tp.linalg.norm(x.to("npu"), ord="fro"), tp.linalg.norm(x, ord="fro"),
          1e-4, "linalg.norm fro")
    y = rand(3, 4, 5, seed=1, dtype=tp.float32)
    close(tp.linalg.norm(y.to("npu"), ord="fro", dim=(1, 2)),
          tp.linalg.norm(y, ord="fro", dim=(1, 2)), 1e-4, "linalg.norm fro dims")
    v = rand(9, seed=2, dtype=tp.float32)
    close(tp.linalg.norm(v.to("npu"), ord=1), tp.linalg.norm(v, ord=1), 1e-4,
          "linalg.norm vector ord")


# -- P26: the writing scatter forms --------------------------------------------

def test_scatter_writing():
    base = rand(3, 4, dtype=tp.float32)
    index = tp.tensor([[0, 1, 2, 0]], dtype=tp.int64)
    src = rand(1, 4, seed=1, dtype=tp.float32)
    dn = base.to("npu")
    dn.scatter_(1, index.to("npu"), src.to("npu"))
    hn = base.clone()
    hn.scatter_(1, index, src)
    close(dn, hn, 1e-5, "scatter_.src")
    dn = base.to("npu")
    dn.scatter_(1, index.to("npu"), 1.5)
    hn = base.clone()
    hn.scatter_(1, index, 1.5)
    close(dn, hn, 1e-5, "scatter_.value")
    ones = tp.ones(1, 4, dtype=tp.float32)
    dn = base.to("npu")
    dn.scatter_reduce_(1, index.to("npu"), ones.to("npu"), "sum")
    hn = base.clone()
    hn.scatter_reduce_(1, index, ones, "sum")
    close(dn, hn, 1e-5, "scatter_reduce_.two sum")
    dn = base.to("npu") + 1.0
    dn.scatter_reduce_(0, tp.tensor([[0, 1, 2, 0]], dtype=tp.int64).to("npu"),
                       ones.to("npu"), "prod")
    hn = base + 1.0
    hn.scatter_reduce_(0, tp.tensor([[0, 1, 2, 0]], dtype=tp.int64), ones, "prod")
    close(dn, hn, 1e-5, "scatter_reduce_.two prod")


# -- P27: the foreach operator family -----------------------------------------

def _foreach_equal(dev, host, name):
    assert len(dev) == len(host), name
    for d, h in zip(dev, host):
        close(d, h, 1e-5, name)


def test_foreach_arithmetic():
    a = [rand(4, 6, seed=i, dtype=tp.float32) for i in range(3)]
    b = [rand(4, 6, seed=10 + i, dtype=tp.float32) for i in range(3)]
    an, bn = [x.to("npu") for x in a], [x.to("npu") for x in b]
    _foreach_equal(tp._foreach_add(an, 2.0), tp._foreach_add(a, 2.0), "foreach add scalar")
    _foreach_equal(tp._foreach_add(an, bn, alpha=0.5), tp._foreach_add(a, b, alpha=0.5),
                   "foreach add list")
    _foreach_equal(tp._foreach_sub(an, bn), tp._foreach_sub(a, b), "foreach sub list")
    _foreach_equal(tp._foreach_mul(an, 1.5), tp._foreach_mul(a, 1.5), "foreach mul scalar")
    _foreach_equal(tp._foreach_mul(an, bn), tp._foreach_mul(a, b), "foreach mul list")
    _foreach_equal(tp._foreach_div(an, bn), tp._foreach_div(a, b), "foreach div list")
    _foreach_equal(tp._foreach_addcmul(an, bn, an, 2.0),
                   tp._foreach_addcmul(a, b, a, 2.0), "foreach addcmul")
    _foreach_equal(tp._foreach_addcdiv(an, bn, an, 2.0),
                   tp._foreach_addcdiv(a, b, a, 2.0), "foreach addcdiv")

    dn, hn = [x.clone().to("npu") for x in a], [x.clone() for x in a]
    tp._foreach_add_(dn, bn, alpha=0.5)
    tp._foreach_add_(hn, b, alpha=0.5)
    _foreach_equal(dn, hn, "foreach add_ list")
    dn, hn = [x.clone().to("npu") for x in a], [x.clone() for x in a]
    tp._foreach_mul_(dn, 3.0)
    tp._foreach_mul_(hn, 3.0)
    _foreach_equal(dn, hn, "foreach mul_ scalar")
    dn, hn = [x.clone().to("npu") for x in a], [x.clone() for x in a]
    tp._foreach_zero_(dn)
    tp._foreach_zero_(hn)
    _foreach_equal(dn, hn, "foreach zero_")


def test_foreach_unary_and_extremes():
    a = [rand(4, 6, seed=i, dtype=tp.float32) for i in range(3)]
    b = [rand(4, 6, seed=10 + i, dtype=tp.float32) for i in range(3)]
    an, bn = [x.to("npu") for x in a], [x.to("npu") for x in b]
    _foreach_equal(tp._foreach_sqrt([x * x for x in an]),
                   tp._foreach_sqrt([x * x for x in a]), "foreach sqrt")
    _foreach_equal(tp._foreach_neg(an), tp._foreach_neg(a), "foreach neg")
    _foreach_equal(tp._foreach_maximum(an, 0.0), tp._foreach_maximum(a, 0.0),
                   "foreach maximum scalar")
    _foreach_equal(tp._foreach_maximum(an, bn), tp._foreach_maximum(a, b),
                   "foreach maximum list")
    _foreach_equal(tp._foreach_minimum(an, bn), tp._foreach_minimum(a, b),
                   "foreach minimum list")
    _foreach_equal(tp._foreach_pow(an, 2.0), tp._foreach_pow(a, 2.0), "foreach pow scalar")
    dn = [(x * x).to("npu") for x in a]
    hn = [x * x for x in a]
    tp._foreach_sqrt_(dn)
    tp._foreach_sqrt_(hn)
    _foreach_equal(dn, hn, "foreach sqrt_")
    dn = [x.clone().to("npu") for x in a]
    hn = [x.clone() for x in a]
    tp._foreach_neg_(dn)
    tp._foreach_neg_(hn)
    _foreach_equal(dn, hn, "foreach neg_")


# -- P28: the unary foreach group and the clamp spellings ----------------------

FOREACH_POSITIVE = [
    "abs", "ceil", "cos", "cosh", "erf", "erfc", "exp", "expm1", "floor", "frac",
    "lgamma", "log", "log1p", "log10", "log2", "reciprocal", "round", "rsqrt",
    "sigmoid", "sign", "sin", "sinh", "tan", "tanh", "trunc",
]


def test_foreach_unary_positive():
    base = [(rand(4, 6, seed=i, dtype=tp.float32).abs() + 0.5) for i in range(3)]
    dev = [x.to("npu") for x in base]
    for name in FOREACH_POSITIVE:
        dop = getattr(tp, "_foreach_" + name)
        _foreach_equal(dop(dev), [getattr(x, name)() for x in base], "foreach " + name)
        dn, hn = [x.clone() for x in dev], [x.clone() for x in base]
        getattr(tp, "_foreach_" + name + "_")(dn)
        getattr(tp, "_foreach_" + name + "_")(hn)
        _foreach_equal(dn, hn, "foreach " + name + "_")


def test_foreach_unary_bounded():
    tp.manual_seed(0)
    base = [(tp.rand(4, 6, dtype=tp.float32).mul(2).sub(1)) for _ in range(3)]
    dev = [x.to("npu") for x in base]
    for name in ["asin", "acos"]:
        _foreach_equal(getattr(tp, "_foreach_" + name)(dev),
                       [getattr(x, name)() for x in base], "foreach " + name)


def test_foreach_clamp():
    base = [rand(4, 6, seed=i, dtype=tp.float32) for i in range(3)]
    other = [rand(4, 6, seed=10 + i, dtype=tp.float32) for i in range(3)]
    dev, dev_other = [x.to("npu") for x in base], [x.to("npu") for x in other]
    _foreach_equal(tp._foreach_clamp_min(dev, 0.0), tp._foreach_clamp_min(base, 0.0),
                   "foreach clamp_min scalar")
    _foreach_equal(tp._foreach_clamp_max(dev, 0.0), tp._foreach_clamp_max(base, 0.0),
                   "foreach clamp_max scalar")
    _foreach_equal(tp._foreach_clamp_min(dev, dev_other),
                   tp._foreach_clamp_min(base, other), "foreach clamp_min list")
    _foreach_equal(tp._foreach_clamp_max(dev, dev_other),
                   tp._foreach_clamp_max(base, other), "foreach clamp_max list")
    dn, hn = [x.clone() for x in dev], [x.clone() for x in base]
    tp._foreach_clamp_min_(dn, 0.0)
    tp._foreach_clamp_min_(hn, 0.0)
    _foreach_equal(dn, hn, "foreach clamp_min_ scalar")


# -- P29: searchsorted ---------------------------------------------------------

def test_searchsorted():
    s = tp.tensor([1.0, 3.0, 5.0, 7.0, 9.0], dtype=tp.float32)
    sn = s.to("npu")
    v = tp.tensor([0.0, 2.5, 4.0, 5.0, 10.0], dtype=tp.float32)
    vn = v.to("npu")
    close(tp.searchsorted(sn, vn), tp.searchsorted(s, v), 0, "searchsorted tensor")
    close(tp.searchsorted(sn, vn, right=True), tp.searchsorted(s, v, right=True),
          0, "searchsorted right")
    close(tp.searchsorted(sn, vn, side="right"), tp.searchsorted(s, v, side="right"),
          0, "searchsorted side right")
    assert tp.searchsorted(sn, vn, out_int32=True).dtype == tp.int32
    close(tp.searchsorted(sn, vn, out_int32=True),
          tp.searchsorted(s, v, out_int32=True), 0, "searchsorted int32")


def test_searchsorted_scalar():
    s = tp.tensor([1.0, 3.0, 5.0, 7.0, 9.0], dtype=tp.float32)
    sn = s.to("npu")
    for value in (0.0, 3.0, 3.5, 9.0, 12.0):
        got = tp.searchsorted(sn, value)
        assert got.shape == (), got.shape
        close(got, tp.searchsorted(s, value), 0, "searchsorted scalar")


def test_searchsorted_two_dimensional():
    s = tp.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tp.float32)
    sn = s.to("npu")
    v = tp.tensor([[0.0, 2.5, 2.0], [4.5, 7.0, 6.0]], dtype=tp.float32)
    vn = v.to("npu")
    close(tp.searchsorted(sn, vn), tp.searchsorted(s, v), 0, "searchsorted 2d")
    close(tp.searchsorted(sn, vn, right=True), tp.searchsorted(s, v, right=True),
          0, "searchsorted 2d right")


def test_searchsorted_sorter():
    boundaries = tp.tensor([5.0, 1.0, 7.0, 3.0], dtype=tp.float32)
    sorter = tp.tensor([1, 3, 0, 2], dtype=tp.int64)
    values = tp.tensor([4.0, 6.0], dtype=tp.float32)
    close(tp.searchsorted(boundaries.to("npu"), values.to("npu"),
                          sorter=sorter.to("npu")),
          tp.searchsorted(boundaries, values, sorter=sorter), 0,
          "searchsorted sorter")


# -- P30: the remaining foreach entries ----------------------------------------

def test_foreach_lerp():
    a = [rand(4, 6, seed=i, dtype=tp.float32) for i in range(3)]
    b = [rand(4, 6, seed=10 + i, dtype=tp.float32) for i in range(3)]
    w = [rand(4, 6, seed=20 + i, dtype=tp.float32) for i in range(3)]
    an, bn, wn = ([x.to("npu") for x in a], [x.to("npu") for x in b],
                  [x.to("npu") for x in w])
    _foreach_equal(tp._foreach_lerp(an, bn, 0.25), tp._foreach_lerp(a, b, 0.25),
                   "foreach lerp scalar")
    _foreach_equal(tp._foreach_lerp(an, bn, wn), tp._foreach_lerp(a, b, w),
                   "foreach lerp list")
    _foreach_equal(tp._foreach_lerp(an, bn, [0.25, 0.5, 0.75]),
                   tp._foreach_lerp(a, b, [0.25, 0.5, 0.75]),
                   "foreach lerp scalar list")
    dn, hn = [x.clone() for x in an], [x.clone() for x in a]
    tp._foreach_lerp_(dn, bn, 0.25)
    tp._foreach_lerp_(hn, b, 0.25)
    _foreach_equal(dn, hn, "foreach lerp_ scalar")
    dn, hn = [x.clone() for x in an], [x.clone() for x in a]
    tp._foreach_lerp_(dn, bn, wn)
    tp._foreach_lerp_(hn, b, w)
    _foreach_equal(dn, hn, "foreach lerp_ list")


def test_foreach_norm_and_powsum():
    a = [rand(4, 6, seed=i, dtype=tp.float32) for i in range(3)]
    an = [x.to("npu") for x in a]
    for order in (1.0, 2.0, 3.0):
        _foreach_equal(tp._foreach_norm(an, order), tp._foreach_norm(a, order),
                       "foreach norm")
        _foreach_equal(tp._foreach_powsum(an, order), tp._foreach_powsum(a, order),
                       "foreach powsum")
    assert tp._foreach_norm(an, 2.0, dtype=tp.float32)[0].dtype == tp.float32


def test_foreach_mm():
    a = [rand(3, 5, seed=i, dtype=tp.float32) for i in range(3)]
    b = [rand(5, 4, seed=10 + i, dtype=tp.float32) for i in range(3)]
    an, bn = [x.to("npu") for x in a], [x.to("npu") for x in b]
    _foreach_equal(tp._foreach_mm(an, bn), tp._foreach_mm(a, b), "foreach mm")


# -- P31: bucketize, the infinities and the per-tensor maximum ----------------

def test_bucketize():
    boundaries = tp.tensor([1.0, 3.0, 5.0, 7.0, 9.0], dtype=tp.float32)
    bn = boundaries.to("npu")
    values = tp.tensor([0.0, 2.5, 4.0, 5.0, 10.0], dtype=tp.float32)
    vn = values.to("npu")
    close(tp.bucketize(vn, bn), tp.bucketize(values, boundaries), 0, "bucketize tensor")
    close(tp.bucketize(vn, bn, right=True), tp.bucketize(values, boundaries, right=True),
          0, "bucketize right")
    close(tp.bucketize(vn, bn, out_int32=True), tp.bucketize(values, boundaries,
                                                              out_int32=True), 0,
          "bucketize int32")
    grid = tp.tensor([[0.0, 4.0], [9.0, 2.0]], dtype=tp.float32)
    close(tp.bucketize(grid.to("npu"), bn), tp.bucketize(grid, boundaries), 0,
          "bucketize two dimensional")
    for value in (0.0, 3.0, 6.5, 12.0):
        got = tp.bucketize(value, bn)
        assert got.shape == (), got.shape
        close(got, tp.bucketize(value, boundaries), 0, "bucketize scalar")


def test_isposinf_isneginf():
    x = tp.tensor([float("inf"), 1.0, -2.5, float("-inf"), float("nan")],
                  dtype=tp.float32)
    xn = x.to("npu")
    close(tp.isposinf(xn), tp.isposinf(x), 0, "isposinf")
    close(tp.isneginf(xn), tp.isneginf(x), 0, "isneginf")
    assert tp.isposinf(xn).dtype == tp.bool


def test_foreach_max():
    a = [rand(4, 6, seed=i, dtype=tp.float32) - 0.25 for i in range(3)]
    an = [x.to("npu") for x in a]
    got = tp._foreach_max(an)
    want = tp._foreach_max(a)
    for g, w in zip(got, want):
        close(g, w, 1e-5, "foreach max")


# -- P32: pixel shuffle and unshuffle -----------------------------------------

def test_pixel_shuffle():
    x = rand(2, 4, 3, 5, dtype=tp.float32)
    xn = x.to("npu")
    close(tp.pixel_shuffle(xn, 2), tp.pixel_shuffle(x, 2), 0, "pixel shuffle")
    y = rand(2, 1, 6, 10, seed=1, dtype=tp.float32)
    yn = y.to("npu")
    close(tp.pixel_unshuffle(yn, 2), tp.pixel_unshuffle(y, 2), 0, "pixel unshuffle")
    round_trip = tp.pixel_unshuffle(tp.pixel_shuffle(xn, 2), 2)
    close(round_trip, x, 0, "pixel round trip")


def test_pixel_shuffle_other_ranks():
    x3 = rand(4, 3, 5, dtype=tp.float32)
    close(tp.pixel_shuffle(x3.to("npu"), 2), tp.pixel_shuffle(x3, 2), 0,
          "pixel shuffle 3d")
    x5 = rand(2, 3, 4, 3, 5, seed=2, dtype=tp.float32)
    close(tp.pixel_shuffle(x5.to("npu"), 2), tp.pixel_shuffle(x5, 2), 0,
          "pixel shuffle 5d")
    integers = tp.arange(2 * 4 * 3 * 5, dtype=tp.int64).reshape(2, 4, 3, 5)
    close(tp.pixel_shuffle(integers.to("npu"), 2), tp.pixel_shuffle(integers, 2), 0,
          "pixel shuffle integer")

# -- P33: where scalar forms and scaled dot product attention -----------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_where_scalar_forms(dtype, tol):
    tp.manual_seed(0)
    condition = (tp.rand(3, 4, 5) > 0.5)
    cn = condition.to("npu")
    self_t = rand(3, 4, 5, dtype=dtype)
    sn = self_t.to("npu")
    other = rand(3, 4, 5, seed=1, dtype=dtype)
    on = other.to("npu")
    close(tp.where(cn, sn, 2.5), tp.where(condition, self_t, 2.5), 0,
          "where scalar other")
    close(tp.where(cn, 1.5, on), tp.where(condition, 1.5, other), 0,
          "where scalar self")
    # A scalar condition weights every element the same way.
    scalar_condition = tp.tensor(True).to("npu")
    close(tp.where(scalar_condition, sn, 0.25),
          tp.where(tp.tensor(True), self_t, 0.25), 0, "where scalar condition")


def test_where_scalar_broadcast():
    tp.manual_seed(0)
    condition = (tp.rand(2, 1, 3, 4) > 0.5).to("npu")
    self_t = rand(2, 5, 3, 4)
    sn = self_t.to("npu")
    cpu_condition = condition.cpu()
    close(tp.where(condition, sn, -1.0), tp.where(cpu_condition, self_t, -1.0),
          0, "where scalar other broadcast")
    other = rand(2, 5, 3, 4, seed=3)
    close(tp.where(condition, 0.5, other.to("npu")),
          tp.where(cpu_condition, 0.5, other), 0, "where scalar self broadcast")


def _sdpa(q, k, v, attn_mask=None, is_causal=False, scale=None, enable_gqa=False):
    return tp.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal,
        scale=scale, enable_gqa=enable_gqa)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_sdpa_plain(dtype, tol):
    q = rand(2, 4, 7, 16, dtype=dtype)
    k = rand(2, 4, 7, 16, seed=1, dtype=dtype)
    v = rand(2, 4, 7, 16, seed=2, dtype=dtype)
    want = _sdpa(q, k, v)
    got = _sdpa(q.to("npu"), k.to("npu"), v.to("npu"))
    close(got, want, tol, "sdpa plain")
    assert got.dtype == dtype


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_sdpa_causal(dtype, tol):
    q = rand(2, 4, 7, 16, dtype=dtype)
    k = rand(2, 4, 7, 16, seed=1, dtype=dtype)
    v = rand(2, 4, 7, 16, seed=2, dtype=dtype)
    want = _sdpa(q, k, v, is_causal=True)
    got = _sdpa(q.to("npu"), k.to("npu"), v.to("npu"), is_causal=True)
    close(got, want, tol, "sdpa causal")
    # Rectangular sequences: query row t still sees keys at or before t.
    q2 = rand(2, 4, 3, 16, seed=3, dtype=dtype)
    k2 = rand(2, 4, 5, 16, seed=4, dtype=dtype)
    v2 = rand(2, 4, 5, 16, seed=5, dtype=dtype)
    close(_sdpa(q2.to("npu"), k2.to("npu"), v2.to("npu"), is_causal=True),
          _sdpa(q2, k2, v2, is_causal=True), tol, "sdpa causal rectangular")


def test_sdpa_scale():
    q = rand(2, 4, 7, 16)
    k = rand(2, 4, 7, 16, seed=1)
    v = rand(2, 4, 7, 16, seed=2)
    for scale in (0.3, -0.3, 4.0):
        want = _sdpa(q, k, v, scale=scale)
        got = _sdpa(q.to("npu"), k.to("npu"), v.to("npu"), scale=scale)
        close(got, want, 2e-4, f"sdpa scale {scale}")


def test_sdpa_mask():
    q = rand(2, 4, 7, 16)
    k = rand(2, 4, 7, 16, seed=1)
    v = rand(2, 4, 7, 16, seed=2)
    qn, kn, vn = q.to("npu"), k.to("npu"), v.to("npu")
    for shape, seed in (((7, 7), 3), ((2, 1, 7, 7), 4), ((2, 4, 7, 7), 5)):
        mask = (rand(*shape, seed=seed) > 0.3)
        close(_sdpa(qn, kn, vn, attn_mask=mask.to("npu")),
              _sdpa(q, k, v, attn_mask=mask), 2e-4, f"sdpa bool mask {shape}")
        additive = rand(*shape, seed=seed + 10)
        close(_sdpa(qn, kn, vn, attn_mask=additive.to("npu")),
              _sdpa(q, k, v, attn_mask=additive), 2e-4,
              f"sdpa float mask {shape}")
    # Every entry of a row masked out leaves no weight instead of a NaN.
    empty = tp.zeros(2, 4, 7, 7, dtype=tp.bool)
    result = _sdpa(qn, kn, vn, attn_mask=empty.to("npu"))
    close(result, _sdpa(q, k, v, attn_mask=empty), 2e-4, "sdpa fully masked")
    assert result.abs().max().item() == 0.0


def test_sdpa_grouped_query():
    q = rand(2, 4, 7, 16)
    k = rand(2, 2, 7, 16, seed=1)
    v = rand(2, 2, 7, 16, seed=2)
    for causal in (False, True):
        want = _sdpa(q, k, v, is_causal=causal, enable_gqa=True)
        got = _sdpa(q.to("npu"), k.to("npu"), v.to("npu"),
                    is_causal=causal, enable_gqa=True)
        close(got, want, 2e-4, f"sdpa gqa causal={causal}")


def test_sdpa_shape_mismatch_errors():
    q = rand(2, 4, 7, 16)
    k = rand(2, 2, 7, 16, seed=1)
    v = rand(2, 4, 7, 16, seed=2)
    with pytest.raises(Exception):
        _sdpa(q.to("npu"), k.to("npu"), v.to("npu"))

# -- P34: adaptive pooling in one, two and three dimensions -------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_adaptive_pool1d(dtype, tol):
    for shape, out in (((2, 3, 9), [4]), ((2, 3, 9), [9]), ((5, 8), [3]),
                       ((2, 4, 11), [1])):
        x = rand(*shape, dtype=dtype)
        xn = x.to("npu")
        close(tp.adaptive_avg_pool1d(xn, out), tp.adaptive_avg_pool1d(x, out),
              tol, f"adaptive avg pool1d {shape}")
        want = tp._C.adaptive_max_pool1d(x, out)
        got = tp._C.adaptive_max_pool1d(xn, out)
        close(got[0], want[0], tol, f"adaptive max pool1d {shape}")
        close(got[1], want[1], 0, f"adaptive max pool1d indices {shape}")
        assert got[1].dtype == tp.int64


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_adaptive_pool2d_indices(dtype, tol):
    x = rand(2, 3, 9, 11, dtype=dtype)
    xn = x.to("npu")
    want = tp._C.adaptive_max_pool2d_with_indices(x, [4, 5])
    got = tp._C.adaptive_max_pool2d_with_indices(xn, [4, 5])
    close(got[0], want[0], tol, "adaptive max pool2d values")
    close(got[1], want[1], 0, "adaptive max pool2d indices")
    assert got[1].dtype == tp.int64


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_adaptive_pool3d(dtype, tol):
    x = rand(2, 3, 6, 7, 8, dtype=dtype)
    xn = x.to("npu")
    want = tp._C.adaptive_max_pool3d(x, [2, 3, 4])
    got = tp._C.adaptive_max_pool3d(xn, [2, 3, 4])
    close(got[0], want[0], tol, "adaptive max pool3d values")
    close(got[1], want[1], 0, "adaptive max pool3d indices")
    assert got[1].dtype == tp.int64


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_adaptive_pool_backward(dtype, tol):
    tp.manual_seed(0)
    x = rand(2, 3, 9, 11, dtype=dtype)
    xn = x.to("npu")
    dy = rand(2, 3, 4, 5, seed=1, dtype=dtype)
    close(tp._C.adaptive_max_pool2d_backward(dy.to("npu"), xn),
          tp._C.adaptive_max_pool2d_backward(dy, x), tol, "adaptive max pool2d backward")
    dz = rand(2, 3, 6, 7, 8, seed=2, dtype=dtype)
    dzn = dz.to("npu")
    dy3 = rand(2, 3, 2, 3, 4, seed=3, dtype=dtype)
    indices = tp._C.adaptive_max_pool3d(dz, [2, 3, 4])[1]
    close(tp._C.adaptive_max_pool3d_backward(dy3.to("npu"), dzn, indices.to("npu")),
          tp._C.adaptive_max_pool3d_backward(dy3, dz, indices), tol,
          "adaptive max pool3d backward")


def test_adaptive_pool_gradients():
    x = rand(2, 3, 9, 11)
    xn = x.to("npu").requires_grad_()
    cpu = x.requires_grad_()
    got = tp._C.adaptive_max_pool2d(xn, [4, 5])
    want = tp._C.adaptive_max_pool2d(cpu, [4, 5])
    (gp,) = tp.autograd.grad(got.sum(), [xn])
    (wp,) = tp.autograd.grad(want.sum(), [cpu])
    close(gp, wp, 1e-5, "adaptive max pool2d grad")

# -- P35: one-dimensional convolution and the rank-agnostic entry -------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_conv1d(dtype, tol):
    x = rand(2, 3, 9, dtype=dtype)
    w = rand(4, 3, 3, seed=1, dtype=dtype)
    b = rand(4, seed=2, dtype=dtype)
    xn, wn, bn = x.to("npu"), w.to("npu"), b.to("npu")
    for kwargs in ({}, {"stride": 2, "padding": 1}, {"dilation": 2},
                   {"padding": (2,)}):
        close(F.conv1d(xn, wn, bn, **kwargs), F.conv1d(x, w, b, **kwargs),
              tol, f"conv1d {kwargs}")
    close(F.conv1d(xn, wn), F.conv1d(x, w), tol, "conv1d without bias")
    close(F.conv1d(xn, wn, bn, stride=3, padding=2, dilation=1),
          F.conv1d(x, w, b, stride=3, padding=2, dilation=1), tol,
          "conv1d read in step")


def test_conv1d_groups():
    x = rand(2, 4, 9)
    w = rand(4, 2, 3, seed=1)
    b = rand(4, seed=2)
    close(F.conv1d(x.to("npu"), w.to("npu"), b.to("npu"), groups=2),
          F.conv1d(x, w, b, groups=2), 1e-5, "conv1d groups")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_convolution_ranks(dtype, tol):
    cases = [
        ((2, 3, 9), (4, 3, 3), [2], [1], [1]),
        ((2, 3, 7, 9), (4, 3, 3, 3), [1, 2], [1, 0], [1, 1]),
        ((2, 3, 5, 7, 9), (4, 3, 2, 2, 2), [1, 1, 2], [0, 1, 0], [1, 1, 1]),
    ]
    for shape, wshape, stride, padding, dilation in cases:
        x = rand(*shape, dtype=dtype)
        w = rand(*wshape, seed=1, dtype=dtype)
        b = rand(wshape[0], seed=2, dtype=dtype)
        want = tp.convolution(x, w, b, stride, padding, dilation, False, [], 1)
        got = tp.convolution(x.to("npu"), w.to("npu"), b.to("npu"),
                             stride, padding, dilation, False, [], 1)
        close(got, want, tol, f"convolution {len(shape) - 2}d")

# -- P36: transposed convolution ----------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_conv_transpose(dtype, tol):
    x = rand(2, 4, 9, dtype=dtype)
    w = rand(4, 3, 3, seed=1, dtype=dtype)
    b = rand(3, seed=2, dtype=dtype)
    close(F.conv_transpose1d(x.to("npu"), w.to("npu"), b.to("npu")),
          F.conv_transpose1d(x, w, b), tol, "conv_transpose1d")
    close(F.conv_transpose1d(x.to("npu"), w.to("npu"), None, stride=2, padding=1,
                             output_padding=1),
          F.conv_transpose1d(x, w, None, stride=2, padding=1, output_padding=1), tol,
          "conv_transpose1d stride")
    x2 = rand(2, 4, 7, 9, seed=3, dtype=dtype)
    w2 = rand(4, 3, 3, 3, seed=4, dtype=dtype)
    b2 = rand(3, seed=5, dtype=dtype)
    close(F.conv_transpose2d(x2.to("npu"), w2.to("npu"), b2.to("npu")),
          F.conv_transpose2d(x2, w2, b2), tol, "conv_transpose2d")
    close(F.conv_transpose2d(x2.to("npu"), w2.to("npu"), None, stride=(2, 1),
                             padding=(1, 0), output_padding=(1, 0)),
          F.conv_transpose2d(x2, w2, None, stride=(2, 1), padding=(1, 0),
                             output_padding=(1, 0)), tol, "conv_transpose2d stride")
    x3 = rand(2, 4, 5, 7, 9, seed=6, dtype=dtype)
    w3 = rand(4, 3, 2, 2, 2, seed=7, dtype=dtype)
    close(F.conv_transpose3d(x3.to("npu"), w3.to("npu")),
          F.conv_transpose3d(x3, w3), tol, "conv_transpose3d")
    close(F.conv_transpose3d(x3.to("npu"), w3.to("npu"), None, stride=2, padding=1,
                             output_padding=1),
          F.conv_transpose3d(x3, w3, None, stride=2, padding=1, output_padding=1), tol,
          "conv_transpose3d stride")


def test_conv_transpose_groups_and_dilation():
    x = rand(2, 4, 9)
    w = rand(4, 2, 3, seed=1)
    close(F.conv_transpose1d(x.to("npu"), w.to("npu"), None, groups=2),
          F.conv_transpose1d(x, w, None, groups=2), 1e-5, "conv_transpose1d groups")
    x2 = rand(2, 4, 7, 7)
    w2 = rand(4, 3, 3, 3, seed=3)
    close(F.conv_transpose2d(x2.to("npu"), w2.to("npu"), None, dilation=2),
          F.conv_transpose2d(x2, w2, None, dilation=2), 1e-5,
          "conv_transpose2d dilation")
    want = tp.convolution(x, w, None, [2], [1], [1], True, [1], 1)
    got = tp.convolution(x.to("npu"), w.to("npu"), None, [2], [1], [1], True, [1], 1)
    close(got, want, 1e-5, "convolution transposed")

# -- P37: non-finite predicates, sort positions, concat and new unary maths ---

def test_nan_inf_predicates():
    x = tp.tensor([1.0, -1.0, float("inf"), float("-inf"), float("nan"), 0.0])
    xn = x.to("npu")
    for op in ("isnan", "isinf"):
        got = getattr(xn, op)()
        assert got.device.type == "npu"
        assert got.dtype == tp.bool
        same(got, getattr(x, op)(), op)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_argsort(dtype, tol):
    x = rand(3, 5, dtype=dtype)
    xn = x.to("npu")
    for dim, desc in ((1, False), (0, False), (-1, True), (1, True)):
        got = tp.argsort(xn, dim, desc)
        assert got.device.type == "npu"
        assert got.dtype == tp.int64
        same(got, tp.argsort(x, dim, desc), f"argsort dim={dim} desc={desc}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_concat_names(dtype, tol):
    a = rand(2, 3, dtype=dtype)
    b = rand(2, 3, seed=1, dtype=dtype)
    an, bn = a.to("npu"), b.to("npu")
    close(tp.concat([an, bn], 1), tp.concat([a, b], 1), tol, "concat")
    close(tp.concatenate([an, bn], 0), tp.concatenate([a, b], 0), tol, "concatenate")
    close(tp.concatenate([an, bn], -1), tp.concatenate([a, b], -1), tol,
          "concatenate last dim")


@pytest.mark.parametrize("op", ["square", "lgamma", "digamma"])
@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_new_unary_maths(op, dtype, tol):
    tp.manual_seed(0)
    x = tp.rand(8, 16, dtype=dtype).mul(2).add(1.5)  # [1.5, 3.5]
    xn = x.to("npu")
    close(getattr(xn, op)(), getattr(x, op)(), tol, op)
    got = xn.clone()
    want = x.clone()
    getattr(got, op + "_")()
    getattr(want, op + "_")()
    close(got, want, tol, op + "_")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_signbit(dtype, tol):
    tp.manual_seed(0)
    x = rand(8, 16, dtype=dtype).sub(0.5)
    xn = x.to("npu")
    got = xn.signbit()
    assert got.device.type == "npu"
    assert got.dtype == tp.bool
    same(got, x.signbit(), "signbit")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_heaviside(dtype, tol):
    tp.manual_seed(0)
    x = tp.randint(-2, 3, (4, 6)).to(dtype)
    values = rand(4, 6, seed=1, dtype=dtype)
    xn, vn = x.to("npu"), values.to("npu")
    close(tp.heaviside(xn, vn), tp.heaviside(x, values), tol, "heaviside")
    got = xn.clone()
    got.heaviside_(vn)
    want = x.clone()
    want.heaviside_(values)
    close(got, want, tol, "heaviside_")

# -- P38: renorm, masked scatter and the remaining writing forms --------------

def test_selu_forward():
    x = rand(8, 16)
    xn = x.to("npu")
    close(xn.selu(), x.selu(), 1e-5, "selu")
    y = xn.clone()
    y.selu_()
    z = x.clone()
    z.selu_()
    close(y, z, 1e-5, "selu_")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_gelu_inplace(dtype, tol):
    x = rand(8, 16, dtype=dtype)
    for approximate in ("none", "tanh"):
        xn = x.to("npu")
        got = xn.clone()
        got.gelu_(approximate)
        want = x.clone()
        want.gelu_(approximate)
        close(got, want, tol, f"gelu_ {approximate}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_logit_inplace(dtype, tol):
    x = rand(8, 16, dtype=dtype).sigmoid()
    xn = x.to("npu")
    for eps in (None, 1e-3):
        got = xn.clone()
        got.logit_(eps=eps)
        want = x.clone()
        want.logit_(eps=eps)
        close(got, want, tol, f"logit_ eps={eps}")


def test_gcd_inplace():
    a = tp.tensor([12, 18, 24, 30], dtype=tp.int32)
    b = tp.tensor([8, 12, 16, 20], dtype=tp.int32)
    got = a.to("npu").clone()
    got.gcd_(b.to("npu"))
    same(got, a.clone().gcd_(b), "gcd_")
    assert got.dtype == tp.int32


def test_logical_xor_inplace():
    x = rand(8, 16)
    m = x.to("npu") > 0
    n = x.to("npu") < -0.5
    got = m.clone()
    got.logical_xor_(n)
    want = (x > 0).clone()
    want.logical_xor_(x < -0.5)
    same(got, want, "logical_xor_")
    assert got.dtype == tp.bool


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_masked_scatter(dtype, tol):
    x = rand(2, 8, dtype=dtype)
    mask = x.gt(0)
    source = rand(int(mask.sum().item()), seed=1, dtype=dtype)
    xn, maskn, sourcen = x.to("npu"), mask.to("npu"), source.to("npu")
    close(xn.masked_scatter(maskn, sourcen), x.masked_scatter(mask, source), tol,
          "masked_scatter")
    got = xn.clone()
    got.masked_scatter_(maskn, sourcen)
    want = x.clone()
    want.masked_scatter_(mask, source)
    close(got, want, tol, "masked_scatter_")


def test_masked_scatter_broadcast_mask():
    x = rand(2, 3, 4)
    row = rand(1, 3, 1, seed=1)
    mask = row.gt(0)
    source = rand(int(mask.expand(2, 3, 4).sum().item()), seed=2)
    close(x.to("npu").masked_scatter(mask.to("npu"), source.to("npu")),
          x.masked_scatter(mask, source), 1e-4, "masked_scatter broadcast mask")


@pytest.mark.parametrize("p", [1.0, 2.0, float("inf")])
def test_renorm(p):
    x = rand(4, 6)
    xn = x.to("npu")
    for dim in (0, 1, -1):
        close(tp.renorm(xn, p, dim, 1.0), tp.renorm(x, p, dim, 1.0), 1e-5,
              f"renorm p={p} dim={dim}")
        got = xn.clone()
        got.renorm_(p, dim, 1.0)
        want = x.clone()
        want.renorm_(p, dim, 1.0)
        close(got, want, 1e-5, f"renorm_ p={p} dim={dim}")

# -- P39: interval builders on the device -------------------------------------

def test_arange_device():
    for dtype in (tp.int64, tp.float32):
        got = tp.arange(7, dtype=dtype, device="npu")
        assert got.device.type == "npu"
        assert got.dtype == dtype
        same(got, tp.arange(7, dtype=dtype), f"arange end {dtype}")
    got = tp.arange(5, -3, -2, device="npu")
    assert got.device.type == "npu"
    assert got.dtype == tp.int64
    same(got, tp.arange(5, -3, -2), "arange negative step")
    close(tp.arange(0.0, 1.0, 0.1, device="npu"), tp.arange(0.0, 1.0, 0.1), 1e-6,
          "arange fractional step")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_linspace(dtype, tol):
    for start, end, steps in ((0.0, 1.0, 5), (-2.0, 3.0, 7), (1.0, 1.0, 4)):
        got = tp.linspace(start, end, steps, dtype=dtype, device="npu")
        assert got.device.type == "npu"
        close(got, tp.linspace(start, end, steps, dtype=dtype), tol,
              f"linspace {start} {end} {steps}")


def test_logspace():
    got = tp.logspace(0.0, 2.0, 5, device="npu")
    assert got.device.type == "npu"
    assert got.dtype == tp.float32
    close(got, tp.logspace(0.0, 2.0, 5), 1e-4, "logspace")
    close(tp.logspace(0.0, 2.0, 5, base=2.0, device="npu"),
          tp.logspace(0.0, 2.0, 5, base=2.0), 1e-4, "logspace base 2")


def test_eye_integer():
    got = tp.eye(4, dtype=tp.int32, device="npu")
    assert got.device.type == "npu"
    assert got.dtype == tp.int32
    same(got, tp.eye(4, dtype=tp.int32), "eye int32")

# -- P40: legacy arithmetic spellings and angle units -------------------------

def test_arithmetic_aliases():
    x = rand(4, 6)
    y = rand(4, 6, seed=1)
    xn, yn = x.to("npu"), y.to("npu")
    close(tp.multiply(xn, yn), tp.multiply(x, y), 1e-5, "multiply tensor")
    close(tp.multiply(xn, 2.0), tp.multiply(x, 2.0), 1e-5, "multiply scalar")
    close(tp.subtract(xn, yn, alpha=2.0), tp.subtract(x, y, alpha=2.0), 1e-5, "subtract")
    close(tp.subtract(xn, 0.1), tp.subtract(x, 0.1), 1e-5, "subtract scalar")
    close(tp.divide(xn, yn), tp.divide(x, y), 1e-5, "divide tensor")
    close(tp.divide(xn, 2.0), tp.divide(x, 2.0), 1e-5, "divide scalar")
    close(tp.true_divide(xn, yn), tp.true_divide(x, y), 1e-5, "true divide")
    for name, args, kwargs in (("multiply_", (yn,), {}), ("subtract_", (0.1,), {"alpha": 2.0}),
                               ("divide_", (yn,), {}), ("true_divide_", (2.0,), {})):
        got = xn.clone()
        getattr(got, name)(*args, **kwargs)
        want = x.clone()
        getattr(want, name)(*args, **kwargs)
        close(got, want, 1e-5, name)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_elementwise_aliases(dtype, tol):
    x = rand(4, 6, dtype=dtype)
    xn = x.to("npu")
    close(tp.negative(xn), tp.negative(x), tol, "negative")
    close(tp.absolute(xn), tp.absolute(x), tol, "absolute")
    got = xn.clone()
    got.negative_()
    want = x.clone()
    want.negative_()
    close(got, want, tol, "negative_")
    got = xn.clone()
    got.absolute_()
    want = x.clone()
    want.absolute_()
    close(got, want, tol, "absolute_")
    unit = tp.rand(4, 6, dtype=dtype).mul(1.6).sub(0.8)
    un = unit.to("npu")
    above = tp.rand(4, 6, dtype=dtype).add(1.5)
    an = above.to("npu")
    for name, src, srcn in (("arccos", unit, un), ("arcsin", unit, un),
                            ("arctan", unit, un), ("arctanh", unit, un),
                            ("arccosh", above, an), ("arcsinh", above, an)):
        close(getattr(tp, name)(srcn), getattr(tp, name)(src), tol, name)
        got = srcn.clone()
        getattr(got, name + "_")()
        want = src.clone()
        getattr(want, name + "_")()
        close(got, want, tol, name + "_")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_angle_units(dtype, tol):
    x = rand(4, 6, dtype=dtype).mul(360)
    xn = x.to("npu")
    close(tp.deg2rad(xn), tp.deg2rad(x), tol, "deg2rad")
    close(tp.rad2deg(xn), tp.rad2deg(x), tol, "rad2deg")
    got = xn.clone()
    got.deg2rad_()
    want = x.clone()
    want.deg2rad_()
    close(got, want, tol, "deg2rad_")
    got = xn.clone()
    got.rad2deg_()
    want = x.clone()
    want.rad2deg_()
    close(got, want, tol, "rad2deg_")

# -- P41: layout queries answer from metadata ---------------------------------

def test_layout_queries():
    x = rand(3, 4, 5)
    xn = x.to("npu")
    assert xn.dim() == 3
    assert xn.numel() == 60
    assert tuple(xn.size()) == (3, 4, 5)
    assert xn.size(1) == 4
    assert xn.size(-1) == 5
    assert tuple(xn.stride()) == (20, 5, 1)
    assert xn.stride(2) == 1
    assert xn.stride(-3) == 20
    assert xn.is_contiguous()
    assert not xn.clone().transpose(0, 1).is_contiguous()
    assert xn.is_contiguous(memory_format=tp.preserve_format)


def test_dtype_flags():
    for dtype, is_float, is_signed in ((tp.float32, True, True),
                                       (tp.float16, True, True),
                                       (tp.int64, False, True),
                                       (tp.int32, False, True),
                                       (tp.uint8, False, False),
                                       (tp.bool, False, True)):
        x = rand(2, 3).to(dtype).to("npu")
        assert x.is_floating_point() == is_float, dtype
        assert x.is_signed() == is_signed, dtype
        assert not x.is_complex(), dtype
        assert not x.is_quantized(), dtype
        assert not x.is_distributed(), dtype
        assert not x.is_pinned(), dtype


def test_version_counter():
    xn = rand(2, 3).to("npu")
    start = xn._version
    xn.add_(1.0)
    assert xn._version == start + 1
    xn.mul_(2.0)
    assert xn._version == start + 2

# -- P42: reversed subtraction, rounding modes and scalar shifts --------------

def test_rsub_device():
    x = rand(4, 6)
    y = rand(4, 6, seed=1)
    close(tp.rsub(x.to("npu"), y.to("npu")), tp.rsub(x, y), 1e-5, "rsub")
    close(1.0 - x.to("npu"), 1.0 - x, 1e-5, "one minus tensor")
    close(tp.rsub(x.to("npu"), y.to("npu"), alpha=2.0),
          tp.rsub(x, y, alpha=2.0), 1e-5, "rsub alpha")


@pytest.mark.parametrize("dtype,tol", [d for d in DTYPES if d[0] in (tp.float32, tp.float16)])
def test_division_rounding_modes(dtype, tol):
    x = rand(4, 6, dtype=dtype).mul(8).sub(4)
    y = rand(4, 6, seed=1, dtype=dtype).mul(3).add(0.5)
    xn, yn = x.to("npu"), y.to("npu")
    for mode in ("floor", "trunc"):
        close(tp.divide(xn, yn, rounding_mode=mode),
              tp.divide(x, y, rounding_mode=mode), tol, mode)
        close(tp.divide(xn, 1.7, rounding_mode=mode),
              tp.divide(x, 1.7, rounding_mode=mode), tol, mode + " scalar")
    got = xn.clone()
    got.divide_(yn, rounding_mode="floor")
    want = x.clone()
    want.divide_(y, rounding_mode="floor")
    close(got, want, tol, "divide_ floor")


def test_integer_division_modes():
    x = tp.tensor([[5, 7, -7], [9, -9, 4]], dtype=tp.int64)
    y = tp.tensor([[2, 2, 2], [4, 4, 3]], dtype=tp.int64)
    xn, yn = x.to("npu"), y.to("npu")
    for mode in ("floor", "trunc"):
        got = tp.divide(xn, yn, rounding_mode=mode)
        want = tp.divide(x, y, rounding_mode=mode)
        assert got.dtype == want.dtype, mode
        same(got, want, mode)


def test_aminmax_dim():
    x = rand(3, 4, 5)
    xn = x.to("npu")
    got_lo, got_hi = tp._C._aminmax(xn, 1, False)
    want_lo, want_hi = tp._C._aminmax(x, 1, False)
    close(got_lo, want_lo, 1e-5, "aminmax dim min")
    close(got_hi, want_hi, 1e-5, "aminmax dim max")
    keep_lo, keep_hi = tp._C._aminmax(xn, -1, True)
    klo, khi = tp._C._aminmax(x, -1, True)
    assert tuple(keep_lo.shape) == tuple(klo.shape)
    close(keep_lo, klo, 1e-5, "aminmax dim keepdim")
    close(keep_hi, khi, 1e-5, "aminmax dim keepdim max")


def test_scalar_shift():
    n = tp.tensor([1, 2, 3, 4], dtype=tp.int64)
    nn = n.to("npu")
    same(tp.bitwise_left_shift(3, nn), tp.bitwise_left_shift(3, n), "left shift scalar")
    same(tp.bitwise_right_shift(256, nn), tp.bitwise_right_shift(256, n),
         "right shift scalar")


def test_inplace_floor_divide():
    x = rand(4, 6).mul(8).sub(4)
    y = rand(4, 6, seed=1).mul(3).add(0.5)
    got = x.to("npu").clone()
    got.floor_divide_(y.to("npu"))
    want = x.clone()
    want.floor_divide_(y)
    close(got, want, 1e-5, "floor_divide_")


def test_index_fill_spellings():
    x = rand(3, 5)
    idx = tp.tensor([0, 2], dtype=tp.int64)
    xn, idxn = x.to("npu"), idx.to("npu")
    got = tp.index_fill(xn, 0, idxn, 1.5)
    want = tp.index_fill(x, 0, idx, 1.5)
    assert got.device.type == "npu"
    close(got, want, 1e-5, "index_fill int scalar")
    got = tp.index_fill(xn, -1, idxn, tp.tensor(2.5))
    want = tp.index_fill(x, -1, idx, tp.tensor(2.5))
    close(got, want, 1e-5, "index_fill int tensor")
    filled = xn.clone()
    filled.index_fill_(1, idxn, -1.0)
    want_filled = x.clone()
    want_filled.index_fill_(1, idx, -1.0)
    close(filled, want_filled, 1e-5, "index_fill_ int scalar")


# -- P43: Bernoulli draws ------------------------------------------------------

def test_bernoulli_probability_tensor():
    probs = tp.tensor([0.0, 1.0, 0.0, 1.0, 1.0])
    got = tp.bernoulli(probs.to("npu"))
    assert got.device.type == "npu"
    same(got, tp.bernoulli(probs), "bernoulli probability tensor")


def test_bernoulli_scalar_probability():
    x = rand(16)
    for p in (0.0, 1.0):
        got = tp.bernoulli(x.to("npu"), p)
        assert got.device.type == "npu"
        same(got, tp.bernoulli(x, p), f"bernoulli p={p}")


def test_bernoulli_inplace():
    for p in (0.0, 1.0):
        got = rand(4, 5).to("npu")
        got.bernoulli_(p)
        assert got.device.type == "npu"
        same(got, tp.full((4, 5), p), f"bernoulli_ p={p}")
    probs = tp.tensor([0.0, 1.0, 0.0, 1.0])
    got = rand(4).to("npu")
    got.bernoulli_(probs.to("npu"))
    same(got, tp.bernoulli(probs), "bernoulli_ probability tensor")


# -- P44: outer product, determinants and the Cholesky factor ------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_ger(dtype, tol):
    a = rand(7, dtype=dtype)
    b = rand(5, seed=1, dtype=dtype)
    got = tp.ger(a.to("npu"), b.to("npu"))
    assert tuple(got.shape) == (7, 5)
    close(got, tp.ger(a, b), tol, "ger")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
def test_slogdet(dtype, tol):
    base = rand(3, 4, 4, dtype=dtype)
    spd = base.matmul(base.transpose(1, 2)).add(tp.eye(4).to(dtype).mul(2.0))
    got_sign, got_log = tp.slogdet(spd.to("npu"))
    want_sign, want_log = tp.slogdet(spd)
    assert tuple(got_sign.shape) == (3,)
    close(got_sign, want_sign, tol, "slogdet sign")
    close(got_log, want_log, tol, "slogdet log")
    s2, l2 = tp.slogdet(spd[0].to("npu"))
    assert tuple(s2.shape) == ()
    close(s2, want_sign[0], tol, "slogdet 2d sign")
    close(l2, want_log[0], tol, "slogdet 2d log")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
def test_linalg_cholesky(dtype, tol):
    base = rand(2, 5, 5, dtype=dtype)
    spd = base.matmul(base.transpose(1, 2)).add(tp.eye(5).to(dtype).mul(3.0))
    close(tp.linalg_cholesky(spd.to("npu")), tp.linalg_cholesky(spd), tol, "cholesky")
    close(tp.linalg.cholesky(spd.to("npu"), upper=True),
          tp.linalg.cholesky(spd, upper=True), tol, "cholesky upper")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_ndtri(dtype, tol):
    p = tp.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=dtype)
    got = tp.ndtri(p.to("npu"))
    assert got.device.type == "npu"
    close(got, tp.ndtri(p), tol, "ndtri")


def test_xlog1py():
    x = rand(4, 6).mul(3)
    y = rand(4, 6, seed=1).mul(2).sub(1)
    xn, yn = x.to("npu"), y.to("npu")
    close(tp.xlog1py(xn, yn), tp.xlog1py(x, y), 1e-5, "xlog1py")
    zero = tp.zeros(4, 6)
    got = tp.xlog1py(zero.to("npu"), tp.full((4, 6), -1.0).to("npu"))
    assert got.device.type == "npu"
    same(got, tp.xlog1py(zero, tp.full((4, 6), -1.0)), "xlog1py zero times")


# -- P45: the gradient of the logit-fused cross entropy ------------------------

@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("weighted", [False, True])
def test_binary_cross_entropy_with_logits_backward(reduction, weighted):
    g = rand(3, 4)
    x = rand(3, 4, seed=1)
    t = rand(3, 4, seed=2)
    w = rand(4, seed=3) if weighted else None
    pw = rand(4, seed=4) if weighted else None
    gn, xn, tn = g.to("npu"), x.to("npu"), t.to("npu")
    wn = w.to("npu") if weighted else None
    pwn = pw.to("npu") if weighted else None
    got = tp._C.binary_cross_entropy_with_logits_backward(gn, xn, tn, wn, pwn, reduction)
    want = tp._C.binary_cross_entropy_with_logits_backward(g, x, t, w, pw, reduction)
    assert got.device.type == "npu"
    close(got, want, 1e-4, "bce logits grad")
    got_t = tp._C.binary_cross_entropy_with_logits_target_backward(
        gn, xn, tn, wn, pwn, reduction)
    want_t = tp._C.binary_cross_entropy_with_logits_target_backward(g, x, t, w, pw, reduction)
    close(got_t, want_t, 1e-4, "bce logits target grad")


# -- P46: permutations and weighted draws --------------------------------------

def test_randperm():
    got = tp.randperm(16, device="npu")
    assert got.device.type == "npu"
    assert got.dtype == tp.int64
    assert tuple(got.shape) == (16,)
    assert sorted(got.cpu().tolist()) == list(range(16))
    empty = tp.randperm(0, device="npu")
    assert empty.device.type == "npu"
    assert tuple(empty.shape) == (0,)


def test_multinomial():
    probs = tp.tensor([0.0, 0.0, 1.0, 0.0])
    got = tp.multinomial(probs.to("npu"), 1, False)
    assert got.device.type == "npu"
    assert got.dtype == tp.int64
    same(got, tp.tensor([2], dtype=tp.int64), "multinomial single weight")
    rows = tp.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    drawn = tp.multinomial(rows.to("npu"), 3, True)
    assert tuple(drawn.shape) == (2, 3)
    same(drawn, tp.multinomial(rows, 3, True), "multinomial rows")


# -- P47: factorizations and the triangular solve ------------------------------

@pytest.mark.parametrize("rows,cols", [(6, 4), (4, 6), (5, 5)])
def test_linalg_qr(rows, cols):
    a = rand(rows, cols)
    an = a.to("npu")
    for mode in ("reduced", "complete"):
        q, r = tp.linalg_qr(an, mode=mode)
        qc, rc = tp.linalg_qr(a, mode=mode)
        assert q.device.type == "npu" and r.device.type == "npu"
        assert tuple(q.shape) == tuple(qc.shape), mode
        assert tuple(r.shape) == tuple(rc.shape), mode
        close(q.matmul(r), tp.linalg_qr(a, mode=mode)[0].matmul(rc), 1e-4,
              mode + " reconstruction")
        gram = q.transpose(-1, -2).matmul(q)
        eye = tp.eye(gram.shape[-1])
        close(gram, eye, 1e-4, mode + " orthonormal")
    q, r = tp.linalg_qr(an, mode="r")
    assert tuple(q.shape) == (0,)
    close(r.matmul(tp.eye(r.shape[-1])), tp.linalg_qr(a, mode="r")[1], 1e-4, "r factor")


@pytest.mark.parametrize("rows,cols", [(5, 3), (3, 5)])
@pytest.mark.parametrize("some", [True, False])
def test_svd(rows, cols, some):
    x = rand(rows, cols)
    xn = x.to("npu")
    u, s, v = tp.svd(xn, some=some)
    uc, sc, vc = tp.svd(x, some=some)
    assert u.device.type == "npu" and s.device.type == "npu" and v.device.type == "npu"
    assert tuple(u.shape) == tuple(uc.shape)
    assert tuple(s.shape) == tuple(sc.shape)
    assert tuple(v.shape) == tuple(vc.shape)
    close(s, sc, 1e-4, "singular values")
    k = s.shape[-1]
    rebuilt = u[..., :k].matmul(tp.diag(s)).matmul(v.transpose(-1, -2)[..., :k, :])
    close(rebuilt, x, 1e-4, "svd reconstruction")


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("unitriangular", [False, True])
def test_triangular_solve(upper, transpose, unitriangular):
    a = rand(4, 4)
    a = tp.tril(a) if not upper else tp.triu(a)
    a = a.add(tp.eye(4).mul(2.0))
    if unitriangular:
        a = a.sub(tp.eye(4).mul(2.0)).add(tp.eye(4))
    b = rand(4, 3)
    got, clone = tp.triangular_solve(b.to("npu"), a.to("npu"), upper=upper,
                                     transpose=transpose, unitriangular=unitriangular)
    want, want_clone = tp.triangular_solve(b, a, upper=upper, transpose=transpose,
                                           unitriangular=unitriangular)
    assert got.device.type == "npu" and clone.device.type == "npu"
    assert tuple(got.shape) == tuple(want.shape)
    assert tuple(clone.shape) == tuple(want_clone.shape)
    close(got, want, 1e-4, "triangular solve")
    close(clone, want_clone, 0.0, "triangular operand copy")


def test_embedding_renorm_inplace():
    w = tp.tensor([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [1.0, 1.0, 1.0]])
    idx = tp.tensor([0, 2], dtype=tp.int64)
    for max_norm, norm_type in ((1.0, 2.0), (2.0, 2.0), (3.0, 1.0)):
        got = w.clone().to("npu")
        tp.embedding_renorm_(got, idx.to("npu"), max_norm, norm_type)
        want = w.clone()
        tp.embedding_renorm_(want, idx, max_norm, norm_type)
        assert got.device.type == "npu"
        close(got, want, 1e-5, f"embedding_renorm_ {max_norm} {norm_type}")


# -- P48: the remaining writing forms and the angle ---------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_angle(dtype, tol):
    x = rand(8, 16, dtype=dtype).mul(3).sub(1.5)
    close(tp.angle(x.to("npu")), tp.angle(x), tol, "angle")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_clip_inplace_legacy(dtype, tol):
    x = rand(8, 16, dtype=dtype).mul(4)
    got = x.to("npu").clone()
    want = x.clone()
    tp.clip_(got, -0.75, 1.25)
    tp.clip_(want, -0.75, 1.25)
    close(got, want, tol, "clip_")
    got = x.to("npu").clone()
    want = x.clone()
    tp.clip_(got, None, 0.5)
    tp.clip_(want, None, 0.5)
    close(got, want, tol, "clip_ with only an upper bound")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_arctan2_inplace_legacy(dtype, tol):
    y = rand(8, 16, dtype=dtype)
    x = rand(8, 16, seed=1, dtype=dtype)
    got = y.to("npu").clone()
    want = y.clone()
    tp.arctan2_(got, x.to("npu"))
    tp.arctan2_(want, x)
    close(got, want, tol, "arctan2_")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
@pytest.mark.parametrize("beta,alpha", [(1.0, 1.0), (0.5, 2.0), (0.0, 1.0)])
def test_addmm_inplace(dtype, tol, beta, alpha):
    m1 = rand(4, 6, dtype=dtype)
    m2 = rand(6, 5, seed=1, dtype=dtype)
    acc = rand(4, 5, seed=2, dtype=dtype)
    got = acc.to("npu").clone()
    tp.addmm_(got, m1.to("npu"), m2.to("npu"), beta=beta, alpha=alpha)
    want = acc.clone()
    tp.addmm_(want, m1, m2, beta=beta, alpha=alpha)
    assert got.device.type == "npu"
    close(got, want, tol, "addmm_")
    # A transposed accumulator is a strided destination; the values still match.
    base = rand(5, 4, seed=3, dtype=dtype)
    got_t = base.to("npu").t()
    want_t = base.t()
    tp.addmm_(got_t, m1.to("npu"), m2.to("npu"), beta=beta, alpha=alpha)
    tp.addmm_(want_t, m1, m2, beta=beta, alpha=alpha)
    close(got_t, want_t, tol, "addmm_ strided accumulator")


# -- P49: writing scans, the linear-unit spelling, the smooth-L1 gradient,
#    depthwise convolution, the normalized entries and the paired moments -----

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_cumsum_cumprod_inplace(dtype, tol):
    x = rand(8, 16, dtype=dtype)
    got = x.to("npu").clone()
    want = x.clone()
    tp.cumsum_(got, 1)
    tp.cumsum_(want, 1)
    close(got, want, tol, "cumsum_")
    got = x.to("npu").clone()
    want = x.clone()
    tp.cumprod_(got, 0)
    tp.cumprod_(want, 0)
    close(got, want, tol, "cumprod_")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_cumsum_inplace_strided(dtype, tol):
    base = rand(16, 8, dtype=dtype)
    got = base.to("npu").t()
    want = base.t()
    tp.cumsum_(got, 0)
    tp.cumsum_(want, 0)
    close(got, want, tol, "cumsum_ transposed")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_swish(dtype, tol):
    x = rand(8, 16, dtype=dtype).mul(3).sub(1.5)
    close(tp.swish(x.to("npu")), tp.swish(x), tol, "swish")


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_smooth_l1_loss_backward(dtype, tol, reduction):
    x = rand(8, 16, dtype=dtype)
    t = rand(8, 16, seed=1, dtype=dtype)
    code = {"none": 0, "mean": 1, "sum": 2}[reduction]
    dy = rand(8, 16, seed=2, dtype=dtype) if code == 0 else tp.tensor(1.0).to(dtype)
    close(tp._C.smooth_l1_loss_backward(dy.to("npu"), x.to("npu"), t.to("npu"), code, 0.5),
          tp._C.smooth_l1_loss_backward(dy, x, t, code, 0.5), tol,
          f"smooth_l1_loss backward {reduction}")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
@pytest.mark.parametrize("bias", [False, True])
def test_conv_depthwise2d(dtype, tol, bias):
    x = rand(2, 3, 8, 9, dtype=dtype)
    w = rand(3, 1, 3, 2, seed=1, dtype=dtype)
    b = rand(3, seed=2, dtype=dtype) if bias else None
    got = tp._C._conv_depthwise2d(self=x.to("npu"), weight=w.to("npu"), kernel_size=[3, 2],
                                 bias=b.to("npu") if bias else None, stride=[1, 1],
                                 padding=[1, 2], dilation=[1, 1])
    want = tp._C._conv_depthwise2d(self=x, weight=w, kernel_size=[3, 2], bias=b,
                                  stride=[1, 1], padding=[1, 2], dilation=[1, 1])
    close(got, want, tol, "conv_depthwise2d")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_instance_norm(dtype, tol):
    x = rand(2, 4, 5, 6, dtype=dtype)
    w = rand(4, seed=1, dtype=dtype)
    b = rand(4, seed=2, dtype=dtype)
    got = tp.instance_norm(x.to("npu"), w.to("npu"), b.to("npu"), None, None, True, 0.1, 1e-5)
    want = tp.instance_norm(x, w, b, None, None, True, 0.1, 1e-5)
    close(got, want, tol, "instance_norm")
    # Without a scale and offset the per-instance statistic alone normalizes.
    got = tp.instance_norm(x.to("npu"), None, None, None, None, True, 0.1, 1e-5)
    want = tp.instance_norm(x, None, None, None, None, True, 0.1, 1e-5)
    close(got, want, tol, "instance_norm without affine parameters")


def test_layer_norm_backward():
    x = rand(4, 5, 6)
    w = rand(6, seed=1)
    b = rand(6, seed=2)
    dy = rand(4, 5, 6, seed=3)
    got = tp._C.layer_norm_backward(dy.to("npu"), x.to("npu"), [6], w.to("npu"), b.to("npu"),
                                    1e-5)
    want = tp._C.layer_norm_backward(dy, x, [6], w, b, 1e-5)
    for i, name in enumerate(("input", "weight", "bias")):
        close(got[i], want[i], 1e-5, f"layer_norm backward {name}")
    got = tp._C.layer_norm_backward(dy.to("npu"), x.to("npu"), [5, 6], None, None, 1e-3)
    want = tp._C.layer_norm_backward(dy, x, [5, 6], None, None, 1e-3)
    close(got[0], want[0], 1e-5, "layer_norm backward without affine parameters")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_var_mean_std_mean(dtype, tol):
    x = rand(8, 16, dtype=dtype)
    for name, fn in (("var_mean", tp.var_mean), ("std_mean", tp.std_mean)):
        got = fn(x.to("npu"))
        want = fn(x)
        close(got[0], want[0], tol, f"{name} first")
        close(got[1], want[1], tol, f"{name} second")


# -- P50: the convolution gradients and the per-instance gradient ------------

@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
def test_conv2d_non_square(dtype, tol):
    x = rand(2, 3, 8, 9, dtype=dtype)
    w = rand(4, 3, 3, 2, seed=1, dtype=dtype)
    b = rand(4, seed=2, dtype=dtype)
    got = F.conv2d(x.to("npu"), w.to("npu"), b.to("npu"), [1, 1], [1, 2], [1, 1])
    want = F.conv2d(x, w, b, [1, 1], [1, 2], [1, 1])
    close(got, want, tol, "conv2d non-square")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
def test_conv3d_non_square(dtype, tol):
    x = rand(2, 3, 6, 7, 8, dtype=dtype)
    w = rand(4, 3, 2, 3, 1, seed=1, dtype=dtype)
    close(F.conv3d(x.to("npu"), w.to("npu")), F.conv3d(x, w), tol, "conv3d non-square")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 1e-3)])
def test_conv2d_backward(dtype, tol):
    x = rand(2, 3, 8, 9, dtype=dtype)
    w = rand(4, 3, 3, 2, seed=1, dtype=dtype)
    dy = rand(2, 4, 8, 12, seed=2, dtype=dtype)
    args = ([1, 1], [1, 2], [1, 1], 1)
    close(tp._C.conv2d_grad_input(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv2d_grad_input(dy, x, w, *args), tol, "conv2d grad input")
    close(tp._C.conv2d_grad_weight(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv2d_grad_weight(dy, x, w, *args), tol, "conv2d grad weight")
    close(tp._C.conv2d_grad_bias(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv2d_grad_bias(dy, x, w, *args), tol, "conv2d grad bias")


def test_conv1d_backward():
    x = rand(2, 3, 10)
    w = rand(4, 3, 3, seed=1)
    dy = rand(2, 4, 8, seed=2)
    args = ([1], [0], [1], 1)
    close(tp._C.conv1d_grad_input(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv1d_grad_input(dy, x, w, *args), 1e-4, "conv1d grad input")
    close(tp._C.conv1d_grad_weight(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv1d_grad_weight(dy, x, w, *args), 1e-4, "conv1d grad weight")
    close(tp._C.conv1d_grad_bias(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv1d_grad_bias(dy, x, w, *args), 1e-4, "conv1d grad bias")


def test_conv3d_backward():
    x = rand(1, 2, 4, 5, 6)
    w = rand(3, 2, 2, 2, 2, seed=1)
    dy = rand(1, 3, 3, 4, 5, seed=2)
    args = ([1, 1, 1], [0, 0, 0], [1, 1, 1], 1)
    close(tp._C.conv3d_grad_input(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv3d_grad_input(dy, x, w, *args), 1e-4, "conv3d grad input")
    close(tp._C.conv3d_grad_weight(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv3d_grad_weight(dy, x, w, *args), 1e-4, "conv3d grad weight")
    close(tp._C.conv3d_grad_bias(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv3d_grad_bias(dy, x, w, *args), 1e-4, "conv3d grad bias")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
def test_conv_transpose_backward(dtype, tol):
    # A transposed convolution spreads the input over the kernel, so the
    # gradient of the input is the forward convolution of the output gradient.
    # The weight carries (C_in, C_out, k...) here, inverted against conv2d.
    x = rand(2, 3, 8, 9, dtype=dtype)
    w = rand(3, 4, 3, 2, seed=1, dtype=dtype)
    out = tp._C.conv_transpose2d(x, w, None, [2, 2], [0, 0], [0, 0], 1, [1, 1])
    dy = rand(*out.shape, seed=2, dtype=dtype)
    args = ([2, 2], [0, 0], [0, 0], 1, [1, 1])
    close(tp._C.conv_transpose2d_grad_input(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv_transpose2d_grad_input(dy, x, w, *args), tol,
          "conv_transpose2d grad input")
    close(tp._C.conv_transpose2d_grad_weight(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv_transpose2d_grad_weight(dy, x, w, *args), tol,
          "conv_transpose2d grad weight")
    close(tp._C.conv_transpose2d_grad_bias(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv_transpose2d_grad_bias(dy, x, w, *args), tol,
          "conv_transpose2d grad bias")


def test_conv_transpose1d_and_3d_backward():
    x = rand(2, 4, 10)
    w = rand(4, 6, 3, seed=1)
    out = tp._C.conv_transpose1d(x, w, None, [2], [0], [0], 1, [1])
    dy = rand(*out.shape, seed=2)
    args = ([2], [0], [0], 1, [1])
    close(tp._C.conv_transpose1d_grad_input(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv_transpose1d_grad_input(dy, x, w, *args), 1e-4,
          "conv_transpose1d grad input")
    close(tp._C.conv_transpose1d_grad_weight(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv_transpose1d_grad_weight(dy, x, w, *args), 1e-4,
          "conv_transpose1d grad weight")
    close(tp._C.conv_transpose1d_grad_bias(dy.to("npu"), x.to("npu"), w.to("npu"), *args),
          tp._C.conv_transpose1d_grad_bias(dy, x, w, *args), 1e-4,
          "conv_transpose1d grad bias")

    x3 = rand(1, 3, 5, 6, 7)
    w3 = rand(3, 4, 2, 2, 2, seed=1)
    out3 = tp._C.conv_transpose3d(x3, w3, None, [1, 1, 1], [0, 0, 0], [0, 0, 0], 1, [1, 1, 1])
    dy3 = rand(*out3.shape, seed=2)
    args3 = ([1, 1, 1], [0, 0, 0], [0, 0, 0], 1, [1, 1, 1])
    close(tp._C.conv_transpose3d_grad_input(dy3.to("npu"), x3.to("npu"), w3.to("npu"), *args3),
          tp._C.conv_transpose3d_grad_input(dy3, x3, w3, *args3), 1e-4,
          "conv_transpose3d grad input")
    close(tp._C.conv_transpose3d_grad_weight(dy3.to("npu"), x3.to("npu"), w3.to("npu"), *args3),
          tp._C.conv_transpose3d_grad_weight(dy3, x3, w3, *args3), 1e-4,
          "conv_transpose3d grad weight")
    close(tp._C.conv_transpose3d_grad_bias(dy3.to("npu"), x3.to("npu"), w3.to("npu"), *args3),
          tp._C.conv_transpose3d_grad_bias(dy3, x3, w3, *args3), 1e-4,
          "conv_transpose3d grad bias")


def test_convolution_backward():
    x = rand(2, 3, 8, 9)
    w = rand(4, 3, 3, 2, seed=1)
    dy = rand(2, 4, 8, 12, seed=2)
    args = ([4], [1, 1], [1, 2], [1, 1], False, [0, 0], 1, [True, True, True])
    got = tp._C.convolution_backward(dy.to("npu"), x.to("npu"), w.to("npu"), *args)
    want = tp._C.convolution_backward(dy, x, w, *args)
    for i, name in enumerate(("input", "weight", "bias")):
        close(got[i], want[i], 1e-4, f"convolution backward {name}")
    # A mask without the weight and bias leaves both undefined.
    got = tp._C.convolution_backward(dy.to("npu"), x.to("npu"), w.to("npu"), [4], [1, 1],
                                     [1, 2], [1, 1], False, [0, 0], 1, [True, False, False])
    close(got[0], tp._C.convolution_backward(dy, x, w, [4], [1, 1], [1, 2], [1, 1], False,
                                             [0, 0], 1, [True, False, False])[0],
          1e-4, "convolution backward input only")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_instance_norm_backward(dtype, tol):
    x = rand(2, 4, 5, 6, dtype=dtype)
    w = rand(4, seed=1, dtype=dtype)
    b = rand(4, seed=2, dtype=dtype)
    dy = rand(2, 4, 5, 6, seed=3, dtype=dtype)
    got = tp._C.instance_norm_backward(dy.to("npu"), x.to("npu"), w.to("npu"), b.to("npu"),
                                      None, None, True, 1e-5)
    want = tp._C.instance_norm_backward(dy, x, w, b, None, None, True, 1e-5)
    for i, name in enumerate(("input", "weight", "bias")):
        close(got[i], want[i], tol, f"instance_norm backward {name}")


# -- P51: the batch-normalization training surface ---------------------------

def _channel_stats(x, eps):
    """Per-channel mean and reciprocal standard deviation over every axis
    except the channel axis, accumulated in float32."""
    dims = [0] + list(range(2, x.dim()))
    flat = x.to(tp.float32)
    mean = flat.mean(dim=dims)
    var = flat.var(dim=dims, correction=0)
    return mean, (var + eps).rsqrt()


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_batch_norm_stats(dtype, tol):
    x = rand(2, 3, 4, 5, dtype=dtype)
    mean, invstd = tp.batch_norm_stats(x.to("npu"), 1e-5)
    want_mean, want_invstd = _channel_stats(x, 1e-5)
    assert mean.dtype == tp.float32 and invstd.dtype == tp.float32
    close(mean, want_mean, tol, "batch_norm_stats mean")
    close(invstd, want_invstd, tol, "batch_norm_stats invstd")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_batch_norm_elemt(dtype, tol):
    x = rand(2, 3, 4, 5, dtype=dtype)
    w = rand(3, seed=1, dtype=dtype)
    b = rand(3, seed=2, dtype=dtype)
    mean, invstd = _channel_stats(x, 1e-5)
    got = tp.batch_norm_elemt(x.to("npu"), w.to("npu"), b.to("npu"), mean.to("npu"),
                              invstd.to("npu"), 1e-5)
    shape = [1, 3, 1, 1]
    want = ((x.to(tp.float32) - mean.view(shape)) * invstd.view(shape)
            * w.to(tp.float32).view(shape) + b.to(tp.float32).view(shape)).to(dtype)
    close(got, want, tol, "batch_norm_elemt")
    # The affine parameters are optional.
    got = tp.batch_norm_elemt(x.to("npu"), None, None, mean.to("npu"), invstd.to("npu"), 1e-5)
    want = ((x.to(tp.float32) - mean.view(shape)) * invstd.view(shape)).to(dtype)
    close(got, want, tol, "batch_norm_elemt without affine parameters")


def test_batch_norm_gather_stats_with_counts():
    eps, momentum = 1e-5, 0.1
    ranks, channels = 3, 4
    tp.manual_seed(0)
    mean = tp.randn(ranks, channels)
    invstd = tp.rand(ranks, channels).add(0.5)
    counts = tp.tensor([6.0, 8.0, 10.0])
    running_mean = tp.randn(channels)
    running_var = tp.rand(channels).add(0.5)

    def reference():
        avg = [0.0] * channels
        var_n = [0.0] * channels
        n = 0.0
        for j in range(ranks):
            count = float(counts[j])
            factor = 1.0 / (n + count)
            for c in range(channels):
                m = float(mean[j][c])
                v = (1.0 / float(invstd[j][c])) ** 2 - eps
                v *= count
                var_n[c] += v + (avg[c] - m) ** 2 * n * count * factor
                avg[c] = n * factor * avg[c] + count * factor * m
            n += count
        out_mean = [avg[c] for c in range(channels)]
        out_invstd = [1.0 / ((var_n[c] / n + eps) ** 0.5) for c in range(channels)]
        rm = [(1 - momentum) * float(running_mean[c]) + momentum * avg[c]
              for c in range(channels)]
        rv = [(1 - momentum) * float(running_var[c]) + momentum * var_n[c] / (n - 1)
              for c in range(channels)]
        return out_mean, out_invstd, rm, rv

    want_mean, want_invstd, want_rm, want_rv = reference()
    rm, rv = running_mean.to("npu"), running_var.to("npu")
    got_mean, got_invstd = tp.batch_norm_gather_stats_with_counts(
        tp.randn(6, channels, 4, 5, device="npu"), mean.to("npu"), invstd.to("npu"), rm, rv,
        momentum, eps, counts.to("npu"))
    close(got_mean, tp.tensor(want_mean), 1e-5, "gather stats mean")
    close(got_invstd, tp.tensor(want_invstd), 1e-5, "gather stats invstd")
    close(rm, tp.tensor(want_rm), 1e-5, "gather stats running mean")
    close(rv, tp.tensor(want_rv), 1e-5, "gather stats running var")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_native_batch_norm_backward_training(dtype, tol):
    x = rand(2, 3, 4, 5, dtype=dtype)
    w = rand(3, seed=1, dtype=dtype)
    dy = rand(2, 3, 4, 5, seed=2, dtype=dtype)
    mean, invstd = _channel_stats(x, 1e-5)
    args = (True, 1e-5, [True, True, True])
    got = tp._C.native_batch_norm_backward(dy.to("npu"), x.to("npu"), w.to("npu"), None, None,
                                           mean.to("npu"), invstd.to("npu"), *args)
    want = tp._C.native_batch_norm_backward(dy, x, w, None, None, mean, invstd, *args)
    for i, name in enumerate(("input", "weight", "bias")):
        close(got[i], want[i], tol, f"batch_norm backward {name}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_native_batch_norm_backward_evaluation(dtype, tol):
    x = rand(2, 3, 4, 5, dtype=dtype)
    w = rand(3, seed=1, dtype=dtype)
    dy = rand(2, 3, 4, 5, seed=2, dtype=dtype)
    rm = rand(3, seed=3, dtype=dtype)
    rv = rand(3, seed=4, dtype=dtype).abs().add(0.5)
    args = (False, 1e-5, [True, False, False])
    got = tp._C.native_batch_norm_backward(dy.to("npu"), x.to("npu"), w.to("npu"),
                                           rm.to("npu"), rv.to("npu"), None, None, *args)
    want = tp._C.native_batch_norm_backward(dy, x, w, rm, rv, None, None, *args)
    close(got[0], want[0], tol, "batch_norm backward evaluation input")


# -- P52: the distributed batch-normalization backward ------------------------

def _channel_shape(x):
    """The broadcast shape of a per-channel vector against ``x``."""
    return [1, x.size(1)] + [1] * (x.dim() - 2)


def _bn_backward_sums(dy, x, mean, invstd):
    """Channel sums of the gradient and of the gradient times the centred
    input, accumulated in float64."""
    dims = [0] + list(range(2, x.dim()))
    centred = x.to(tp.float64) - mean.to(tp.float64).view(_channel_shape(x))
    g = dy.to(tp.float64)
    return g.sum(dim=dims), (g * centred).sum(dim=dims)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_batch_norm_backward_reduce(dtype, tol):
    x = rand(2, 3, 4, 5, dtype=dtype)
    dy = rand(2, 3, 4, 5, seed=1, dtype=dtype)
    w = rand(3, seed=2, dtype=dtype)
    mean, invstd = _channel_stats(x, 1e-5)
    got = tp._C.batch_norm_backward_reduce(dy.to("npu"), x.to("npu"), mean.to("npu"),
                                           invstd.to("npu"), w.to("npu"), True, True, True)
    want_sum, want_sum_xmu = _bn_backward_sums(dy, x, mean, invstd)
    close(got[0], want_sum, tol, "batch_norm_backward_reduce sum_dy")
    close(got[1], want_sum_xmu, tol, "batch_norm_backward_reduce sum_dy_xmu")
    close(got[2], (want_sum * invstd.to(tp.float64)), tol,
          "batch_norm_backward_reduce grad_weight")
    close(got[3], want_sum, tol, "batch_norm_backward_reduce grad_bias")

    # A cleared mask leaves that result undefined.
    partial = tp._C.batch_norm_backward_reduce(dy.to("npu"), x.to("npu"), mean.to("npu"),
                                               invstd.to("npu"), w.to("npu"), False, False,
                                               True)
    assert not partial[0].defined() and not partial[1].defined()
    assert not partial[2].defined()
    close(partial[3], want_sum, tol, "batch_norm_backward_reduce grad_bias alone")

    # The parameter gradients do not read an affine weight, so it may be left
    # out.
    got = tp._C.batch_norm_backward_reduce(dy.to("npu"), x.to("npu"), mean.to("npu"),
                                           invstd.to("npu"), None, True, True, True)
    close(got[2], (want_sum * invstd.to(tp.float64)), tol,
          "batch_norm_backward_reduce grad_weight without a weight")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_batch_norm_backward_elemt(dtype, tol):
    x = rand(2, 3, 4, 5, dtype=dtype)
    dy = rand(2, 3, 4, 5, seed=1, dtype=dtype)
    w = rand(3, seed=2, dtype=dtype)
    mean, invstd = _channel_stats(x, 1e-5)
    want_sum, want_sum_xmu = _bn_backward_sums(dy, x, mean, invstd)
    total = x.numel() // x.size(1)
    count = tp.tensor([total], dtype=tp.int64)
    shape = _channel_shape(x)
    m = mean.to(tp.float64).view(shape)
    v = invstd.to(tp.float64).view(shape)
    base = (dy.to(tp.float64) - want_sum.view(shape) / total
            - (x.to(tp.float64) - m) * v * v * want_sum_xmu.view(shape) / total)
    sums = (want_sum.to(tp.float32), want_sum_xmu.to(tp.float32))
    got = tp._C.batch_norm_backward_elemt(dy.to("npu"), x.to("npu"), mean.to("npu"),
                                          invstd.to("npu"), w.to("npu"),
                                          sums[0].to("npu"), sums[1].to("npu"),
                                          count.to("npu"))
    close(got, (base * (w.to(tp.float64).view(shape) * v)).to(dtype), tol,
          "batch_norm_backward_elemt")

    # Without an affine weight the gradient is scaled by invstd alone.
    got = tp._C.batch_norm_backward_elemt(dy.to("npu"), x.to("npu"), mean.to("npu"),
                                          invstd.to("npu"), None, sums[0].to("npu"),
                                          sums[1].to("npu"), count.to("npu"))
    close(got, (base * v).to(dtype), tol, "batch_norm_backward_elemt without a weight")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_embedding_backward(dtype, tol):
    grad = rand(5, 4, 3, seed=1, dtype=dtype)
    indices = tp.tensor([[0, 2], [4, 1], [3, 3]], dtype=tp.int64)
    got = tp._C.embedding_backward(grad.to("npu"), indices.to("npu"), 6, -1, False, False)
    want = tp._C.embedding_backward(grad, indices, 6, -1, False, False)
    close(got, want, tol, "embedding_backward")
    # Entries named by identical indices accumulate.
    indices = tp.tensor([1, 1, 4], dtype=tp.int64)
    got = tp._C.embedding_backward(grad.to("npu"), indices.to("npu"), 6, -1, False, False)
    want = tp._C.embedding_backward(grad, indices, 6, -1, False, False)
    close(got, want, tol, "embedding_backward duplicate indices")


# -- P53: the unfold and multilabel-margin gradients --------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("dim,size,step", [(1, 3, 1), (1, 3, 2), (2, 2, 1), (1, 4, 4)])
def test_unfold_backward(dtype, tol, dim, size, step):
    input_sizes = [3, 7, 4]
    count = (input_sizes[dim] - size) // step + 1
    grad_shape = list(input_sizes)
    grad_shape[dim] = count
    grad = rand(*grad_shape, seed=1, dtype=dtype)
    got = tp._C.unfold_backward(grad.to("npu"), input_sizes, dim, size, step)
    want = tp._C.unfold_backward(grad, input_sizes, dim, size, step)
    close(got, want, tol, f"unfold_backward dim={dim} size={size} step={step}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_multilabel_margin_loss_forward(dtype, tol, reduction):
    scores = rand(4, 6, seed=1, dtype=dtype)
    target = tp.tensor([[0, 3, -1, -1, -1, -1],
                        [1, -1, -1, -1, -1, -1],
                        [5, 2, 4, -1, -1, -1],
                        [0, 1, 2, 3, 4, 5]], dtype=tp.int64)
    got_out, got_ist = tp._C.multilabel_margin_loss_forward(
        scores.to("npu"), target.to("npu"), reduction)
    want_out, want_ist = tp._C.multilabel_margin_loss_forward(scores, target, reduction)
    close(got_out, want_out, tol, "multilabel_margin_loss_forward output")
    close(got_ist, want_ist, tol, "multilabel_margin_loss_forward is_target")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_multilabel_margin_loss_forward_vector(dtype, tol):
    scores = rand(6, seed=3, dtype=dtype)
    target = tp.tensor([2, -1, -1, -1, -1, -1], dtype=tp.int32)
    got = tp._C.multilabel_margin_loss_forward(scores.to("npu"), target.to("npu"), 0)
    want = tp._C.multilabel_margin_loss_forward(scores, target, 0)
    close(got[0], want[0], tol, "multilabel_margin_loss_forward vector output")
    close(got[1], want[1], tol, "multilabel_margin_loss_forward vector is_target")


# -- P54: the chunk join and the writing scan forms --------------------------

def _chunk_cat_host(tensors, num_chunks):
    """Split every tensor along the leading axis and join the pieces."""
    pieces = []
    for t in tensors:
        rows = t.size(0)
        padded = (rows + num_chunks - 1) // num_chunks * num_chunks
        if padded != rows:
            filler = tp.zeros([padded - rows] + list(t.shape[1:]), dtype=t.dtype)
            t = tp.cat([t, filler], dim=0)
        pieces.append(t.reshape([num_chunks, -1]))
    return tp.cat(pieces, dim=1)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_chunk_cat(dtype, tol):
    parts = [rand(7, 4, seed=1, dtype=dtype), rand(5, 4, seed=2, dtype=dtype),
             rand(3, 4, seed=3, dtype=dtype)]
    got = tp._C._chunk_cat([p.to("npu") for p in parts], 0, 3)
    close(got, _chunk_cat_host(parts, 3), tol, "_chunk_cat")
    # A split count larger than the axis still pads each piece out to one row.
    flat = [rand(4, seed=4, dtype=dtype), rand(2, seed=5, dtype=dtype)]
    got = tp._C._chunk_cat([p.to("npu") for p in flat], 0, 5)
    close(got, _chunk_cat_host(flat, 5), tol, "_chunk_cat padded pieces")


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("dim", [0, 1])
def test_cummaxmin_helper(dtype, tol, dim):
    x = rand(4, 6, seed=1, dtype=dtype)
    for helper, op in (("_cummax_helper", "cummax"), ("_cummin_helper", "cummin")):
        values = tp.zeros(list(x.shape), dtype=dtype)
        indices = tp.zeros(list(x.shape), dtype=tp.int64)
        dv = values.to("npu")
        di = indices.to("npu")
        getattr(tp._C, helper)(x.to("npu"), dv, di, dim)
        want_values, want_indices = getattr(tp, op)(x, dim)
        close(dv, want_values, tol, f"{helper} values dim={dim}")
        close(di, want_indices, 0, f"{helper} indices dim={dim}")


# -- P55: the named singular-value form, the overrideable convolution and the
# unchecked index write ------------------------------------------------------

@pytest.mark.parametrize("full_matrices", [False, True])
def test_linalg_svd(full_matrices):
    x = rand(6, 4, seed=1)
    u, s, vh = tp.linalg_svd(x.to("npu"), full_matrices=full_matrices)
    uc, sc, vhc = tp.linalg_svd(x, full_matrices=full_matrices)
    assert tuple(u.shape) == tuple(uc.shape)
    assert tuple(vh.shape) == tuple(vhc.shape)
    close(s, sc, 1e-4, "linalg_svd singular values")
    k = s.shape[-1]
    rebuilt = u[..., :k].matmul(tp.diag(s)).matmul(vh[..., :k, :])
    close(rebuilt, x, 1e-4, "linalg_svd reconstruction")
    close(tp.linalg_svdvals(x.to("npu")), tp.linalg_svdvals(x), 1e-4,
          "linalg_svdvals")


def test_linalg_svd_values_only():
    x = rand(5, 3, seed=2)
    got = tp._C._linalg_svd(x.to("npu"), False, False, driver=None)
    want = tp._C._linalg_svd(x, False, False, driver=None)
    for g, w, name in ((got[0], want[0], "U"), (got[1], want[1], "S"),
                       (got[2], want[2], "Vh")):
        assert tuple(g.shape) == tuple(w.shape), (name, tuple(g.shape), tuple(w.shape))
    close(got[1], want[1], 1e-4, "linalg_svd values only")


def test_linalg_svd_driver_is_host_only():
    x = rand(4, 3, seed=3)
    with pytest.raises(RuntimeError):
        tp.linalg_svd(x.to("npu"), driver="gesvd")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_convolution_overrideable(dtype, tol):
    x = rand(2, 3, 7, 9, dtype=dtype)
    w = rand(4, 3, 3, 3, seed=1, dtype=dtype)
    b = rand(4, seed=2, dtype=dtype)
    args = ([1, 2], [1, 0], [1, 1], False, [], 1)
    got = tp._C.convolution_overrideable(x.to("npu"), w.to("npu"), b.to("npu"), *args)
    want = tp._C.convolution_overrideable(x, w, b, *args)
    close(got, want, tol, "convolution_overrideable")
    # The rank-agnostic entry agrees with the plain convolution it stands in for.
    close(got, tp.convolution(x.to("npu"), w.to("npu"), b.to("npu"), [1, 2], [1, 0],
                              [1, 1], False, [], 1), tol, "convolution_overrideable plain")


@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("unsafe", [False, True])
def test_index_put_impl(accumulate, unsafe):
    base = rand(4, 5, seed=1)
    rows = tp.tensor([0, 2, 3])
    vals = rand(3, 5, seed=2)
    dn = base.to("npu")
    got = tp._C._index_put_impl_(dn, [rows.to("npu")], vals.to("npu"), accumulate, unsafe)
    want = tp._C._index_put_impl_(base.clone(), [rows], vals, accumulate, unsafe)
    assert got.device.type == "npu"
    close(dn, want, 1e-5, "index_put_impl")

    pair = rand(3, 5, seed=3)
    first = tp.tensor([0, 1, 3])
    second = tp.tensor([1, 3, 4])
    dn = base.to("npu")
    tp._C._index_put_impl_(dn, [first.to("npu"), second.to("npu")],
                           pair.to("npu"), accumulate, unsafe)
    want = tp._C._index_put_impl_(base.clone(), [first, second], pair, accumulate, unsafe)
    close(dn, want, 1e-5, "index_put_impl pair of indices")


# -- P56: the randomized relu and its recorded slopes ------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_rrelu_with_noise_training(dtype, tol):
    lower, upper = 0.125, 0.25
    x = rand(6, 8, seed=1, dtype=dtype)
    noise = tp.zeros(list(x.shape), dtype=dtype).to("npu")
    got = tp._C.rrelu_with_noise(x.to("npu"), noise, lower, upper, True, None)
    close(got, x.mul(noise.cpu()), tol, "rrelu_with_noise training output")
    xs = x.cpu().to(tp.float64).reshape(-1).tolist()
    ns = noise.cpu().to(tp.float64).reshape(-1).tolist()
    for xi, ni in zip(xs, ns):
        if xi > 0:
            assert abs(ni - 1.0) <= tol, (xi, ni)
        else:
            assert lower - tol <= ni <= upper + tol, (xi, ni)
    # The draw varies across the non-positive elements.
    negative = {round(n, 3) for x_i, n in zip(xs, ns) if x_i <= 0}
    assert len(negative) > 1


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_rrelu_with_noise_eval(dtype, tol):
    lower, upper = 0.2, 0.4
    x = rand(5, 7, seed=2, dtype=dtype)
    noise = tp.zeros(list(x.shape), dtype=dtype).to("npu")
    got = tp._C.rrelu_with_noise(x.to("npu"), noise, lower, upper, False, None)
    want = tp.nn.functional.leaky_relu(x, (lower + upper) / 2)
    close(got, want, tol, "rrelu_with_noise evaluation output")
    # The evaluation form never touches the buffer the caller passed.
    assert noise.abs().max().item() == 0


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_rrelu_with_noise_backward(dtype, tol):
    lower, upper = 0.125, 0.25
    x = rand(6, 8, seed=3, dtype=dtype)
    dy = rand(6, 8, seed=4, dtype=dtype)
    dn = tp.zeros(list(x.shape), dtype=dtype).to("npu")
    tp._C.rrelu_with_noise(x.to("npu"), dn, lower, upper, True, None)
    noise = dn.cpu()
    got = tp._C.rrelu_with_noise_backward(dy.to("npu"), x.to("npu"), dn, lower, upper,
                                          True, False)
    want = tp._C.rrelu_with_noise_backward(dy, x, noise, lower, upper, True, False)
    close(got, want, tol, "rrelu_with_noise_backward training")

    got = tp._C.rrelu_with_noise_backward(dy.to("npu"), x.to("npu"), dn, lower, upper,
                                          False, False)
    want = tp._C.rrelu_with_noise_backward(dy, x, noise, lower, upper, False, False)
    close(got, want, tol, "rrelu_with_noise_backward evaluation")


def test_rrelu_with_noise_inplace():
    x = rand(4, 6, seed=5)
    want = tp._C.rrelu_with_noise(x, tp.zeros(4, 6), 0.125, 0.25, False, None)
    dn = x.to("npu")
    dn_noise = tp.zeros(4, 6).to("npu")
    got = tp._C.rrelu_with_noise_(dn, dn_noise, 0.125, 0.25, False, None)
    assert got.device.type == "npu"
    close(dn, want, 1e-5, "rrelu_with_noise_ in place")
    close(dn_noise, tp.zeros(4, 6), 1e-6, "rrelu_with_noise_ noise untouched")


def test_rrelu_training_autograd():
    lower, upper = 0.125, 1.0 / 3.0
    x = rand(6, 8, seed=6)
    dn = x.to("npu").requires_grad_(True)
    F.rrelu(dn, lower, upper, True).sum().backward()
    grad = dn.grad
    assert grad.device.type == "npu"
    values = grad.cpu().to(tp.float64).reshape(-1).tolist()
    for value in values:
        assert abs(value - 1.0) <= 1e-4 or lower - 1e-4 <= value <= upper + 1e-4, value
    close(F.rrelu(x.to("npu"), lower, upper, False),
          F.leaky_relu(x, (lower + upper) / 2), 1e-5, "rrelu evaluation")


# -- P57: the mixed-precision gradient scan --------------------------------

@pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
def test_amp_non_finite_check_and_unscale_finite(dtype):
    grads = [rand(4, 5, seed=1, dtype=dtype), rand(3, 7, seed=2, dtype=dtype),
             rand(2, 2, 2, seed=3, dtype=dtype)]
    inv_scale = 0.5
    npu_grads = [g.to("npu") for g in grads]
    found_inf = tp.zeros(1).to("npu")
    tp._C._amp_foreach_non_finite_check_and_unscale_(
        npu_grads, found_inf, tp.tensor(inv_scale).to("npu"))
    for got, want in zip(npu_grads, grads):
        close(got, want.mul(inv_scale), 1e-4, "unscaled gradient")
    assert found_inf.abs().max().item() == 0


def test_amp_non_finite_check_and_unscale_raises_flag():
    finite = rand(4, 4, seed=1)
    bad = tp.tensor([[float("inf"), 1.0], [2.0, 3.0]])
    nan = tp.tensor([[1.0, float("nan")], [0.0, 0.0]])
    npu_grads = [finite.to("npu"), bad.to("npu"), nan.to("npu")]
    found_inf = tp.zeros(1).to("npu")
    tp._C._amp_foreach_non_finite_check_and_unscale_(
        npu_grads, found_inf, tp.tensor(0.5).to("npu"))
    assert found_inf.item() == 1.0
    # Tensors that hold a non-finite value are not unscaled.
    assert npu_grads[1][0, 0].isinf().item()
    assert npu_grads[1][1, 0].item() == 2.0
    assert npu_grads[2][0, 1].isnan().item()


def test_amp_non_finite_check_and_unscale_host_fallback():
    grads = [rand(3, 3, seed=4), rand(5, seed=5)]
    want = [g.mul(0.25) for g in grads]
    found_inf = tp.zeros(1)
    tp._C._amp_foreach_non_finite_check_and_unscale_(
        grads, found_inf, tp.tensor(0.25))
    for got, expected in zip(grads, want):
        err = (got - expected).abs().max().item()
        assert err <= 1e-6, ("host unscale", err)
    assert found_inf.item() == 0.0


# -- P58: the flattened diagonal and the scaled logarithm -------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_diagflat(dtype, tol):
    x = rand(3, 4, seed=1, dtype=dtype)
    close(tp.diagflat(x.to("npu")), tp.diagflat(x), tol, "diagflat matrix")
    v = rand(5, seed=2, dtype=dtype)
    for offset in (-2, -1, 0, 1, 3):
        close(tp.diagflat(v.to("npu"), offset), tp.diagflat(v, offset), tol,
              f"diagflat offset={offset}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_xlogy(dtype, tol):
    a = rand(4, 5, seed=3, dtype=dtype)
    b = tp.rand(4, 5).add(0.5).to(dtype)
    an, bn = a.to("npu"), b.to("npu")
    close(tp.xlogy(an, bn), tp.xlogy(a, b), tol, "xlogy tensor")
    close(tp.xlogy(2.0, bn), tp.xlogy(2.0, b), tol, "xlogy scalar self")
    close(tp.xlogy(an, 2.0), tp.xlogy(a, 2.0), tol, "xlogy scalar other")

    got = an.clone()
    got.xlogy_(bn)
    close(got, a.xlogy(b), tol, "xlogy_ tensor")
    got = an.clone()
    got.xlogy_(2.0)
    close(got, a.xlogy(2.0), tol, "xlogy_ scalar other")


def test_xlogy_broadcast_and_zero():
    a = tp.tensor([[0.0], [1.0], [2.0]])
    b = tp.tensor([[90.0, 2.0, 0.5, 1.0]])
    close(tp.xlogy(a.to("npu"), b.to("npu")), tp.xlogy(a, b), 1e-5,
          "xlogy broadcast with a zero multiplier")


# -- P59: the adaptive maximum pool gradient from reported positions --------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_adaptive_max_pool2d_with_indices_backward(dtype, tol):
    x = rand(2, 3, 17, 19, seed=1, dtype=dtype)
    _, indices = tp.adaptive_max_pool2d_with_indices(x, [7, 9])
    dy = rand(2, 3, 7, 9, seed=2, dtype=dtype)
    want = tp.adaptive_max_pool2d_with_indices_backward(dy, x, [7, 9], indices)
    got = tp.adaptive_max_pool2d_with_indices_backward(
        dy.to("npu"), x.to("npu"), [7, 9], indices.to("npu"))
    close(got, want, tol, "adaptive_max_pool2d_with_indices_backward")


# -- P60: the gradient of unpooling -----------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_max_unpool2d_backward(dtype, tol):
    x = rand(2, 3, 9, 9, seed=1, dtype=dtype)
    _, indices = tp.max_pool2d_with_indices(x, 2, 2)
    dy = rand(2, 3, 9, 9, seed=2, dtype=dtype)
    want = tp.max_unpool2d_backward(dy, indices, [9, 9])
    got = tp.max_unpool2d_backward(dy.to("npu"), indices.to("npu"), [9, 9])
    close(got, want, tol, "max_unpool2d_backward")

    # the unbatched form pools a single plane
    x3 = rand(3, 7, 7, seed=3, dtype=dtype)
    _, idx3 = tp.max_pool2d_with_indices(x3, 2, 2)
    dy3 = rand(3, 7, 7, seed=4, dtype=dtype)
    close(tp.max_unpool2d_backward(dy3.to("npu"), idx3.to("npu"), [7, 7]),
          tp.max_unpool2d_backward(dy3, idx3, [7, 7]), tol, "max_unpool2d_backward 3d")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_max_unpool3d_backward(dtype, tol):
    x = rand(1, 2, 5, 6, 7, seed=5, dtype=dtype)
    _, indices = tp.max_pool3d_with_indices(x, 2, 2)
    dy = rand(1, 2, 5, 6, 7, seed=6, dtype=dtype)
    want = tp.max_unpool3d_backward(dy, indices, [5, 6, 7])
    got = tp.max_unpool3d_backward(dy.to("npu"), indices.to("npu"), [5, 6, 7])
    close(got, want, tol, "max_unpool3d_backward")


# -- P61: the stateless batch-normalization gradient ------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("training", [True, False])
def test_batch_norm_backward(dtype, tol, training):
    x = rand(2, 4, 3, 5, seed=1, dtype=dtype)
    weight = rand(4, seed=2, dtype=dtype)
    running_mean = rand(4, seed=3, dtype=dtype)
    running_var = rand(4, seed=4, dtype=dtype).abs().add(0.5)
    dy = rand(2, 4, 3, 5, seed=5, dtype=dtype)
    want = tp.batch_norm_backward(dy, x, weight, running_mean, running_var, training, 1e-5)
    got = tp.batch_norm_backward(dy.to("npu"), x.to("npu"), weight.to("npu"),
                                 running_mean.to("npu"), running_var.to("npu"),
                                 training, 1e-5)
    for i, name in enumerate(("grad_input", "grad_weight", "grad_bias")):
        close(got[i], want[i], tol, f"batch_norm_backward {name} training={training}")


@pytest.mark.parametrize("training", [True, False])
def test_batch_norm_backward_without_weight(training):
    x = rand(2, 3, 4, 4, seed=6)
    running_mean = tp.zeros(3)
    running_var = tp.ones(3)
    dy = rand(2, 3, 4, 4, seed=7)
    got = tp.batch_norm_backward(dy.to("npu"), x.to("npu"), None,
                                 running_mean.to("npu"), running_var.to("npu"),
                                 training, 1e-5)
    assert got[0].device.type == "npu"
    assert not got[1].defined() and not got[2].defined()
    close(got[0], tp.batch_norm_backward(dy, x, None, running_mean, running_var,
                                         training, 1e-5)[0], 1e-4,
          "batch_norm_backward grad_input without weight")


def test_batch_norm_backward_3d():
    x = rand(2, 3, 9, 7, 5, seed=8)
    weight = rand(3, seed=9)
    dy = rand(2, 3, 9, 7, 5, seed=10)
    want = tp.batch_norm_backward(dy, x, weight, None, None, True, 1e-5)
    got = tp.batch_norm_backward(dy.to("npu"), x.to("npu"), weight.to("npu"),
                                 None, None, True, 1e-5)
    for i, name in enumerate(("grad_input", "grad_weight", "grad_bias")):
        close(got[i], want[i], 1e-4, f"batch_norm_backward 5d {name}")


# -- P62: copies between the entries of two lists ---------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_foreach_copy(dtype, tol):
    src = [rand(3, seed=1, dtype=dtype), rand(2, 4, seed=2, dtype=dtype),
           rand(5, seed=3, dtype=dtype)]
    dst = [tp.zeros(3, dtype=dtype), tp.zeros(2, 4, dtype=dtype),
           tp.zeros(5, dtype=dtype)]
    want = tp._foreach_copy(dst, src, False)
    got = tp._foreach_copy([d.to("npu") for d in dst], [s.to("npu") for s in src], False)
    for i in range(len(src)):
        assert got[i].dtype == want[i].dtype
        close(got[i], want[i], tol, f"_foreach_copy entry {i}")

    dev_dst = [d.to("npu") for d in dst]
    tp._foreach_copy_(dev_dst, [s.to("npu") for s in src], False)
    for i in range(len(src)):
        close(dev_dst[i], src[i], tol, f"_foreach_copy_ entry {i}")


def test_foreach_copy_cast_and_broadcast():
    dst = [tp.zeros(4, dtype=tp.float16), tp.zeros(2, 3, dtype=tp.float16)]
    src = [tp.randn(4), tp.randn(1, 3)]
    dev_dst = [d.to("npu") for d in dst]
    tp._foreach_copy_(dev_dst, [s.to("npu") for s in src], False)
    assert dev_dst[0].dtype == tp.float16 and dev_dst[1].dtype == tp.float16
    close(dev_dst[0], src[0].to(tp.float16), 4e-3, "_foreach_copy_ cast")
    close(dev_dst[1], src[1].expand(2, 3).to(tp.float16), 4e-3,
          "_foreach_copy_ broadcast")


# -- P63: the cholesky surface and the three-wide product --------------------

def spd(*batch, n=4, seed=0, dtype=tp.float32):
    """A well-conditioned symmetric positive-definite matrix batch."""
    a = rand(*batch, n, n, seed=seed, dtype=dtype) * 0.3
    return a @ a.transpose(-1, -2) + tp.eye(n, dtype=dtype) * float(n)


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky(dtype, tol, upper):
    matrix = spd(2, dtype=dtype)
    want = tp.cholesky(matrix, upper)
    got = tp.cholesky(matrix.to("npu"), upper)
    close(got, want, tol, f"cholesky upper={upper}")


@pytest.mark.parametrize("upper", [False, True])
def test_linalg_cholesky_ex(upper):
    matrix = spd(3)
    want = tp.linalg_cholesky_ex(matrix, upper=upper, check_errors=True)
    got = tp.linalg_cholesky_ex(matrix.to("npu"), upper=upper, check_errors=True)
    close(got[0], want[0], 1e-4, "linalg_cholesky_ex factor")
    assert got[1].device.type == "npu"
    assert got[1].dtype == tp.int32
    assert tuple(got[1].shape) == tuple(want[1].shape)
    assert got[1].cpu().abs().max().item() == 0


def test_linalg_cholesky_ex_reports_failure():
    bad = -tp.eye(4)
    want = tp.linalg_cholesky_ex(bad, upper=False, check_errors=False)
    got = tp.linalg_cholesky_ex(bad.to("npu"), upper=False, check_errors=False)
    assert got[1].device.type == "npu"
    assert got[1].dtype == tp.int32
    assert got[1].cpu().item() == want[1].item() > 0


@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve(upper):
    matrix = spd(2)
    factor = tp.cholesky(matrix, upper)
    rhs = rand(2, 4, 3, seed=11)
    want = tp.cholesky_solve(rhs, factor, upper)
    got = tp.cholesky_solve(rhs.to("npu"), factor.to("npu"), upper)
    close(got, want, 1e-4, f"cholesky_solve upper={upper}")


def test_cholesky_solve_broadcast_rhs():
    matrix = spd(2)
    factor = tp.cholesky(matrix, False)
    rhs = rand(4, 3, seed=12)
    want = tp.cholesky_solve(rhs, factor, False)
    got = tp.cholesky_solve(rhs.to("npu"), factor.to("npu"), False)
    close(got, want, 1e-4, "cholesky_solve with a broadcast right-hand side")


@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_inverse(upper):
    matrix = spd(2)
    factor = tp.cholesky(matrix, upper)
    want = tp.cholesky_inverse(factor, upper)
    got = tp.cholesky_inverse(factor.to("npu"), upper)
    close(got, want, 1e-4, f"cholesky_inverse upper={upper}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_cross(dtype, tol):
    for shape, dims in (((3, 4, 5), (0, -3)), ((4, 5, 3), (2, -1))):
        a = rand(*shape, seed=13, dtype=dtype)
        b = rand(*shape, seed=14, dtype=dtype)
        for dim in dims:
            want = tp.cross(a, b, dim)
            got = tp.cross(a.to("npu"), b.to("npu"), dim)
            close(got, want, tol, f"cross{shape} dim={dim}")


def test_cross_broadcast_and_default_axis():
    a = rand(4, 5, 3, seed=15)
    b = rand(1, 5, 3, seed=16)
    close(tp.cross(a.to("npu"), b.to("npu"), -1), tp.cross(a, b, -1), 1e-4,
          "cross with a broadcast operand")
    close(tp.cross(a.to("npu"), a.to("npu")), tp.cross(a, a), 1e-4,
          "cross on the implicit axis")


# -- P64: matrix powers ------------------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("n", [0, 1, 2])
def test_matrix_power(dtype, tol, n):
    base = rand(2, 4, 4, seed=17, dtype=dtype) * 0.5
    want = tp.matrix_power(base, n)
    got = tp.matrix_power(base.to("npu"), n)
    close(got, want, tol, f"matrix_power n={n}")


@pytest.mark.parametrize("n", [3, 5, -1, -2])
def test_matrix_power_exponents(n):
    base = rand(4, 4, seed=18) * 0.5 + tp.eye(4)
    want = tp.matrix_power(base, n)
    got = tp.matrix_power(base.to("npu"), n)
    close(got, want, 1e-4, f"matrix_power n={n}")


def test_linalg_matrix_power():
    base = rand(3, 5, 5, seed=19) * 0.4
    want = tp.linalg_matrix_power(base, 3)
    got = tp.linalg_matrix_power(base.to("npu"), 3)
    close(got, want, 1e-4, "linalg_matrix_power")


# -- P65: contractions and products of two operands --------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_outer(dtype, tol):
    a = rand(7, seed=20, dtype=dtype)
    b = rand(5, seed=21, dtype=dtype)
    want = tp.outer(a, b)
    got = tp.outer(a.to("npu"), b.to("npu"))
    close(got, want, tol, "outer")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_inner(dtype, tol):
    for lhs, rhs in (((7,), (7,)), ((3, 7), (2, 7)), ((2, 3, 7), (5, 7))):
        a = rand(*lhs, seed=22, dtype=dtype)
        b = rand(*rhs, seed=23, dtype=dtype)
        want = tp.inner(a, b)
        got = tp.inner(a.to("npu"), b.to("npu"))
        close(got, want, tol, f"inner {lhs}x{rhs}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_kron(dtype, tol):
    for lhs, rhs in (((7,), (5,)), ((2, 3), (4, 5)), ((2, 3), (4, 5, 6)),
                     ((2, 3, 2), (3, 2, 2))):
        a = rand(*lhs, seed=24, dtype=dtype)
        b = rand(*rhs, seed=25, dtype=dtype)
        want = tp.kron(a, b)
        got = tp.kron(a.to("npu"), b.to("npu"))
        close(got, want, tol, f"kron {lhs}x{rhs}")


# -- P66: differences along an axis and quarter turns ------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_diff(dtype, tol):
    x = rand(4, 5, 6, seed=26, dtype=dtype)
    for dim in (0, 1, 2, -1):
        for n in (1, 2, 4):
            want = tp.diff(x, n, dim)
            got = tp.diff(x.to("npu"), n, dim)
            close(got, want, tol, f"diff n={n} dim={dim}")


def test_diff_zero_and_extra_samples():
    x = rand(3, 4, seed=27)
    close(tp.diff(x.to("npu"), 0, 0), tp.diff(x, 0, 0), 1e-4, "diff n=0")
    prepend = rand(1, 4, seed=28)
    append = rand(2, 4, seed=29)
    want = tp.diff(x, 2, 0, prepend, append)
    got = tp.diff(x.to("npu"), 2, 0, prepend.to("npu"), append.to("npu"))
    close(got, want, 1e-4, "diff with prepend and append")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_rot90(dtype, tol):
    x = rand(3, 4, 5, seed=30, dtype=dtype)
    for k in (0, 1, 2, 3, -1):
        for dims in ([0, 1], [1, 2], [2, 0]):
            want = tp.rot90(x, k, dims)
            got = tp.rot90(x.to("npu"), k, dims)
            close(got, want, tol, f"rot90 k={k} dims={dims}")


# -- P67: NaN-skipping mean --------------------------------------------------

def close_nan(actual, expected, tol=1e-4, name="value"):
    """Compare two real tensors, treating the not-a-number positions as data."""
    assert actual.device.type == "npu", actual.device
    got = actual.cpu().to(tp.float64)
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))
    assert int(got.isnan().sum().item()) == int(want.isnan().sum().item()), (
        f"{name}: different number of not-a-number entries")
    live = want.isnan().logical_not()
    if int(live.sum().item()) == 0:
        return
    err = (got - want).abs().masked_fill(live.logical_not(), 0.0).max().item()
    scale = want.masked_fill(live.logical_not(), 0.0).abs().max().item()
    assert err <= tol or (scale > 0 and err / scale <= tol), (
        f"{name}: max error {err} on scale {scale} (tolerance {tol})")


def holes(*shape, seed=31, ratio=0.3):
    tp.manual_seed(seed)
    return tp.randn(*shape).lt(ratio)


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_nanmean(dtype, tol):
    x = rand(4, 5, 6, seed=32, dtype=dtype)
    x = x.masked_fill(holes(4, 5, 6, seed=33), float("nan"))
    for dim, keepdim in ((None, False), (None, True), (0, False), (1, True), (-1, False)):
        want = tp.nanmean(x, dim, keepdim)
        got = tp.nanmean(x.to("npu"), dim, keepdim)
        close_nan(got, want, tol, f"nanmean dim={dim} keepdim={keepdim}")


def test_nanmean_all_holes_and_dtype_override():
    x = rand(3, 4, seed=34)
    rows = tp.tensor([0.0, 1.0, 0.0]).reshape(3, 1).expand(3, 4).to(tp.bool)
    x = x.masked_fill(rows, float("nan"))
    close_nan(tp.nanmean(x.to("npu"), 1), tp.nanmean(x, 1), 1e-4, "nanmean NaN-only row")
    want = tp.nanmean(x, 1, dtype=tp.float16)
    got = tp.nanmean(x.to("npu"), 1, dtype=tp.float16)
    assert got.dtype == want.dtype, (got.dtype, want.dtype)
    close_nan(got, want, 4e-3, "nanmean with a pinned dtype")


# -- P68: broadcast lists and Vandermonde tables -----------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_broadcast_tensors(dtype, tol):
    a = rand(3, 1, seed=35, dtype=dtype)
    b = rand(4, seed=36, dtype=dtype)
    want = tp.broadcast_tensors(a, b)
    got = tp.broadcast_tensors(a.to("npu"), b.to("npu"))
    assert len(got) == len(want)
    for i, (g, w) in enumerate(zip(got, want)):
        close(g, w, tol, f"broadcast_tensors[{i}]")
    # A stretched axis repeats through a zero stride; a source that already
    # has the common shape keeps its own layout.
    assert got[0].stride(1) == 0 and got[1].stride(0) == 0
    c = rand(3, 4, seed=37, dtype=dtype)
    same = tp.broadcast_tensors(c.to("npu"))
    assert len(same) == 1 and tuple(same[0].shape) == (3, 4)
    close(same[0], c, tol, "broadcast_tensors with one operand")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_vander(dtype, tol):
    x = rand(7, seed=38, dtype=dtype).mul(1.2)
    for n in (None, 0, 1, 4):
        for increasing in (False, True):
            want = tp.vander(x, n, increasing=increasing)
            got = tp.vander(x.to("npu"), n, increasing=increasing)
            close(got, want, tol, f"vander n={n} increasing={increasing}")
    close(tp.linalg_vander(x.to("npu"), N=3), tp.linalg_vander(x, N=3), tol,
          "linalg_vander")


# -- P69: scattering into a slice and block diagonals ------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_select_scatter(dtype, tol):
    shape = (4, 5, 6)
    x = rand(*shape, seed=39, dtype=dtype)
    for dim, index in ((0, 1), (1, -1), (2, 0), (-1, 2)):
        axis = dim if dim >= 0 else dim + len(shape)
        src = rand(*[s for i, s in enumerate(shape) if i != axis], seed=40, dtype=dtype)
        want = tp.select_scatter(x, src, dim, index)
        got = tp.select_scatter(x.to("npu"), src.to("npu"), dim, index)
        close(got, want, tol, f"select_scatter dim={dim} index={index}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_slice_scatter(dtype, tol):
    x = rand(4, 6, seed=41, dtype=dtype)
    for dim, start, end, step in ((0, 1, 3, 1), (1, None, None, 2), (1, -4, -1, 1),
                                  (0, 2, 2, 1)):
        length = x.size(dim)
        begin = 0 if start is None else (start + length if start < 0 else start)
        finish = length if end is None else (end + length if end < 0 else end)
        begin = max(0, min(begin, length))
        finish = max(0, min(finish, length))
        finish = max(finish, begin)
        shape = list(x.shape)
        shape[dim] = len(range(begin, finish, step))
        src = rand(*shape, seed=42, dtype=dtype)
        want = tp.slice_scatter(x, src, dim, start, end, step)
        got = tp.slice_scatter(x.to("npu"), src.to("npu"), dim, start, end, step)
        close(got, want, tol, f"slice_scatter dim={dim} range=({start},{end},{step})")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_diagonal_scatter(dtype, tol):
    x = rand(4, 5, seed=43, dtype=dtype)
    for offset in (0, 1, -2):
        src = rand(int(tp.diagonal(x, offset, 0, 1).numel()), seed=44, dtype=dtype)
        want = tp.diagonal_scatter(x, src, offset, 0, 1)
        got = tp.diagonal_scatter(x.to("npu"), src.to("npu"), offset, 0, 1)
        close(got, want, tol, f"diagonal_scatter offset={offset}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_block_diag(dtype, tol):
    blocks = [rand(2, 3, seed=45, dtype=dtype), rand(1, seed=46, dtype=dtype),
              rand(3, 2, seed=47, dtype=dtype), rand(2, 2, seed=48, dtype=dtype)]
    want = tp.block_diag(*blocks)
    got = tp.block_diag(*[b.to("npu") for b in blocks])
    close(got, want, tol, "block_diag")


# -- P70: reciprocal circular functions and sign copying ---------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_sec_csc_cot(dtype, tol):
    tp.manual_seed(0)
    x = tp.rand(8, 16, dtype=dtype).mul(1.2).add(1.25)  # inside [1.25, 2.45]
    d = x.to("npu")
    close(tp.sec(d), tp.sec(x), tol, "sec")
    close(tp.csc(d), tp.csc(x), tol, "csc")
    close(tp.cot(d), tp.cot(x), tol, "cot")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_entr(dtype, tol):
    tp.manual_seed(0)
    x = tp.rand(8, 16, dtype=dtype).abs().add(0.5)
    close(tp.entr(x.to("npu")), tp.entr(x), tol, "entr")
    zero = tp.zeros(4, dtype=dtype)
    close(tp.entr(zero.to("npu")), tp.entr(zero), tol, "entr at zero")
    below = tp.full((4,), -2.0, dtype=dtype)
    assert tp.entr(below.to("npu")).cpu().tolist() == [-float("inf")] * 4


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_copysign(dtype, tol):
    a = rand(4, 4, seed=50, dtype=dtype)
    b = rand(4, 4, seed=51, dtype=dtype)
    close(tp.copysign(a.to("npu"), b.to("npu")), tp.copysign(a, b), tol, "copysign")
    close(tp.copysign(a.to("npu"), -0.0), tp.copysign(a, -0.0), tol,
          "copysign with a negative zero")
    close(tp.copysign(a.to("npu"), 3.0), tp.copysign(a, 3.0), tol,
          "copysign with a positive scalar")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_squared_difference(dtype, tol):
    a = rand(8, 16, seed=52, dtype=dtype)
    b = rand(8, 16, seed=53, dtype=dtype)
    close(tp.squared_difference(a.to("npu"), b.to("npu")), tp.squared_difference(a, b),
          tol, "squared_difference")


# -- P71: normal tail, gated products, error reductions, spacing --------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_ndtr(dtype, tol):
    x = rand(8, 16, seed=54, dtype=dtype).mul(2.5)
    d = x.to("npu")
    close(tp.ndtr(d), tp.ndtr(x), tol, "ndtr")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_silu_products(dtype, tol):
    gate = rand(8, 16, seed=55, dtype=dtype)
    up = rand(8, 16, seed=56, dtype=dtype)
    want = tp.nn.functional.silu(gate).mul(up)
    close(tp.silu_mul(gate.to("npu"), up.to("npu")), want, tol, "silu_mul")
    close(tp.fused_swiglu(gate.to("npu"), up.to("npu")), want, tol, "fused_swiglu")
    packed = tp.cat((gate, up), dim=1)
    close(tp.silu_and_mul(packed.to("npu")), want, tol, "silu_and_mul")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_fused_error_reductions(dtype, tol):
    a = rand(4, 8, seed=57, dtype=dtype)
    b = rand(4, 8, seed=58, dtype=dtype)
    diff = a.sub(b)
    close(tp.sum_squared_error(a.to("npu"), b.to("npu")), diff.square().sum(), tol,
          "sum_squared_error")
    close(tp.sum_squared_error(a.to("npu"), b.to("npu"), dim=1),
          diff.square().sum(1), tol, "sum_squared_error dim")
    close(tp.sum_abs_error(a.to("npu"), b.to("npu"), dim=[1], keepdim=True),
          diff.abs().sum(1, keepdim=True), tol, "sum_abs_error")


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, float("inf")])
def test_pairwise_distance(dtype, tol, p):
    x1 = rand(6, 9, seed=59, dtype=dtype)
    x2 = rand(6, 9, seed=60, dtype=dtype)
    want = x1.sub(x2).add(1e-6).norm(p, dim=-1)
    close(tp.pairwise_distance(x1.to("npu"), x2.to("npu"), p=p), want, tol,
          f"pairwise_distance p={p}")
    close(tp.pairwise_distance(x1.to("npu"), x2.to("npu"), p=p, keepdim=True),
          want.unsqueeze(-1), tol, f"pairwise_distance keepdim p={p}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_trapezoid(dtype, tol):
    y = rand(3, 11, seed=61, dtype=dtype)
    knots = tp.linspace(0.0, 1.0, 11).to(dtype)
    for dim in (1, -1):
        close(tp.trapezoid(y.to("npu"), dx=0.3, dim=dim), tp.trapezoid(y, dx=0.3, dim=dim),
              tol, "trapezoid uniform")
        close(tp.trapezoid(y.to("npu"), x=knots.to("npu"), dim=dim),
              tp.trapezoid(y, x=knots, dim=dim), tol, "trapezoid sampled")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_isreal(dtype, tol):
    x = rand(4, 6, seed=62, dtype=dtype)
    want = tp.isreal(x)
    got = tp.isreal(x.to("npu"))
    assert got.dtype == tp.bool
    assert got.cpu().tolist() == want.tolist()


def test_nuclear_norm():
    x = rand(2, 5, 4, seed=63, dtype=tp.float32)
    close(tp.nuclear_norm(x.to("npu")), tp.nuclear_norm(x), 1e-4, "nuclear_norm")
    close(tp.nuclear_norm(x.to("npu"), True), tp.nuclear_norm(x, True), 1e-4,
          "nuclear_norm keepdim")


# -- P72: SiLU backward and the huber / margin losses ------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_silu_products_backward(dtype, tol):
    grad = rand(8, 16, seed=64, dtype=dtype)
    gate = rand(8, 16, seed=65, dtype=dtype)
    up = rand(8, 16, seed=66, dtype=dtype)
    want_gate, want_up = tp.silu_mul_backward(grad, gate, up)
    got_gate, got_up = tp.silu_mul_backward(grad.to("npu"), gate.to("npu"), up.to("npu"))
    close(got_gate, want_gate, tol, "silu_mul_backward gate")
    close(got_up, want_up, tol, "silu_mul_backward up")
    want_packed = tp.silu_and_mul_backward(grad, tp.cat((gate, up), dim=1))
    got_packed = tp.silu_and_mul_backward(grad.to("npu"),
                                          tp.cat((gate, up), dim=1).to("npu"))
    close(got_packed, want_packed, tol, "silu_and_mul_backward")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_huber_loss(dtype, tol):
    a = rand(4, 8, seed=67, dtype=dtype)
    b = rand(4, 8, seed=68, dtype=dtype)
    for reduction in (0, 1, 2):
        for delta in (0.5, 1.0, 2.0):
            want = tp.huber_loss(a, b, reduction=reduction, delta=delta)
            got = tp.huber_loss(a.to("npu"), b.to("npu"), reduction=reduction, delta=delta)
            close(got, want, tol, f"huber_loss reduction={reduction} delta={delta}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_huber_loss_backward(dtype, tol):
    a = rand(4, 8, seed=69, dtype=dtype)
    b = rand(4, 8, seed=70, dtype=dtype)
    for reduction in (0, 1, 2):
        g = tp.tensor(0.7, dtype=dtype) if reduction else rand(4, 8, seed=71, dtype=dtype)
        want = tp.huber_loss_backward(g, a, b, reduction, 1.0)
        got = tp.huber_loss_backward(g.to("npu"), a.to("npu"), b.to("npu"), reduction, 1.0)
        close(got, want, tol, f"huber_loss_backward reduction={reduction}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_margin_ranking_loss(dtype, tol):
    a = rand(4, 6, seed=72, dtype=dtype)
    b = rand(4, 6, seed=73, dtype=dtype)
    t = rand(4, 6, seed=74, dtype=dtype)
    for reduction in (0, 1, 2):
        want = tp.margin_ranking_loss(a, b, t, margin=1.5, reduction=reduction)
        got = tp.margin_ranking_loss(a.to("npu"), b.to("npu"), t.to("npu"), margin=1.5,
                                     reduction=reduction)
        close(got, want, tol, f"margin_ranking_loss reduction={reduction}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_hinge_embedding_loss(dtype, tol):
    x = rand(4, 6, seed=75, dtype=dtype)
    t = tp.sign(rand(4, 6, seed=76, dtype=dtype))
    for reduction in (0, 1, 2):
        want = tp.hinge_embedding_loss(x, t, margin=2.0, reduction=reduction)
        got = tp.hinge_embedding_loss(x.to("npu"), t.to("npu"), margin=2.0,
                                      reduction=reduction)
        close(got, want, tol, f"hinge_embedding_loss reduction={reduction}")


# -- P73: matrix norms, condition numbers and rank ---------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("ord", [1.0, -1.0, float("inf"), float("-inf")])
def test_linalg_matrix_norm_sum_orders(dtype, tol, ord):
    x = rand(3, 4, 5, seed=77, dtype=dtype)
    for keepdim in (False, True):
        close(tp.linalg_matrix_norm(x.to("npu"), ord, dim=(-2, -1), keepdim=keepdim),
              tp.linalg_matrix_norm(x, ord, dim=(-2, -1), keepdim=keepdim),
              tol, f"linalg_matrix_norm ord={ord} keepdim={keepdim}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_linalg_matrix_norm_fro(dtype, tol):
    x = rand(3, 4, 5, seed=78, dtype=dtype)
    for keepdim in (False, True):
        close(tp.linalg_matrix_norm(x.to("npu"), "fro", dim=(-2, -1), keepdim=keepdim),
              tp.linalg_matrix_norm(x, "fro", dim=(-2, -1), keepdim=keepdim),
              tol, f"linalg_matrix_norm fro keepdim={keepdim}")


@pytest.mark.parametrize("ord", [2.0, -2.0, "nuc"])
@pytest.mark.parametrize("keepdim", [False, True])
def test_linalg_matrix_norm_spectral(ord, keepdim):
    x = rand(3, 4, 5, seed=79, dtype=tp.float32)
    close(tp.linalg_matrix_norm(x.to("npu"), ord, dim=(-2, -1), keepdim=keepdim),
          tp.linalg_matrix_norm(x, ord, dim=(-2, -1), keepdim=keepdim),
          1e-4, f"linalg_matrix_norm ord={ord} keepdim={keepdim}")


@pytest.mark.parametrize("p", [1.0, -1.0, float("inf"), float("-inf"), 2.0, -2.0,
                               "fro", "nuc"])
def test_linalg_cond(p):
    x = rand(3, 4, 4, seed=80, dtype=tp.float32)
    close(tp.linalg_cond(x.to("npu"), p), tp.linalg_cond(x, p), 2e-3, f"linalg_cond p={p}")


@pytest.mark.parametrize("atol,rtol", [(None, None), (1e-4, None), (None, 1e-3),
                                       (2e-3, 1e-3)])
def test_linalg_matrix_rank(atol, rtol):
    x = rand(5, 6, 4, seed=81, dtype=tp.float32)
    got = tp.linalg_matrix_rank(x.to("npu"), atol=atol, rtol=rtol)
    assert got.device.type == "npu"
    assert got.dtype == tp.int64
    assert got.cpu().tolist() == tp.linalg_matrix_rank(x, atol=atol, rtol=rtol).tolist()


def test_linalg_matrix_rank_tolerance_forms():
    x = rand(4, 6, 4, seed=82, dtype=tp.float32)
    for tol in (1e-3, 1e-1):
        got = tp.linalg_matrix_rank(x.to("npu"), tol=tol)
        assert got.cpu().tolist() == tp.linalg_matrix_rank(x, tol=tol).tolist()
        got = tp.linalg_matrix_rank(x.to("npu"), tol=tp.tensor(tol))
        assert got.cpu().tolist() == tp.linalg_matrix_rank(x, tol=tol).tolist()
    got = tp.linalg_matrix_rank(x.to("npu"), atol=tp.tensor(1e-4), rtol=tp.tensor(0.0))
    assert got.cpu().tolist() == tp.linalg_matrix_rank(x, atol=1e-4, rtol=0.0).tolist()


# -- P74: Poisson, multilabel and triplet losses ------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_poisson_nll_loss(dtype, tol):
    x = rand(4, 8, seed=83, dtype=dtype)
    t = tp.rand(4, 8, dtype=dtype).mul(3)
    for log_input in (True, False):
        for full in (True, False):
            for reduction in (0, 1, 2):
                want = tp.poisson_nll_loss(x, t, log_input=log_input, full=full,
                                           reduction=reduction)
                close(tp.poisson_nll_loss(x.to("npu"), t.to("npu"), log_input=log_input,
                                          full=full, reduction=reduction),
                      want, tol, f"poisson_nll_loss log_input={log_input} "
                      f"full={full} reduction={reduction}")
                close(tp.tp_poisson_nll_loss(x.to("npu"), t.to("npu"), log_input, full,
                                             1e-8, reduction),
                      want, tol, "tp_poisson_nll_loss")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_poisson_nll_loss_backward(dtype, tol):
    x = rand(4, 8, seed=84, dtype=dtype)
    t = tp.rand(4, 8, dtype=dtype).mul(3)
    for log_input in (True, False):
        for reduction in (0, 1, 2):
            g = rand(4, 8, seed=85, dtype=dtype) if reduction == 0 else \
                tp.tensor(0.7, dtype=dtype)
            want = tp.tp_poisson_nll_loss_backward(g, x, t, log_input, False, 1e-8,
                                                   reduction)
            close(tp.tp_poisson_nll_loss_backward(g.to("npu"), x.to("npu"), t.to("npu"),
                                                  log_input, False, 1e-8, reduction),
                  want, tol, f"tp_poisson_nll_loss_backward log_input={log_input} "
                  f"reduction={reduction}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_multilabel_soft_margin_loss(dtype, tol):
    x = rand(3, 5, 6, seed=86, dtype=dtype)
    t = tp.rand(3, 5, 6, dtype=dtype).round()
    for reduction in (0, 1, 2):
        close(tp.multilabel_soft_margin_loss(x.to("npu"), t.to("npu"), reduction),
              tp.multilabel_soft_margin_loss(x, t, reduction), tol,
              f"multilabel_soft_margin_loss reduction={reduction}")
        g = rand(3, 5, seed=87, dtype=dtype) if reduction == 0 else \
            tp.tensor(0.6, dtype=dtype)
        close(tp.multilabel_soft_margin_loss_backward(
                  g.to("npu"), x.to("npu"), t.to("npu"), reduction),
              tp.multilabel_soft_margin_loss_backward(g, x, t, reduction), tol,
              f"multilabel_soft_margin_loss_backward reduction={reduction}")
        close(tp.multilabel_soft_margin_loss_target_backward(
                  g.to("npu"), x.to("npu"), t.to("npu"), reduction),
              tp.multilabel_soft_margin_loss_target_backward(g, x, t, reduction), tol,
              f"multilabel_soft_margin_loss_target_backward reduction={reduction}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("p", [2.0, 1.0, float("inf")])
def test_triplet_margin_loss(dtype, tol, p):
    a = rand(4, 8, seed=88, dtype=dtype)
    b = rand(4, 8, seed=89, dtype=dtype)
    c = rand(4, 8, seed=90, dtype=dtype)
    for swap in (False, True):
        for reduction in (0, 1, 2):
            want = tp.triplet_margin_loss(a, b, c, margin=1.0, p=p, eps=1e-6,
                                          swap=swap, reduction=reduction)
            got = tp.triplet_margin_loss(a.to("npu"), b.to("npu"), c.to("npu"),
                                         margin=1.0, p=p, eps=1e-6, swap=swap,
                                         reduction=reduction)
            close(got, want, tol, f"triplet_margin_loss p={p} swap={swap} "
                  f"reduction={reduction}")


# -- P75: log-domain scan, triangular solve, matrix chains and layout ---------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_logcumsumexp(dtype, tol):
    x = rand(4, 6, 5, seed=91, dtype=dtype)
    for dim in (0, 1, 2, -1):
        close(tp.logcumsumexp(x.to("npu"), dim), tp.logcumsumexp(x, dim), tol,
              f"logcumsumexp dim={dim}")
    close(tp.logcumsumexp(x.to("npu"), -1, dtype=tp.float32),
          tp.logcumsumexp(x, -1, dtype=tp.float32), tol, "logcumsumexp dtype=float32")
    edge = tp.tensor([[-float("inf"), -float("inf"), 1.0, 2.0],
                      [1.0, 2.0, 3.0, 4.0]])
    close(tp.logcumsumexp(edge.to("npu"), 1), tp.logcumsumexp(edge, 1), tol,
          "logcumsumexp minus infinity")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_frobenius_norm(dtype, tol):
    x = rand(4, 5, 6, seed=92, dtype=dtype)
    for dims in ([0], [1], [0, 1], [-2, -1]):
        for keepdim in (False, True):
            close(tp.frobenius_norm(x.to("npu"), dims, keepdim),
                  tp.frobenius_norm(x, dims, keepdim), tol,
                  f"frobenius_norm dims={dims} keepdim={keepdim}")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float64, 1e-8)])
@pytest.mark.parametrize("upper", [True, False])
def test_linalg_solve_triangular(dtype, tol, upper):
    tp.manual_seed(93)
    n, k = 5, 3
    a = tp.randn(2, 1, n, n).to(dtype)
    a = a.triu() if upper else a.tril()
    a = a + tp.eye(n).to(dtype).expand_as(a).mul(3)
    b = tp.randn(2, 4, n, k).to(dtype)
    close(tp.linalg.solve_triangular(a.to("npu"), b.to("npu"), upper=upper),
          tp.linalg.solve_triangular(a, b, upper=upper), tol,
          f"solve_triangular left upper={upper}")
    br = tp.randn(2, 4, k, n).to(dtype)
    close(tp.linalg.solve_triangular(a.to("npu"), br.to("npu"), upper=upper,
                                     left=False),
          tp.linalg.solve_triangular(a, br, upper=upper, left=False), tol,
          f"solve_triangular right upper={upper}")
    if dtype == tp.float32:
        au = a - tp.diag_embed(tp.diagonal(a, dim1=-2, dim2=-1))
        close(tp.linalg.solve_triangular(au.to("npu"), b.to("npu"), upper=upper,
                                         unitriangular=True),
              tp.linalg.solve_triangular(au, b, upper=upper, unitriangular=True),
              tol, f"solve_triangular unitriangular upper={upper}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_linalg_multi_dot(dtype, tol):
    tp.manual_seed(94)
    a = tp.randn(5, 3).to(dtype)
    b = tp.randn(3, 4).to(dtype)
    c = tp.randn(4, 2).to(dtype)
    close(tp.linalg_multi_dot([a.to("npu"), b.to("npu"), c.to("npu")]),
          tp.linalg.multi_dot([a, b, c]), tol, "multi_dot chain")
    v = tp.randn(5).to(dtype)
    close(tp.linalg_multi_dot([v.to("npu"), a.to("npu"), b.to("npu")]),
          tp.linalg.multi_dot([v, a, b]), tol, "multi_dot leading vector")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_cartesian_prod(dtype, tol):
    tp.manual_seed(95)
    a = tp.randn(3).to(dtype)
    b = tp.randn(2).to(dtype)
    c = tp.randn(4).to(dtype)
    close(tp.cartesian_prod(a.to("npu"), b.to("npu"), c.to("npu")),
          tp.cartesian_prod(a, b, c), tol, "cartesian_prod")
    close(tp.cartesian_prod(a.to("npu")), tp.cartesian_prod(a), tol,
          "cartesian_prod single")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_im2col_adjoints(dtype, tol):
    tp.manual_seed(96)
    g = tp.randn(2, 3 * 2 * 2, 5 * 6).to(dtype)
    close(tp.im2col_backward(g.to("npu"), [2, 3, 6, 7], [2, 2], [1, 1], [0, 0],
                             [1, 1]),
          tp.col2im(g, (6, 7), (2, 2), (1, 1), (0, 0), (1, 1)), tol,
          "im2col_backward")
    gg = tp.randn(2, 3, 6, 7).to(dtype)
    close(tp.col2im_backward(gg.to("npu"), [2, 3 * 4, 30], [6, 7], [2, 2], [1, 1],
                             [0, 0], [1, 1]),
          tp.im2col(gg, (2, 2), (1, 1), (0, 0), (1, 1)), tol,
          "col2im_backward")


# -- P76: selection summaries, running quadrature and box overlap -------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_unique_dim(dtype, tol):
    tp.manual_seed(101)
    x = tp.tensor([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0], [5.0, 6.0]]).to(dtype)
    for dim in (0, -2):
        got = tp.unique_dim(x.to("npu"), dim, True, True, True)
        want = tp.unique_dim(x, dim, True, True, True)
        for name, a, b in zip(("values", "inverse", "counts"), got, want):
            close(a, b, tol, f"unique_dim {name} dim={dim}")
    got = tp.unique_dim(x.to("npu"), 1, True, False, False)
    want = tp.unique_dim(x, 1, True, False, False)
    close(got[0], want[0], tol, "unique_dim values no inverse")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_unique_dim_consecutive(dtype, tol):
    tp.manual_seed(102)
    x = tp.tensor([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [1.0, 2.0], [1.0, 2.0]]).to(dtype)
    got = tp.unique_dim_consecutive(x.to("npu"), 0, True, True)
    want = tp.unique_dim_consecutive(x, 0, True, True)
    for name, a, b in zip(("values", "inverse", "counts"), got, want):
        close(a, b, tol, f"unique_dim_consecutive {name}")
    flat = tp.tensor([1.0, 1.0, 2.0, 2.0, 1.0, 3.0]).to(dtype)
    close(tp.unique_dim_consecutive(flat.to("npu"), 0, False, False)[0],
          tp.unique_dim_consecutive(flat, 0, False, False)[0], tol,
          "unique_dim_consecutive flat")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_cumulative_trapezoid(dtype, tol):
    tp.manual_seed(103)
    y = rand(3, 6, 4, seed=103, dtype=dtype)
    d = y.to("npu")
    for dim in (1, -2):
        close(tp.cumulative_trapezoid(d, dim=dim), tp.cumulative_trapezoid(y, dim=dim),
              tol, f"cumulative_trapezoid dim={dim}")
        close(tp.cumulative_trapezoid(d, dx=0.3, dim=dim),
              tp.cumulative_trapezoid(y, dx=0.3, dim=dim), tol,
              f"cumulative_trapezoid dx dim={dim}")
        grid = rand(6, seed=104, dtype=dtype)
        close(tp.cumulative_trapezoid(d, grid.to("npu"), dim=dim),
              tp.cumulative_trapezoid(y, grid, dim=dim), tol,
              f"cumulative_trapezoid x dim={dim}")
    line = rand(7, seed=105, dtype=dtype)
    close(tp.cumulative_trapezoid(line.to("npu")),
          tp.cumulative_trapezoid(line), tol, "cumulative_trapezoid rank-one")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_box_iou(dtype, tol):
    tp.manual_seed(106)
    a = tp.rand(6, 4).to(dtype)
    b = tp.rand(4, 4).to(dtype)
    a = tp.stack([a[:, 0] * 0.4, a[:, 1] * 0.4, a[:, 0] * 0.4 + 0.5,
                  a[:, 1] * 0.4 + 0.5], 1)
    b = tp.stack([b[:, 0] * 0.4, b[:, 1] * 0.4, b[:, 0] * 0.4 + 0.5,
                  b[:, 1] * 0.4 + 0.5], 1)
    close(tp.box_iou(a.to("npu"), b.to("npu")), tp.box_iou(a, b), tol, "box_iou")
    zero = tp.zeros(2, 4)
    close(tp.box_iou(zero.to("npu"), b.to("npu")), tp.box_iou(zero, b), tol,
          "box_iou empty")


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("bounds", [(None, None), (-0.5, None), (None, 0.5), (-0.5, 0.5)])
def test_clamp_backward(dtype, tol, bounds):
    tp.manual_seed(107)
    g = rand(4, 5, seed=107, dtype=dtype)
    s = rand(4, 5, seed=108, dtype=dtype)
    lo, hi = bounds
    close(tp.clamp_backward(g.to("npu"), s.to("npu"), lo, hi),
          tp.clamp_backward(g, s, lo, hi), tol, f"clamp_backward {bounds}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("input_shape,pad,grad_shape", [
    ((2, 3), (1, 2, 0, 1), (5, 4)),
    ((2, 3, 4), (-1, 2, 1, 0, 2, 1), (5, 4, 5)),
    ((5,), (2, 3), (10,)),
    ((2, 3), (0, 0, 0, 0), (2, 3)),
])
def test_constant_pad_nd_backward(dtype, tol, input_shape, pad, grad_shape):
    tp.manual_seed(109)
    g = rand(*grad_shape, seed=109, dtype=dtype)
    close(tp.constant_pad_nd_backward(g.to("npu"), list(pad)),
          tp.constant_pad_nd_backward(g, list(pad)), tol,
          f"constant_pad_nd_backward {input_shape} {pad}")


# -- P77: cosine embedding loss ---------------------------------------------

@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("margin", [0.0, 0.5])
def test_cosine_embedding_loss(dtype, tol, reduction, margin):
    tp.manual_seed(110)
    x1 = rand(8, 5, seed=110, dtype=dtype)
    x2 = rand(8, 5, seed=111, dtype=dtype)
    labels = tp.tensor([1.0, 1.0, -1.0, -1.0, 0.0, 1.0, -1.0, 1.0]).to(dtype)
    close(tp.cosine_embedding_loss(x1.to("npu"), x2.to("npu"), labels.to("npu"),
                                   margin, reduction),
          tp.cosine_embedding_loss(x1, x2, labels, margin, reduction), tol,
          f"cosine_embedding_loss red={reduction} margin={margin}")
    grad = rand(8, seed=112, dtype=dtype) if reduction == 0 else tp.tensor(0.7).to(dtype)
    got = tp.tp_cosine_embedding_loss_backward(grad.to("npu"), x1.to("npu"), x2.to("npu"),
                                               labels.to("npu"), margin, reduction)
    want = tp.tp_cosine_embedding_loss_backward(grad, x1, x2, labels, margin, reduction)
    close(got[0], want[0], tol, f"cosine grad input1 red={reduction} margin={margin}")
    close(got[1], want[1], tol, f"cosine grad input2 red={reduction} margin={margin}")


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_cosine_embedding_loss_integer_labels(dtype, tol):
    tp.manual_seed(113)
    x1 = rand(6, 4, seed=113, dtype=dtype)
    x2 = rand(6, 4, seed=114, dtype=dtype)
    labels = tp.tensor([1, -1, 0, 1, -1, 1])
    close(tp.cosine_embedding_loss(x1.to("npu"), x2.to("npu"), labels.to("npu"), 0.5, 1),
          tp.cosine_embedding_loss(x1, x2, labels, 0.5, 1), tol,
          "cosine_embedding_loss integer labels")


# -- P78: matrix utilities and compressed-layout row pointers ----------------

@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float64, 1e-9)])
@pytest.mark.parametrize("shape", [(3,), (3, 4), (3, 2, 5)])
def test_compute_linear_combination(dtype, tol, shape):
    tp.manual_seed(120)
    rows = shape[0]
    input = rand(*shape, seed=120, dtype=dtype)
    coefficients = rand(4, rows, seed=121, dtype=dtype)
    close(tp._C._compute_linear_combination(input.to("npu"), coefficients.to("npu")),
          tp._C._compute_linear_combination(input, coefficients), tol,
          f"_compute_linear_combination {shape}")


@pytest.mark.parametrize("dtype", [tp.int32, tp.int64])
@pytest.mark.parametrize("size", [3, 5, 8])
@pytest.mark.parametrize("out_int32", [False, True])
def test_convert_indices_from_coo_to_csr(dtype, size, out_int32):
    data = [0, 0, 1, 1, 1, 3]
    x = tp.tensor(data, dtype=dtype)
    got = tp._C._convert_indices_from_coo_to_csr(x.to("npu"), size, out_int32=out_int32)
    want = tp._C._convert_indices_from_coo_to_csr(x, size, out_int32=out_int32)
    assert got.dtype == want.dtype
    close(got, want, 0, f"coo_to_csr size={size} o32={out_int32}")


def test_convert_indices_from_coo_to_csr_empty():
    empty = tp.tensor([], dtype=tp.int64)
    got = tp._C._convert_indices_from_coo_to_csr(empty.to("npu"), 5, out_int32=False)
    want = tp._C._convert_indices_from_coo_to_csr(empty, 5, out_int32=False)
    close(got, want, 0, "coo_to_csr empty")


@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_helper(upper):
    a = rand(4, 4, seed=122, dtype=tp.float32)
    factor = tp.linalg.cholesky(a @ a.T + tp.eye(4).mul(4.0))
    rhs = rand(4, 3, seed=123, dtype=tp.float32)
    triangle = factor if not upper else factor.T
    close(tp._C._cholesky_solve_helper(rhs.to("npu"), triangle.to("npu"), upper),
          tp._C._cholesky_solve_helper(rhs, triangle, upper), 1e-4,
          f"_cholesky_solve_helper upper={upper}")


# -- P79: native norm, trapezoid adjoint and the fused pointwise forms --------

@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
@pytest.mark.parametrize("shape", [(5,), (3, 4), (2, 3, 4)])
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, float("inf")])
def test_native_norm(dtype, tol, shape, p):
    x = rand(*shape, seed=130, dtype=dtype)
    close(tp._C.native_norm(x.to("npu"), p), tp.norm(x, p), tol,
          f"native_norm {shape} p={p}")


def test_native_norm_default_order():
    x = rand(4, 6, seed=131, dtype=tp.float32)
    close(tp._C.native_norm(x.to("npu"), 2.0), tp.norm(x, 2.0), 1e-4, "native_norm default")


def test_native_norm_zero_dim():
    x = tp.tensor(-3.5)
    close(tp._C.native_norm(x.to("npu"), 2.0), tp.tensor(3.5), 1e-6, "native_norm 0-d")


@pytest.mark.parametrize("dim,keepdim", [([0], False), ([-1], True), ([0, 1], False)])
@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
def test_native_norm_dim(dim, keepdim, dtype, tol):
    x = rand(3, 4, seed=132, dtype=dtype)
    got = tp._C.native_norm(x.to("npu"), 2.0, dim, keepdim, None)
    want = tp.linalg.vector_norm(x, 2.0, dim=dim, keepdim=keepdim)
    close(got, want, tol, f"native_norm dim={dim} keepdim={keepdim}")
    got = tp._C.native_norm(x.to("npu"), 1.0, dim, keepdim, tp.float32)
    want = tp.linalg.vector_norm(x.to(tp.float32), 1.0, dim=dim, keepdim=keepdim)
    close(got, want, tol, f"native_norm dtype dim={dim}")


@pytest.mark.parametrize("ysizes,dim", [((4,), 0), ((4, 3), 0), ((3, 4), 1),
                                        ((2, 3, 4), 1), ((2, 3, 4), -2)])
@pytest.mark.parametrize("spacing", ["dx", "x1", "xfull"])
def test_trapezoid_backward(ysizes, dim, spacing):
    axis = dim + len(ysizes) if dim < 0 else dim
    grad_shape = list(ysizes)
    grad_shape.pop(axis)
    grad = rand(*grad_shape, seed=133)
    x = None
    if spacing == "x1":
        x = rand(ysizes[axis], seed=134)
    elif spacing == "xfull":
        x = rand(*ysizes, seed=135)
    got = tp._C._trapezoid_backward(grad.to("npu"), None if x is None else x.to("npu"),
                                    list(ysizes), 1.5, dim)
    want = tp._C._trapezoid_backward(grad, x, list(ysizes), 1.5, dim)
    close(got, want, 1e-5, f"_trapezoid_backward {ysizes} dim={dim} {spacing}")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
def test_fused_mul_add(dtype, tol):
    a = rand(3, 4, seed=136, dtype=dtype)
    b = rand(3, 4, seed=137, dtype=dtype)
    c = rand(4, seed=138, dtype=dtype)
    got = tp._C.fused_mul_add(a.to("npu"), b.to("npu"), c.to("npu"))
    close(got, a.mul(b).add(c), tol, "fused_mul_add")
    got = tp._C.fused_mul_add(a.to("npu"), 2.0, 3.0)
    close(got, a.mul(2.0).add(3.0), tol, "fused_mul_add scalar")


def test_float_power_inplace():
    base = tp.rand(3, 4, seed=139).add(0.1)
    exponent = tp.rand(3, 4, seed=140).add(0.1)
    whole = base.float_power(2.0)
    got = base.to("npu")
    got.float_power_(2.0)
    assert got.dtype == tp.float32
    close(got, whole, 1e-5, "float_power_ scalar")
    whole = base.float_power(exponent)
    got = base.to("npu")
    got.float_power_(exponent.to("npu"))
    assert got.dtype == tp.float32
    close(got, whole, 1e-5, "float_power_ tensor")


# -- P80: forward-mode directional-derivative rules ---------------------------

FORWARD_UNARY = ["neg", "exp", "log", "sin", "cos", "sqrt", "tanh", "sigmoid", "relu"]


@pytest.mark.parametrize("name", FORWARD_UNARY)
def test_forward_unary(name):
    # The logarithm and the square root carry a tangent only above zero.
    primal = tp.rand(4, 5, seed=141).add(0.5) if name in ("log", "sqrt") else rand(4, 5, seed=141)
    tangent = rand(4, 5, seed=142)
    got = getattr(tp._C, f"forward_{name}")(primal.to("npu"), tangent.to("npu"))
    want = getattr(tp._C, f"forward_{name}")(primal, tangent)
    close(got[0], want[0], 1e-4, f"forward_{name} primal")
    close(got[1], want[1], 1e-4, f"forward_{name} tangent")


FORWARD_BINARY = ["add", "sub", "mul", "div", "pow"]


@pytest.mark.parametrize("name", FORWARD_BINARY)
def test_forward_binary(name):
    a = tp.rand(4, 5, seed=143).add(0.5)
    b = tp.rand(4, 5, seed=144).add(0.5)
    da = rand(4, 5, seed=145)
    db = rand(4, 5, seed=146)
    got = getattr(tp._C, f"forward_{name}")(a.to("npu"), da.to("npu"), b.to("npu"),
                                            db.to("npu"))
    want = getattr(tp._C, f"forward_{name}")(a, da, b, db)
    close(got[0], want[0], 1e-4, f"forward_{name} primal")
    close(got[1], want[1], 1e-4, f"forward_{name} tangent")


def test_forward_mm():
    a = rand(6, 5, seed=147)
    da = rand(6, 5, seed=148)
    b = rand(5, 7, seed=149)
    db = rand(5, 7, seed=150)
    got = tp._C.forward_mm(a.to("npu"), da.to("npu"), b.to("npu"), db.to("npu"))
    want = tp._C.forward_mm(a, da, b, db)
    close(got[0], want[0], 1e-4, "forward_mm primal")
    close(got[1], want[1], 1e-4, "forward_mm tangent")


# -- P81: slope backward, exponential draws, dropout, packed constants --------

def test_prelu_kernel_backward():
    # The slope sits on the middle axis and reaches the batch through a
    # broadcast, which is the shape the operator reports both answers at.
    grad = rand(4, 3, seed=151).add(-0.5)
    x = rand(4, 3, seed=152).add(-0.5)
    slope = rand(1, 3, seed=153).add(0.1)
    got = tp._C._prelu_kernel_backward(grad.to("npu"), x.to("npu"), slope.to("npu"))
    want = tp._C._prelu_kernel_backward(grad, x, slope)
    close(got[0], want[0], 1e-6, "_prelu_kernel_backward grad_self")
    close(got[1], want[1], 1e-6, "_prelu_kernel_backward grad_slope")


@pytest.mark.parametrize("repeats", [[2, 0, 3], [1, 1, 1], [5], [3, 2, 1, 0, 4]])
def test_repeat_interleave_tensor(repeats):
    counts = tp.tensor(repeats, dtype=tp.int64)
    got = tp.repeat_interleave(counts.to("npu"))
    want = tp.repeat_interleave(counts)
    assert got.dtype == want.dtype
    close(got, want, 0.0, f"repeat_interleave {repeats}")


def test_repeat_interleave_tensor_keeps_width():
    counts = tp.tensor([2, 1, 3], dtype=tp.int32)
    got = tp.repeat_interleave(counts.to("npu"))
    assert got.dtype == tp.int32
    close(got, tp.repeat_interleave(counts), 0.0, "repeat_interleave int32")


@pytest.mark.parametrize("name", ["addcmul", "addcdiv"])
def test_foreach_packed_constants(name):
    self = [rand(3, 4, seed=154), rand(5, seed=155)]
    first = [rand(3, 4, seed=156), rand(5, seed=157)]
    second = [rand(3, 4, seed=158), rand(5, seed=159)]
    constants = tp.tensor([0.5, -1.5], dtype=tp.float32)
    got = getattr(tp._C, f"_foreach_{name}")(
        [t.to("npu") for t in self], [t.to("npu") for t in first],
        [t.to("npu") for t in second], constants.to("npu"))
    want = getattr(tp._C, f"_foreach_{name}")(self, first, second, constants)
    for i, (g, w) in enumerate(zip(got, want)):
        close(g, w, 1e-6, f"_foreach_{name}.Tensor[{i}]")


@pytest.mark.parametrize("name", ["addcmul", "addcdiv"])
def test_foreach_packed_constants_inplace(name):
    self = [rand(3, 4, seed=160), rand(5, seed=161)]
    first = [rand(3, 4, seed=162), rand(5, seed=163)]
    second = [rand(3, 4, seed=164), rand(5, seed=165)]
    constants = tp.tensor([0.5, -1.5], dtype=tp.float32)
    want = [t.clone() for t in self]
    getattr(tp._C, f"_foreach_{name}_")(want, first, second, constants)
    got = [t.to("npu") for t in self]
    getattr(tp._C, f"_foreach_{name}_")(got, [t.to("npu") for t in first],
                                       [t.to("npu") for t in second],
                                       constants.to("npu"))
    for i, (g, w) in enumerate(zip(got, want)):
        close(g, w, 1e-6, f"_foreach_{name}_.Tensor[{i}]")


def test_linalg_svd_buffers():
    # The singled-out buffers keep their identity and take the extent of the
    # answer, which is smaller than the placeholder they start at.
    a = rand(5, 3, seed=166)
    left = tp.empty(1, 1).to("npu")
    values = tp.empty(1).to("npu")
    right = tp.empty(1, 1).to("npu")
    got = tp._C._linalg_svd(a.to("npu"), False, True, driver=None,
                            U=left, S=values, Vh=right)
    want = tp._C._linalg_svd(a, False, True, driver=None, U=tp.empty(1, 1),
                             S=tp.empty(1), Vh=tp.empty(1, 1))
    close(got[0], want[0], 1e-4, "_linalg_svd.U left")
    close(got[1], want[1], 1e-4, "_linalg_svd.U values")
    close(got[2], want[2], 1e-4, "_linalg_svd.U right")
    # The buffers the caller handed over carry the answer afterwards.
    close(left, want[0], 1e-4, "_linalg_svd.U left buffer")
    close(values, want[1], 1e-4, "_linalg_svd.U values buffer")
    close(right, want[2], 1e-4, "_linalg_svd.U right buffer")
    assert tuple(left.shape) == (5, 3)


def test_convolution_backward_overrideable():
    grad = rand(2, 4, 3, 3, seed=167)
    x = rand(2, 3, 5, 5, seed=168)
    weight = rand(4, 3, 3, 3, seed=169)
    args = ([1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, True])
    got = tp._C.convolution_backward_overrideable(
        grad.to("npu"), x.to("npu"), weight.to("npu"), *args)
    want = tp._C.convolution_backward_overrideable(grad, x, weight, *args)
    for i, (g, w) in enumerate(zip(got, want)):
        close(g, w, 1e-5, f"convolution_backward_overrideable[{i}]")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 0.02), (tp.float16, 0.05)])
def test_exponential_inplace(dtype, tol):
    value = tp.empty(100000, dtype=dtype).to("npu")
    value.exponential_(2.0)
    host = value.cpu().to(tp.float32)
    assert float(host.min()) >= 0.0
    assert abs(float(host.mean()) - 0.5) < tol
    # An unbounded rate collapses every lane to zero.
    flat = tp.empty(1000, dtype=dtype).to("npu")
    flat.exponential_(float("inf"))
    assert float(tp.abs(flat.cpu().to(tp.float32)).sum()) == 0.0


def test_exponential_rejects_nonpositive_rate():
    with pytest.raises(RuntimeError):
        tp.empty(4).to("npu").exponential_(0.0)


def test_native_dropout():
    x = rand(2000, 500, seed=170)
    keep = 0.75
    y, mask = tp.native_dropout(x.to("npu"), 1.0 - keep, True)
    assert mask.dtype == tp.bool
    assert mask.device.type == "npu"
    host_mask = mask.cpu()
    rate = float(host_mask.to(tp.float32).mean())
    assert abs(rate - keep) < 0.02, rate
    dropped = host_mask == False  # noqa: E712
    assert float(tp.abs(y.cpu())[dropped].sum()) == 0.0
    close(y, x * host_mask.to(tp.float32) * (1.0 / keep), 1e-5, "dropout")
    grad = rand(2000, 500, seed=171)
    back = tp.native_dropout_backward(grad.to("npu"), mask, 1.0 / keep)
    close(back, grad * host_mask.to(tp.float32) * (1.0 / keep), 1e-5, "dropout backward")


def test_native_dropout_edges():
    x = rand(64, 32, seed=172)
    y, mask = tp.native_dropout(x.to("npu"), 0.5, False)
    close(y, x, 1e-6, "dropout evaluation keeps the input")
    assert bool(mask.cpu().all())
    y, mask = tp.native_dropout(x.to("npu"), 1.0, True)
    assert float(tp.abs(y.cpu()).sum()) == 0.0
    assert float(mask.cpu().to(tp.float32).sum()) == 0.0
