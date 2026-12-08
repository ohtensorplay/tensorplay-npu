"""Tests for the ``tp_*`` loss family: the L1, KL-divergence, margin-ranking,
hinge-embedding and soft-margin losses with their gradients.

Needs an NPU and the toolkit.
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


def close(actual, expected, tol=1e-5, name="value"):
    if isinstance(actual, (tuple, list)):
        assert isinstance(expected, (tuple, list))
        assert len(actual) == len(expected)
        for i, (a, b) in enumerate(zip(actual, expected)):
            close(a, b, tol, f"{name}[{i}]")
        return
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


def rand01(*shape, seed=0, dtype=tp.float32):
    tp.manual_seed(seed)
    return tp.rand(*shape).to(dtype)


# -- tp_l1_loss --------------------------------------------------------------

@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_tp_l1_loss(reduction):
    x = rand(7, 5, seed=1)
    t = rand(7, 5, seed=2)
    got = tp._C.tp_l1_loss(x.to("npu"), t.to("npu"), reduction)
    close(got, tp._C.tp_l1_loss(x, t, reduction), 1e-5, "tp_l1_loss")


@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_tp_l1_loss_backward(reduction):
    x = rand(7, 5, seed=3)
    t = rand(7, 5, seed=4)
    g = rand(7, 5, seed=5)
    got = tp._C.tp_l1_loss_backward(g.to("npu"), x.to("npu"), t.to("npu"), reduction)
    close(got, tp._C.tp_l1_loss_backward(g, x, t, reduction), 1e-5,
          "tp_l1_loss_backward")


# -- tp_kl_div ---------------------------------------------------------------

@pytest.mark.parametrize("log_target", [False, True])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_tp_kl_div(reduction, log_target):
    x = rand(6, 4, seed=6)
    t = rand01(6, 4, seed=7)
    got = tp._C.tp_kl_div(x.to("npu"), t.to("npu"), reduction, log_target)
    close(got, tp._C.tp_kl_div(x, t, reduction, log_target), 1e-4, "tp_kl_div")


@pytest.mark.parametrize("log_target", [False, True])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_tp_kl_div_backward(reduction, log_target):
    x = rand(6, 4, seed=8)
    t = rand01(6, 4, seed=9)
    g = rand(6, 4, seed=10)
    got = tp._C.tp_kl_div_backward(g.to("npu"), x.to("npu"), t.to("npu"), reduction, log_target)
    close(got, tp._C.tp_kl_div_backward(g, x, t, reduction, log_target), 1e-4,
          "tp_kl_div_backward")


# -- tp_margin_ranking_loss --------------------------------------------------

@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_tp_margin_ranking_loss(reduction):
    a = rand(5, 3, seed=11)
    b = rand(5, 3, seed=12)
    t = rand01(5, 3, seed=13)
    got = tp._C.tp_margin_ranking_loss(a.to("npu"), b.to("npu"), t.to("npu"), 0.3, reduction)
    close(got, tp._C.tp_margin_ranking_loss(a, b, t, 0.3, reduction), 1e-4,
          "tp_margin_ranking_loss")


@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_tp_margin_ranking_loss_backward(reduction):
    a = rand(5, 3, seed=14)
    b = rand(5, 3, seed=15)
    t = rand01(5, 3, seed=16)
    g = rand(5, 3, seed=17)
    got = tp._C.tp_margin_ranking_loss_backward(
        g.to("npu"), a.to("npu"), b.to("npu"), t.to("npu"), 0.3, reduction)
    want = tp._C.tp_margin_ranking_loss_backward(g, a, b, t, 0.3, reduction)
    close(got, want, 1e-4, "tp_margin_ranking_loss_backward")


# -- tp_hinge_embedding_loss -------------------------------------------------

def _hinge_labels(*shape, seed=0):
    mask = rand01(*shape, seed=seed)
    return tp.where(mask > 0.5, tp.ones(*shape), tp.full(shape, -1.0))


@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_tp_hinge_embedding_loss(reduction):
    x = rand(6, 4, seed=18)
    t = _hinge_labels(6, 4, seed=19)
    got = tp._C.tp_hinge_embedding_loss(x.to("npu"), t.to("npu"), 1.0, reduction)
    close(got, tp._C.tp_hinge_embedding_loss(x, t, 1.0, reduction), 1e-4,
          "tp_hinge_embedding_loss")


@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_tp_hinge_embedding_loss_backward(reduction):
    x = rand(6, 4, seed=20)
    t = _hinge_labels(6, 4, seed=21)
    g = rand(6, 4, seed=22)
    got = tp._C.tp_hinge_embedding_loss_backward(
        g.to("npu"), x.to("npu"), t.to("npu"), 1.0, reduction)
    close(got, tp._C.tp_hinge_embedding_loss_backward(g, x, t, 1.0, reduction),
          1e-4, "tp_hinge_embedding_loss_backward")


# -- tp_soft_margin_loss -----------------------------------------------------

@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_tp_soft_margin_loss(reduction):
    x = rand(6, 4, seed=23)
    t = rand(6, 4, seed=24)
    got = tp._C.tp_soft_margin_loss(x.to("npu"), t.to("npu"), reduction)
    close(got, tp._C.tp_soft_margin_loss(x, t, reduction), 1e-4,
          "tp_soft_margin_loss")


@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_tp_soft_margin_loss_backward(reduction):
    x = rand(6, 4, seed=25)
    t = rand(6, 4, seed=26)
    g = rand(6, 4, seed=27)
    got = tp._C.tp_soft_margin_loss_backward(
        g.to("npu"), x.to("npu"), t.to("npu"), reduction)
    close(got, tp._C.tp_soft_margin_loss_backward(g, x, t, reduction), 1e-4,
          "tp_soft_margin_loss_backward")