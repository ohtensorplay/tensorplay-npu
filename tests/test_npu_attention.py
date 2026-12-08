"""Tests for the attention family: rotary position embeddings, the fused
query/key rotation, the per-head bias-add-and-rescale preprocessing and the
scaled dot-product attention with its backward.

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


# -- rotary embedding --------------------------------------------------------

@pytest.mark.parametrize("shape,cos_shape,offset", [
    ((2, 5, 8), (5, 4), 0),
    ((2, 4, 8), (5, 4), 1),
    ((2, 5, 8), (4,), 0),
    ((3, 2, 5, 8), (5, 4), 0),
])
def test_rotary_embedding(shape, cos_shape, offset):
    x = rand(*shape, seed=1)
    c = rand(*cos_shape, seed=2)
    s = rand(*cos_shape, seed=3)
    got = tp._C.rotary_embedding(x.to("npu"), c.to("npu"), s.to("npu"), offset)
    close(got, tp._C.rotary_embedding(x, c, s, offset), 1e-5, "rotary_embedding")


@pytest.mark.parametrize("shape,cos_shape,offset", [
    ((2, 5, 8), (5, 4), 0),
    ((2, 4, 8), (5, 4), 1),
    ((3, 2, 5, 8), (5, 4), 0),
])
def test_rotary_embedding_backward(shape, cos_shape, offset):
    g = rand(*shape, seed=4)
    c = rand(*cos_shape, seed=5)
    s = rand(*cos_shape, seed=6)
    got = tp._C.rotary_embedding_backward(g.to("npu"), c.to("npu"), s.to("npu"), offset)
    close(got, tp._C.rotary_embedding_backward(g, c, s, offset), 1e-5,
          "rotary_embedding_backward")


@pytest.mark.parametrize("shape,cos_shape,offset", [
    ((2, 5, 8), (5, 4), 0),
    ((2, 4, 8), (5, 4), 1),
    ((3, 2, 5, 8), (5, 4), 0),
])
def test_fused_rope(shape, cos_shape, offset):
    q = rand(*shape, seed=7)
    k = rand(*shape, seed=8)
    c = rand(*cos_shape, seed=9)
    s = rand(*cos_shape, seed=10)
    got = tp._C.fused_rope(q.to("npu"), k.to("npu"), c.to("npu"), s.to("npu"), offset)
    close(got, tp._C.fused_rope(q, k, c, s, offset), 1e-5, "fused_rope")


# -- transform bias rescale qkv ----------------------------------------------

@pytest.mark.parametrize("B,T,nh,dim", [(2, 5, 2, 4), (3, 4, 4, 2), (1, 6, 3, 8)])
def test_transform_bias_rescale_qkv(B, T, nh, dim):
    qkv = rand(B, T, 3 * nh * dim, seed=11)
    bias = rand(3 * nh * dim, seed=12)
    got = tp._C._transform_bias_rescale_qkv(qkv.to("npu"), bias.to("npu"), nh)
    close(got, tp._C._transform_bias_rescale_qkv(qkv, bias, nh), 1e-5,
          "_transform_bias_rescale_qkv")


# -- scaled dot-product attention --------------------------------------------

@pytest.mark.parametrize("B,H,T,S,D", [(2, 3, 5, 7, 4), (1, 2, 4, 4, 8), (2, 2, 6, 3, 16)])
@pytest.mark.parametrize("scale", [None, 0.5, -0.7])
def test_sdpa_math(B, H, T, S, D, scale):
    q = rand(B, H, T, D, seed=13)
    k = rand(B, H, S, D, seed=14)
    v = rand(B, H, S, D, seed=15)
    got = tp._C._scaled_dot_product_attention_math(
        q.to("npu"), k.to("npu"), v.to("npu"), attn_mask=None, dropout_p=0.0,
        is_causal=False, dropout_mask=None, scale=scale, enable_gqa=False)
    want = tp._C._scaled_dot_product_attention_math(
        q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
        dropout_mask=None, scale=scale, enable_gqa=False)
    close(got, want, 1e-4, "sdpa_math")


@pytest.mark.parametrize("B,H,T,S,D", [(2, 3, 5, 7, 4), (1, 2, 4, 4, 8), (2, 2, 6, 3, 16)])
@pytest.mark.parametrize("scale", [None, 0.5, -0.7])
def test_sdpa_backward(B, H, T, S, D, scale):
    g = rand(B, H, T, D, seed=16)
    q = rand(B, H, T, D, seed=17)
    k = rand(B, H, S, D, seed=18)
    v = rand(B, H, S, D, seed=19)
    got = tp._C.scaled_dot_product_attention_backward(
        g.to("npu"), q.to("npu"), k.to("npu"), v.to("npu"), attn_mask=None,
        dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=False)
    want = tp._C.scaled_dot_product_attention_backward(
        g, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
        scale=scale, enable_gqa=False)
    close(got, want, 1e-4, "sdpa_backward")