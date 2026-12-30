"""Next-gen ``npu`` compiler backend for ``tensorplay.compile(backend="npu")``.

Replaces legacy offline ONNX+ATC compilation with a two-stage frontier stack
built directly on Stax Gen-3, Triton-Ascend 3.6, and CANN 9.2+ ACLGraph
(``tp.npu.NPUGraph``):

1. **Stage 1 — Stax Gen-3 + Triton-Ascend Fusion**: lowers pointwise,
   reduction, normalization, and backward graphs to fused Triton-Ascend
   kernels on NPU (skipped in ``mode="eager-graph"`` or when Triton-Ascend is
   not installed).
2. **Stage 2 — Native ACLGraph Capture/Replay**: captures the lowered callable
   into a multi-shape ``NPUGraph`` cache (``ACLGraphRunner``) with shared
   ``MemPool`` and zero-copy weight binding, collapsing host launch latency to
   a single ``aclmdlRIExecuteAsync`` call.

Supports inference, AOTAutograd training (forward + backward), dynamic shapes,
and zero external ``pyACL`` / ``atc`` dependencies.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from .runtime import ACLGraphRunner, aclgraph_skip_reason
from .settings import CompilationSettings

__all__ = ["backend"]

log = logging.getLogger(__name__)


def _ensure_npu_ready() -> None:
    import tensorplay_npu

    if not tensorplay_npu.is_loaded():
        tensorplay_npu.load()


def _lower_with_stax(
    graph_module: Any,
    example_inputs: list[Any],
    settings: CompilationSettings,
    *,
    dynamic: bool | None,
) -> tuple[Callable[..., Any], bool]:
    """Run Stax Gen-3 lowering without CUDA-only cudagraph wrapping."""

    from .. import _stax_npu

    if not _stax_npu.is_triton_npu_available():
        return graph_module, False
    _stax_npu.register_stax_npu_backend(eager=True)

    from tensorplay.compiler.backends.stax.backend import stax as stax_backend

    stax_options: dict[str, bool] = {
        "stax.fusion": bool(settings.fusion),
        "stax.cudagraphs": False,
        "stax.max_autotune": bool(settings.max_autotune),
        "stax.coordinate_descent_tuning": bool(settings.coordinate_descent_tuning),
        "stax.freezing": bool(settings.freezing),
    }
    try:
        compiled = stax_backend(
            graph_module,
            example_inputs,
            mode="default",
            options=stax_options,
            dynamic=dynamic,
            strict_native=bool(settings.pass_through_build_failures),
        )
    except Exception:
        if settings.pass_through_build_failures:
            raise
        log.warning(
            "Stax lowering failed for npu region; falling back to native aclnn graph",
            exc_info=True,
        )
        return graph_module, False

    used_stax = compiled is not graph_module
    return compiled, used_stax


def _publish_tag(callable_obj: Any, tag: str, *, is_backward: bool) -> None:
    try:
        callable_obj._tensorplay_codegen = tag
        callable_obj._tensorplay_backward_codegen = tag if is_backward else None
    except AttributeError:
        pass


def _fold_inference_conv_bn(
    graph_module: Any, example_inputs: list[Any], *, is_backward: bool
) -> int:
    """Fold ``conv{1,2,3}d -> batch_norm(training=False)`` into a single conv in inference.

    Operates strictly on the traced ``graph_module`` copy with newly allocated
    folded weight/bias buffers so caller module parameters are never mutated.
    """

    import tensorplay as tp

    if is_backward or (
        not tp.is_inference_mode_enabled() and tp.is_grad_enabled()
    ):
        return 0
    graph = getattr(graph_module, "graph", None)
    if graph is None:
        return 0

    placeholders = list(getattr(graph, "placeholders", ()))
    ph_values: dict[Any, Any] = {
        node: val for node, val in zip(placeholders, example_inputs)
    }

    def _resolve_static(node: Any) -> Any:
        if node is None:
            return None
        if node in ph_values:
            val = ph_values[node]
            return val if isinstance(val, tp.Tensor) else None
        if getattr(node, "op", None) == "get_attr":
            try:
                val = graph_module._get_attr(node.target)
                return val if isinstance(val, tp.Tensor) else None
            except Exception:
                return None
        return None

    folded = 0
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        tname = str(getattr(node.target, "__name__", node.target)).lower()
        if "batch_norm" not in tname or "backward" in tname or len(node.args) < 8:
            continue
        conv_node = node.args[0]
        if getattr(conv_node, "op", None) != "call_function":
            continue
        cname = str(getattr(conv_node.target, "__name__", conv_node.target)).lower()
        if cname not in (
            "conv1d.default",
            "conv2d.default",
            "conv3d.default",
            "conv1d",
            "conv2d",
            "conv3d",
        ):
            continue
        if len(getattr(conv_node, "users", ())) != 1:
            continue
        training = node.args[5]
        if training is not False:
            continue
        eps = node.args[7]
        if not isinstance(eps, (int, float)):
            continue
        if len(conv_node.args) < 3:
            continue

        w = _resolve_static(conv_node.args[1])
        b_conv = _resolve_static(conv_node.args[2])
        if conv_node.args[2] is not None and b_conv is None:
            continue
        gamma = _resolve_static(node.args[1])
        if node.args[1] is not None and gamma is None:
            continue
        beta = _resolve_static(node.args[2])
        if node.args[2] is not None and beta is None:
            continue
        running_mean = _resolve_static(node.args[3])
        running_var = _resolve_static(node.args[4])
        if w is None or running_mean is None or running_var is None:
            continue
        if w.dim() not in (3, 4, 5) or running_mean.numel() != w.shape[0]:
            continue

        with tp.no_grad():
            inv_std = tp.rsqrt(running_var.float() + float(eps))
            scale = gamma.float() * inv_std if gamma is not None else inv_std
            view_shape = [int(w.shape[0])] + [1] * (w.dim() - 1)
            w_folded = (w.float() * scale.reshape(view_shape)).to(w.dtype).contiguous()
            b_base = (
                b_conv.float()
                if b_conv is not None
                else tp.zeros_like(running_mean, dtype=tp.float32)
            )
            b_folded = (b_base - running_mean.float()) * scale
            if beta is not None:
                b_folded = b_folded + beta.float()
            b_folded = b_folded.to(w.dtype).contiguous()

        w_attr = f"_npu_folded_conv_w_{folded}"
        b_attr = f"_npu_folded_conv_b_{folded}"
        setattr(graph_module, w_attr, w_folded)
        setattr(graph_module, b_attr, b_folded)
        if hasattr(graph_module, "root") and graph_module.root is not graph_module:
            setattr(graph_module.root, w_attr, w_folded)
            setattr(graph_module.root, b_attr, b_folded)

        with graph.inserting_before(conv_node):
            w_node = graph.create_node("get_attr", w_attr, (), {})
            b_node = graph.create_node("get_attr", b_attr, (), {})

        new_args = list(conv_node.args)
        new_args[1] = w_node
        new_args[2] = b_node
        conv_node.args = tuple(new_args)
        node.replace_all_uses_with(conv_node)
        graph.erase_node(node)
        folded += 1

    if folded:
        graph_module.recompile()
    return folded


def _count_compute_nodes(graph_module: Any) -> int:
    graph = getattr(graph_module, "graph", None)
    if graph is None:
        return 0
    return sum(
        1
        for node in graph.nodes
        if node.op in ("call_function", "call_method", "call_module")
    )


def _fold_npu_add_rms_norm(graph_module: Any) -> int:
    """Fold ``(x + residual) -> rms_norm`` into native ``mega.fused_add_rms_norm``.

    Eliminates one full HBM read+write pass per Transformer residual norm while
    preserving exact ``(normed, updated_residual)`` outputs for downstream uses.
    """

    import operator
    import tensorplay as tp
    from tensorplay.ops import mega

    graph = getattr(graph_module, "graph", None)
    if graph is None:
        return 0

    def _is_rms_norm(node: Any) -> bool:
        if node.op != "call_function":
            return False
        tname = str(getattr(node.target, "__name__", node.target)).lower()
        return tname in ("rms_norm", "rms_norm.default")

    def _is_plain_add(node: Any) -> bool:
        if node.op != "call_function" or len(node.args) < 2:
            return False
        if node.kwargs.get("alpha", 1) != 1:
            return False
        if node.target is operator.add:
            return True
        tname = str(getattr(node.target, "__name__", node.target)).lower()
        return tname in ("add", "add.tensor", "add.default")

    def _fused_add_rms(x: Any, residual: Any, weight: Any, eps: float) -> tuple[Any, Any]:
        # Out-of-place CANN aclnnAddRmsNorm returning (normed, x + residual).
        return mega.fused_add_rms_norm(x, residual, weight, float(eps))

    folded = 0
    for node in list(graph.nodes):
        if not _is_rms_norm(node) or len(node.args) < 2:
            continue
        add_node = node.args[0]
        if not _is_plain_add(add_node):
            continue
        norm_shape = node.args[1]
        if not isinstance(norm_shape, (tuple, list)) or len(norm_shape) != 1:
            continue
        weight = node.args[2] if len(node.args) > 2 else node.kwargs.get("weight")
        if weight is None:
            continue
        eps = node.args[3] if len(node.args) > 3 else node.kwargs.get("eps")
        if eps is None:
            eps = 1e-6
        if not isinstance(eps, (int, float)):
            continue
        lhs, rhs = add_node.args[0], add_node.args[1]
        # Only fold tensor+tensor adds (both FX nodes).
        if not (hasattr(lhs, "op") and hasattr(rhs, "op")):
            continue

        with graph.inserting_before(node):
            fused = graph.call_function(_fused_add_rms, (lhs, rhs, weight, float(eps)))
            normed = graph.call_function(operator.getitem, (fused, 0))
            updated = graph.call_function(operator.getitem, (fused, 1))

        node.replace_all_uses_with(normed)
        graph.erase_node(node)
        # Rewire remaining users of add_node to the fused updated residual sum.
        for user in list(add_node.users):
            user.replace_input_with(add_node, updated)
        if not add_node.users:
            graph.erase_node(add_node)
        folded += 1

    if folded:
        graph_module.recompile()
    return folded


def _fold_npu_transformer_patterns(
    graph_module: Any, example_inputs: list[Any], *, is_backward: bool
) -> int:
    """Fuse Transformer inference patterns directly onto CANN 9.x & Triton-Ascend:

    1. ``silu(linear(x, W_g)) * linear(x, W_u)`` -> single wide ``linear(x, [W_g; W_u])``
       followed by native CANN ``aclnnSwiglu`` (``mega.swiglu``).
    2. Parallel ``linear(x, W_i, b_i)`` sharing input ``x`` (e.g. Q/K/V) -> single
       wide fused ``linear(x, cat(W_i), cat(b_i))`` + zero-copy ``split``.
    3. Standalone ``silu(g) * u`` -> 8192-block Triton-Ascend fused 2-input SwiGLU.
    4. Constant 2D FP16/BF16 linear weights -> pre-packed ``FRACTAL_NZ`` weights
       dispatched via ``mega.packed_linear`` (``aclnnMm`` NZ fast path).
    """

    import operator
    import tensorplay as tp
    import tensorplay.nn.functional as F
    from tensorplay.ops import mega
    from .fused_ops import fused_swiglu_2in

    if is_backward or (
        not tp.is_inference_mode_enabled() and tp.is_grad_enabled()
    ):
        return 0
    graph = getattr(graph_module, "graph", None)
    if graph is None:
        return 0

    placeholders = list(getattr(graph, "placeholders", ()))
    ph_values: dict[Any, Any] = {
        node: val for node, val in zip(placeholders, example_inputs)
    }

    def _resolve_const_tensor(node: Any) -> Any:
        if node is None:
            return None
        if node in ph_values:
            val = ph_values[node]
            return val if isinstance(val, tp.Tensor) else None
        if getattr(node, "op", None) == "get_attr":
            target = str(node.target)
            cur: Any = graph_module
            for part in target.split("."):
                cur = getattr(cur, part, None)
                if cur is None:
                    break
            return cur if isinstance(cur, tp.Tensor) else None
        return None

    def _set_const(name: str, value: Any) -> None:
        setattr(graph_module, name, value)
        if hasattr(graph_module, "root") and graph_module.root is not graph_module:
            setattr(graph_module.root, name, value)

    def _tname(node: Any) -> str:
        return str(getattr(node.target, "__name__", node.target)).lower()

    def _is_linear(node: Any) -> bool:
        return node.op == "call_function" and _tname(node) in ("linear", "linear.default")

    def _is_silu(node: Any) -> bool:
        return node.op == "call_function" and _tname(node) in ("silu", "silu.default")

    def _is_mul(node: Any) -> bool:
        if node.op != "call_function" or len(node.args) < 2:
            return False
        if node.target is operator.mul:
            return True
        return _tname(node) in ("mul", "mul.tensor", "mul.default")

    def _linear_bias_arg(node: Any) -> Any:
        if len(node.args) >= 3:
            return node.args[2]
        return node.kwargs.get("bias")

    folded = 0
    attr_seq = 0

    # Pass 1: Fuse silu(linear(x, W_g)) * linear(x, W_u) -> linear(x, [W_g; W_u]) + mega.swiglu
    for node in list(graph.nodes):
        if not _is_mul(node):
            continue
        lhs, rhs = node.args[0], node.args[1]
        if not (hasattr(lhs, "op") and hasattr(rhs, "op")):
            continue
        if _is_silu(lhs) and len(lhs.args) >= 1 and _is_linear(lhs.args[0]) and _is_linear(rhs):
            silu_node, lin_g, lin_u = lhs, lhs.args[0], rhs
        elif _is_silu(rhs) and len(rhs.args) >= 1 and _is_linear(rhs.args[0]) and _is_linear(lhs):
            silu_node, lin_g, lin_u = rhs, rhs.args[0], lhs
        else:
            continue
        if len(silu_node.users) != 1 or len(lin_g.users) != 1 or len(lin_u.users) != 1:
            continue
        if lin_g.args[0] is not lin_u.args[0]:
            continue
        if _linear_bias_arg(lin_g) is not None or _linear_bias_arg(lin_u) is not None:
            continue
        wg = _resolve_const_tensor(lin_g.args[1])
        wu = _resolve_const_tensor(lin_u.args[1])
        if (
            wg is None
            or wu is None
            or wg.device.type != "npu"
            or wu.device.type != "npu"
            or wg.dim() != 2
            or wu.dim() != 2
            or wg.shape != wu.shape
            or wg.dtype != wu.dtype
            or wg.dtype not in (tp.bfloat16, tp.float16)
        ):
            continue
        with tp.no_grad():
            w_gu = tp.cat([wg, wu], dim=0).contiguous()
        w_name = f"_npu_fused_gate_up_w_{attr_seq}"
        attr_seq += 1
        _set_const(w_name, w_gu)
        x_node = lin_g.args[0]
        with graph.inserting_before(node):
            w_node = graph.create_node("get_attr", w_name, (), {})
            proj = graph.call_function(F.linear, (x_node, w_node, None))
            out = graph.call_function(mega.swiglu, (proj,))
        node.replace_all_uses_with(out)
        graph.erase_node(node)
        graph.erase_node(silu_node)
        graph.erase_node(lin_g)
        graph.erase_node(lin_u)
        folded += 1

    # Pass 2: Fuse parallel linear(x, W_i, b_i) sharing the same input x (e.g. Q/K/V)
    by_input: dict[Any, list[Any]] = {}
    for node in list(graph.nodes):
        if _is_linear(node) and len(node.args) >= 2:
            by_input.setdefault(node.args[0], []).append(node)
    for x_node, group in by_input.items():
        if len(group) < 2:
            continue
        weights: list[Any] = []
        biases: list[Any] = []
        ok = True
        for ln in group:
            w = _resolve_const_tensor(ln.args[1])
            b_arg = _linear_bias_arg(ln)
            b = _resolve_const_tensor(b_arg) if b_arg is not None else None
            if (
                w is None
                or w.device.type != "npu"
                or w.dim() != 2
                or (b_arg is not None and b is None)
            ):
                ok = False
                break
            weights.append(w)
            biases.append(b)
        if not ok:
            continue
        ref_w = weights[0]
        has_any_bias = any(b is not None for b in biases)
        has_all_bias = all(b is not None for b in biases)
        if has_any_bias and not has_all_bias:
            continue
        if any(w.dtype != ref_w.dtype or w.shape[1] != ref_w.shape[1] for w in weights):
            continue
        sizes = [int(w.shape[0]) for w in weights]
        with tp.no_grad():
            w_cat = tp.cat(weights, dim=0).contiguous()
            b_cat = tp.cat(biases, dim=0).contiguous() if has_all_bias else None
        w_name = f"_npu_fused_par_w_{attr_seq}"
        b_name = f"_npu_fused_par_b_{attr_seq}"
        attr_seq += 1
        _set_const(w_name, w_cat)
        if b_cat is not None:
            _set_const(b_name, b_cat)
        anchor = group[0]
        with graph.inserting_before(anchor):
            w_node = graph.create_node("get_attr", w_name, (), {})
            b_node = graph.create_node("get_attr", b_name, (), {}) if b_cat is not None else None
            fused_proj = graph.call_function(F.linear, (x_node, w_node, b_node))
            parts = graph.call_function(tp.split, (fused_proj, sizes), {"dim": -1})
            for idx, ln in enumerate(group):
                part = graph.call_function(operator.getitem, (parts, idx))
                ln.replace_all_uses_with(part)
        for ln in group:
            if not ln.users:
                graph.erase_node(ln)
        folded += 1

    # Pass 3: Standalone silu(g) * u -> 8192-block Triton-Ascend fused 2-input SwiGLU
    for node in list(graph.nodes):
        if not _is_mul(node):
            continue
        lhs, rhs = node.args[0], node.args[1]
        if not (hasattr(lhs, "op") and hasattr(rhs, "op")):
            continue
        if _is_silu(lhs) and len(lhs.args) >= 1 and len(lhs.users) == 1:
            silu_node, g_node, u_node = lhs, lhs.args[0], rhs
        elif _is_silu(rhs) and len(rhs.args) >= 1 and len(rhs.users) == 1:
            silu_node, g_node, u_node = rhs, rhs.args[0], lhs
        else:
            continue
        with graph.inserting_before(node):
            out = graph.call_function(fused_swiglu_2in, (g_node, u_node))
        node.replace_all_uses_with(out)
        graph.erase_node(node)
        graph.erase_node(silu_node)
        folded += 1

    # Pass 3b: Fuse standard NeoX RoPE (x * cos + rotate_half(x) * sin) -> single
    # native CANN aclnnRotaryPositionEmbedding (_fused_rope_neox, 8 ops -> 1 kernel).
    def _is_add(node: Any) -> bool:
        if node.op != "call_function" or len(node.args) < 2:
            return False
        if node.target is operator.add:
            return True
        return _tname(node) in ("add", "add.tensor", "add.default")

    def _is_op(node: Any, names: tuple[str, ...]) -> bool:
        return hasattr(node, "op") and node.op == "call_function" and _tname(node) in names

    def _match_rotate_half(cat_node: Any) -> Any:
        # Match cat([neg(getitem(chunk(x, 2, -1), 1)), getitem(chunk(x, 2, -1), 0)], -1)
        if not _is_op(cat_node, ("cat", "cat.default")) or len(cat_node.args) < 1:
            return None
        tensors = cat_node.args[0]
        if not isinstance(tensors, (list, tuple)) or len(tensors) != 2:
            return None
        first, second = tensors[0], tensors[1]
        if not _is_op(first, ("neg", "neg.default")) or len(first.args) < 1:
            return None
        g1 = first.args[0]
        g0 = second
        if not (
            hasattr(g1, "op") and g1.op == "call_function" and g1.target is operator.getitem
            and hasattr(g0, "op") and g0.op == "call_function" and g0.target is operator.getitem
        ):
            return None
        if len(g1.args) < 2 or len(g0.args) < 2 or g1.args[1] != 1 or g0.args[1] != 0:
            return None
        chunk_node = g1.args[0]
        if chunk_node is not g0.args[0] or not _is_op(chunk_node, ("chunk", "chunk.default")):
            return None
        if len(chunk_node.args) < 2 or chunk_node.args[1] != 2:
            return None
        return chunk_node.args[0]

    def _fused_neox_rope_4d(x: Any, cos_full: Any, sin_full: Any) -> Any:
        # cos_full/sin_full are [1, 1, S, D] or [B, 1, S, D] with duplicated halves;
        # _fused_rope_neox expects 4D [B, H, S, D] and 3D [B, S, D/2].
        if (
            x.device.type == "npu"
            and x.dim() == 4
            and cos_full.dim() == 4
            and sin_full.dim() == 4
            and x.size(-1) % 2 == 0
            and cos_full.size(-1) == x.size(-1)
            and sin_full.size(-1) == x.size(-1)
        ):
            B, _, S, D = x.shape
            half = D // 2
            c = cos_full[:, 0, :, :half]
            s = sin_full[:, 0, :, :half]
            if c.size(0) == 1 and B > 1:
                c = c.expand(B, S, half).contiguous()
                s = s.expand(B, S, half).contiguous()
            return tp._C._fused_rope_neox(x, c, s)
        x1, x2 = x.chunk(2, dim=-1)
        rot = tp.cat([-x2, x1], dim=-1)
        return x * cos_full + rot * sin_full

    for node in list(graph.nodes):
        if not _is_add(node):
            continue
        a, b = node.args[0], node.args[1]
        if not (hasattr(a, "op") and hasattr(b, "op") and _is_mul(a) and _is_mul(b)):
            continue
        matched = None
        for m_direct, m_rot in ((a, b), (b, a)):
            # Find which operand of m_rot is rotate_half(x)
            for rot_cand, sin_cand in (
                (m_rot.args[0], m_rot.args[1]),
                (m_rot.args[1], m_rot.args[0]),
            ):
                x_cand = _match_rotate_half(rot_cand)
                if x_cand is None:
                    continue
                if m_direct.args[0] is x_cand:
                    matched = (x_cand, m_direct.args[1], sin_cand, m_direct, m_rot, rot_cand)
                    break
                if m_direct.args[1] is x_cand:
                    matched = (x_cand, m_direct.args[0], sin_cand, m_direct, m_rot, rot_cand)
                    break
            if matched is not None:
                break
        if matched is None:
            continue
        x_node, cos_node, sin_node, m_direct, m_rot, cat_node = matched
        with graph.inserting_before(node):
            out = graph.call_function(_fused_neox_rope_4d, (x_node, cos_node, sin_node))
        node.replace_all_uses_with(out)
        graph.erase_node(node)
        for dead in (m_direct, m_rot, cat_node):
            if dead.op == "call_function" and not dead.users:
                graph.erase_node(dead)
        # Clean up dead neg / getitem / chunk nodes left behind
        for dead in list(reversed(list(graph.nodes))):
            if (
                dead.op == "call_function"
                and not dead.users
                and _tname(dead) in ("neg", "neg.default", "getitem", "chunk", "chunk.default")
            ):
                graph.erase_node(dead)
        folded += 1

    # Pass 4: Pre-pack constant 2D NPU BF16/FP16 linear weights into FRACTAL_NZ
    def _packed_linear_run(x: Any, packed_w: Any, bias: Any) -> Any:
        return mega.packed_linear(x, packed_w, bias)

    for node in list(graph.nodes):
        if not _is_linear(node) or len(node.args) < 2:
            continue
        w = _resolve_const_tensor(node.args[1])
        if (
            w is None
            or w.device.type != "npu"
            or w.dim() != 2
            or w.dtype not in (tp.bfloat16, tp.float16)
            or w.shape[0] < 64
            or w.shape[1] < 64
        ):
            continue
        b_arg = _linear_bias_arg(node)
        try:
            packed_w = mega.pack_linear_weight(w, release_original=False)
        except Exception:
            continue
        if packed_w is w:
            continue
        pw_name = f"_npu_nz_w_{attr_seq}"
        attr_seq += 1
        _set_const(pw_name, packed_w)
        with graph.inserting_before(node):
            pw_node = graph.create_node("get_attr", pw_name, (), {})
            out = graph.call_function(_packed_linear_run, (node.args[0], pw_node, b_arg))
        node.replace_all_uses_with(out)
        graph.erase_node(node)
        folded += 1

    if folded:
        graph_module.recompile()
    return folded


def _backend(
    graph_module: Any,
    example_inputs: list[Any],
    **kwargs: Any,
) -> Callable[..., Any]:
    _ensure_npu_ready()
    settings = CompilationSettings.from_kwargs(kwargs)
    dynamic = kwargs.get("dynamic")
    is_backward = bool(getattr(graph_module, "meta", {}).get("aot_backward", False))

    # Fold Conv + BatchNorm, Add + RMSNorm, parallel QKV/Gate+Up+SwiGLU,
    # standalone SwiGLU, and FRACTAL_NZ weights in inference graphs before
    # Stax / ACLGraph capture.
    pre_folded = 0
    if settings.fusion and not is_backward:
        try:
            pre_folded += _fold_inference_conv_bn(
                graph_module, example_inputs, is_backward=is_backward
            )
        except Exception:
            log.debug("inference conv+bn folding skipped", exc_info=True)
        try:
            pre_folded += _fold_npu_add_rms_norm(graph_module)
        except Exception:
            log.debug("npu add+rms_norm folding skipped", exc_info=True)
        try:
            pre_folded += _fold_npu_transformer_patterns(
                graph_module, example_inputs, is_backward=is_backward
            )
        except Exception:
            log.debug("npu transformer pattern folding skipped", exc_info=True)

    # For tiny single/two-op graphs in mode="default", avoid wrapping in
    # ACLGraphRunner(clone_outputs=True) unless explicitly requested: the full-
    # tensor D2D output clone costs more than 1-2 host launches (~8 us each).
    raw_opts = kwargs.get("options") or {}
    explicit_aclgraph = (
        "use_aclgraph" in kwargs
        or "use_aclgraph" in raw_opts
        or "npu.use_aclgraph" in raw_opts
        or "stax.cudagraphs" in raw_opts
    )
    use_aclgraph = settings.use_aclgraph
    if (
        use_aclgraph
        and settings.mode == "default"
        and not explicit_aclgraph
        and _count_compute_nodes(graph_module) < 4
    ):
        use_aclgraph = False

    # Stage 1: Stax Gen-3 Triton-Ascend fusion (skip re-lowering graphs that
    # already lowered to our custom FRACTAL_NZ / mega.swiglu / Triton-Ascend
    # fused ops, or single-node graphs already hitting native CANN aclnn).
    def _is_single_native_op(gm: Any) -> bool:
        nodes = [
            n for n in gm.graph.nodes
            if n.op in ("call_function", "call_method", "call_module")
        ]
        if len(nodes) != 1 or nodes[0].op != "call_function":
            return False
        tname = str(getattr(nodes[0].target, "__name__", nodes[0].target)).lower()
        return tname in (
            "matmul", "matmul.default", "mm", "mm.default", "bmm", "bmm.default",
            "linear", "linear.default", "rms_norm", "rms_norm.default",
            "layer_norm", "layer_norm.default", "native_layer_norm",
            "native_layer_norm.default", "softmax", "softmax.int",
            "_softmax", "_softmax.default",
        )

    used_stax = False
    compiled: Callable[..., Any] = graph_module
    use_stax = settings.use_stax and pre_folded == 0 and not _is_single_native_op(graph_module)
    if (
        use_stax
        and settings.mode in ("default", "reduce-overhead")
        and use_aclgraph
    ):
        from .. import _stax_npu

        if _stax_npu._should_use_native_aclgraph_fastpath(
            graph_module,
            example_inputs,
            cudagraphs_requested=True,
            max_autotune=bool(settings.max_autotune),
            dynamic=dynamic,
            strict_native=bool(settings.pass_through_build_failures),
        ):
            use_stax = False
    if use_stax:
        compiled, used_stax = _lower_with_stax(
            graph_module, example_inputs, settings, dynamic=dynamic
        )

    stage1_tag = "npu-stax" if used_stax else "npu-eager"

    # Stage 2: Native ACLGraph (NPUGraph) capture/replay on static-shape NPU regions.
    if use_aclgraph:
        skip = aclgraph_skip_reason(graph_module, example_inputs, dynamic=dynamic)
        if skip is None:
            tag = f"{stage1_tag}+aclgraph"
            runner = ACLGraphRunner(
                compiled,
                graph_module,
                example_inputs,
                settings,
                codegen_tag=tag,
            )
            _publish_tag(runner, tag, is_backward=is_backward)
            return runner
        log.debug("skipping ACLGraph wrap on npu region: %s", skip)
        try:
            graph_module._npu_aclgraph_skip_reason = skip
        except AttributeError:
            pass

    _publish_tag(compiled, stage1_tag, is_backward=is_backward)
    return compiled


# Expose full operator-graph lowering, symbolic shapes, decompositions, and
# joint-graph partitioning hooks so ``tp.compile(fn, backend="npu")`` composes
# identically with AOTAutograd training and dynamic shapes.
_backend.lowers_operator_graphs = True  # type: ignore[attr-defined]
_backend.supports_symbolic_shapes = True  # type: ignore[attr-defined]


def _trace_decompositions() -> Any:
    from tensorplay.compiler.backends.stax.op_lowerings import trace_decompositions

    return trace_decompositions()


def _partition_fn(*args: Any, **kwargs: Any) -> Any:
    from tensorplay.compiler.backends.stax.backend import stax as stax_backend

    return stax_backend.partition_fn(*args, **kwargs)


def _pre_grad_fn(graph_module: Any) -> Any:
    from tensorplay.compiler.backends.stax.backend import stax as stax_backend

    return stax_backend.pre_grad_fn(graph_module)


_backend.trace_decompositions = _trace_decompositions  # type: ignore[attr-defined]
_backend.partition_fn = _partition_fn  # type: ignore[attr-defined]
_backend.pre_grad_fn = _pre_grad_fn  # type: ignore[attr-defined]

try:
    from tensorplay.compiler import BackendCapabilities, declares_capabilities

    backend = declares_capabilities(
        BackendCapabilities(
            optional_deps=(),
        )
    )(_backend)
except ImportError:
    backend = _backend
