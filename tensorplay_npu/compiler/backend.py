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


def _backend(
    graph_module: Any,
    example_inputs: list[Any],
    **kwargs: Any,
) -> Callable[..., Any]:
    _ensure_npu_ready()
    settings = CompilationSettings.from_kwargs(kwargs)
    dynamic = kwargs.get("dynamic")
    is_backward = bool(getattr(graph_module, "meta", {}).get("aot_backward", False))

    # Fold Conv + BatchNorm in inference graphs before Stax / ACLGraph capture
    # so ResNet/CNN serving eliminates redundant BatchNorm launches and HBM I/O.
    if settings.fusion and not is_backward:
        try:
            _fold_inference_conv_bn(
                graph_module, example_inputs, is_backward=is_backward
            )
        except Exception:
            log.debug("inference conv+bn folding skipped", exc_info=True)

    # Stage 1: Stax Gen-3 Triton-Ascend fusion (unless eager-graph mode or
    # large static-shape model graph under reduce-overhead where native CANN
    # 9.2 AscendC aclnn + ACLGraph beats CUDA-shaped Triton codegen).
    used_stax = False
    compiled: Callable[..., Any] = graph_module
    use_stax = settings.use_stax
    if (
        use_stax
        and settings.mode in ("default", "reduce-overhead")
        and settings.use_aclgraph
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
    if settings.use_aclgraph:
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
