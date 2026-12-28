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


def _backend(
    graph_module: Any,
    example_inputs: list[Any],
    **kwargs: Any,
) -> Callable[..., Any]:
    _ensure_npu_ready()
    settings = CompilationSettings.from_kwargs(kwargs)
    dynamic = kwargs.get("dynamic")
    is_backward = bool(getattr(graph_module, "meta", {}).get("aot_backward", False))

    # Stage 1: Stax Gen-3 Triton-Ascend fusion (unless eager-graph mode or
    # large static-shape model graph under reduce-overhead where native CANN
    # 9.2 AscendC aclnn + ACLGraph beats CUDA-shaped Triton codegen).
    used_stax = False
    compiled: Callable[..., Any] = graph_module
    use_stax = settings.use_stax
    if use_stax and settings.mode == "reduce-overhead" and settings.use_aclgraph:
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
