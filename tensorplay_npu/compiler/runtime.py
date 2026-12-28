"""Next-gen ACLGraph capture, multi-shape caching, and replay engine.

Drives CANN 9.2+ ACLGraph (``tp.npu.NPUGraph`` + ``tp.npu.MemPool``) with
CUDAGraph-Trees-inspired ergonomics:

* **Multi-shape graph cache**: each distinct input ``(shape, stride, dtype,
  device)`` + scalar signature is captured once into its own ``NPUGraph``
  sharing a common ``MemPool``, up to ``max_graph_entries`` (LRU eviction).
* **Zero-copy direct binding + automatic drift promotion**: inputs that remain
  at the same device address across steps (such as model weights and static
  training buffers) are read directly with zero copy; inputs whose addresses
  change between steps (freshly allocated activations) are automatically
  promoted to graph-owned static staging buffers on first drift.
* **Capture-safe warmup & stream discipline**: warms up on a dedicated side
  stream before ``capture_begin`` (cloning mutated inputs so callers never see
  double writes), pins Triton's stream query to the capture stream, and always
  closes capture cleanly on error.
* **Safe fallback**: unsupported ops (host syncs, data-dependent shapes),
  mixed CPU/NPU graphs, or runtime capture failures fall back transparently to
  the underlying Stax/eager callable.
"""

from __future__ import annotations

import atexit
import collections
import logging
import threading
import weakref
from collections.abc import Callable, Sequence
from typing import Any

from .settings import CompilationSettings

__all__ = [
    "ACLGraphError",
    "ACLGraphInputDrift",
    "ACLGraphManager",
    "ACLGraphRunner",
    "aclgraph_skip_reason",
    "clear_aclgraph_cache",
]

log = logging.getLogger(__name__)

# Ops that synchronize with the host or produce data-dependent output shapes
# cannot be replayed safely inside an ACLGraph.
_UNSAFE_OPS = frozenset(
    {
        "item",
        "tolist",
        "numpy",
        "nonzero",
        "argwhere",
        "unique",
        "unique_consecutive",
        "masked_select",
        "_local_scalar_dense",
        "eigh",
        "_assert_scalar",
        "_assert_async",
    }
)

_OUT_OF_PLACE_EXCEPTIONS = frozenset({"requires_grad_", "retain_grad_"})
_PROMOTION_LIMIT = 8

_LIVE_MANAGERS: weakref.WeakSet["ACLGraphManager"] = weakref.WeakSet()
_LIVE_MANAGERS_LOCK = threading.Lock()
# Reuse one long-lived capture stream per NPU device across all graph managers
# so stream handles are never destroyed while allocator blocks recorded on them
# are still live or waiting to be reclaimed at interpreter teardown.
_CAPTURE_STREAMS: dict[int, Any] = {}
_CAPTURE_STREAMS_LOCK = threading.Lock()


def _shared_capture_stream(device_index: int) -> Any:
    idx = int(device_index)
    with _CAPTURE_STREAMS_LOCK:
        stream = _CAPTURE_STREAMS.get(idx)
        if stream is None:
            stream = _tp().npu.Stream(device=idx)
            _CAPTURE_STREAMS[idx] = stream
        return stream


class ACLGraphError(RuntimeError):
    """Raised on ACLGraph capture or replay contract violations."""


class ACLGraphInputDrift(ACLGraphError):
    """Raised when replay tensor inputs moved away from captured addresses."""

    def __init__(self, message: str, positions: Sequence[int] = ()) -> None:
        super().__init__(message)
        self.positions: tuple[int, ...] = tuple(int(p) for p in positions)


_TP_MOD: Any = None
_TP_TENSOR: Any = None


def _tp() -> Any:
    global _TP_MOD, _TP_TENSOR
    if _TP_MOD is None:
        import tensorplay as tp

        _TP_MOD = tp
        _TP_TENSOR = tp.Tensor
    return _TP_MOD


def _is_tensor(value: Any) -> bool:
    tensor_cls = _TP_TENSOR
    if tensor_cls is None:
        tensor_cls = _tp().Tensor
    return isinstance(value, tensor_cls)


def _is_npu_tensor(value: Any) -> bool:
    if not _is_tensor(value):
        return False
    device = getattr(value, "device", None)
    return getattr(device, "type", None) == "npu"


def _npu_graph_available() -> bool:
    try:
        tp = _tp()
        npu_mod = getattr(tp, "npu", None)
        if npu_mod is None or not npu_mod.is_available():
            return False
        return hasattr(npu_mod, "NPUGraph") or hasattr(npu_mod, "Graph")
    except Exception:
        return False


def _new_npu_graph() -> Any:
    tp = _tp()
    cls = getattr(tp.npu, "NPUGraph", None) or getattr(tp.npu, "Graph", None)
    if cls is None:
        raise ACLGraphError("tp.npu.NPUGraph is unavailable on this runtime")
    return cls()


def _target_name(node: Any) -> str:
    if node.op == "call_method":
        return str(node.target)
    return str(getattr(node.target, "__name__", node.target))


def _mutated_argument(node: Any) -> Any:
    if node.op not in ("call_function", "call_method"):
        return None
    schema = getattr(node.target, "_schema", None)
    if schema is not None and not isinstance(schema, str):
        written = []
        for idx, arg in enumerate(schema.arguments):
            if arg.alias_info is None or not arg.alias_info.is_write:
                continue
            if arg.name in node.kwargs:
                written.append(node.kwargs[arg.name])
            elif idx < len(node.args) and not arg.kwarg_only:
                written.append(node.args[idx])
        return tuple(written) if written else None
    out = node.kwargs.get("out")
    if out is not None:
        return out
    name = _target_name(node)
    if (
        name.endswith("_")
        and not name.startswith("__")
        and name not in _OUT_OF_PLACE_EXCEPTIONS
        and node.args
    ):
        return node.args[0]
    return None


def _region_writes_inputs(gm: Any) -> bool:
    if gm is None or not hasattr(gm, "graph"):
        return False
    if gm.meta.get("input_update_placeholders"):
        return True
    for node in gm.graph.nodes:
        if node.op not in ("call_function", "call_method"):
            continue
        tags = getattr(node.target, "tags", None)
        if tags and "maybe_aliasing_or_mutating" in tags:
            return True
        if _mutated_argument(node) is not None:
            return True
    return False


def aclgraph_skip_reason(
    gm: Any,
    example_inputs: Sequence[Any],
    *,
    dynamic: bool | None = None,
) -> str | None:
    """Return a human-readable skip reason if ``gm`` should not be ACLGraphed."""

    if dynamic is True:
        return "dynamic shapes requested"
    if not _npu_graph_available():
        return "NPUGraph runtime unavailable"

    npu_devices: set[int] = set()
    has_cpu = False
    for value in example_inputs:
        if _is_tensor(value):
            dev = value.device
            if dev.type == "npu":
                idx = dev.index
                npu_devices.add(0 if idx is None or idx < 0 else int(idx))
            elif dev.type != "meta":
                has_cpu = True

    if has_cpu:
        return "region contains non-NPU input tensors"
    if not npu_devices:
        return "region has no NPU tensor inputs"
    if len(npu_devices) > 1:
        return f"region spans multiple NPU devices: {sorted(npu_devices)}"

    if gm is not None and hasattr(gm, "graph"):
        for node in gm.graph.nodes:
            if node.op not in ("call_function", "call_method"):
                continue
            name = _target_name(node)
            if name in _UNSAFE_OPS:
                return f"incompatible op '{name}'"
            tags = getattr(node.target, "tags", None)
            if tags and (
                "cudagraph_unsafe" in tags or "data_dependent_output" in tags
            ):
                return f"incompatible tagged op '{name}'"
            val = node.meta.get("val")
            if _is_tensor(val):
                dev = val.device
                if dev.type == "cpu":
                    return f"graph produces CPU tensor at node '{node.name}'"
                if dev.type == "npu":
                    idx = dev.index
                    npu_devices.add(0 if idx is None or idx < 0 else int(idx))
                    if len(npu_devices) > 1:
                        return f"graph spans multiple NPU devices: {sorted(npu_devices)}"

    return None


def _layout_signature(args: Sequence[Any]) -> tuple[Any, ...]:
    sig: list[Any] = []
    append = sig.append
    for arg in args:
        if _is_tensor(arg):
            append((tuple(arg.shape), tuple(arg.stride()), arg.dtype, arg.device))
        else:
            append(("scalar", type(arg).__name__, arg))
    return tuple(sig)


def _stage_tensor(value: Any) -> Any:
    """Allocate a graph-owned static buffer matching ``value``'s shape & stride."""

    cloned = value.clone()
    if tuple(cloned.stride()) == tuple(value.stride()):
        return cloned
    try:
        staged = value.new_empty_strided(tuple(value.shape), tuple(value.stride()))
        staged.copy_(value)
        return staged
    except Exception:
        return None


def _clone_outputs(values: Sequence[Any]) -> list[Any]:
    return [v.clone() if _is_tensor(v) else v for v in values]


def _pin_triton_stream(stream_handle: int) -> Callable[[], None]:
    """Ensure Triton's active driver reports ``stream_handle`` during capture."""

    try:
        from triton.runtime import driver as triton_driver

        active = getattr(triton_driver, "_active", None)
        if active is None:
            return lambda: None
        original = active.get_current_stream
        was_instance = "get_current_stream" in vars(active)
    except Exception:
        return lambda: None

    def _pinned(device: Any = None) -> int:
        return stream_handle

    active.get_current_stream = _pinned

    def _restore() -> None:
        if was_instance:
            active.get_current_stream = original
        else:
            try:
                del active.get_current_stream
            except AttributeError:
                pass

    return _restore


class _GraphEntry:
    __slots__ = (
        "signature",
        "graph",
        "static_inputs",
        "static_outputs",
        "tensor_positions",
        "input_ptrs",
        "staged_positions",
        "single_output",
        "output_type",
        "replays",
    )

    def __init__(
        self,
        signature: tuple[Any, ...],
        graph: Any,
        static_inputs: list[Any],
        static_outputs: list[Any],
        tensor_positions: tuple[int, ...],
        input_ptrs: tuple[int, ...],
        staged_positions: frozenset[int],
        single_output: bool,
        output_type: type,
    ) -> None:
        self.signature = signature
        self.graph = graph
        self.static_inputs = static_inputs
        self.static_outputs = static_outputs
        self.tensor_positions = tensor_positions
        self.input_ptrs = input_ptrs
        self.staged_positions = staged_positions
        self.single_output = single_output
        self.output_type = output_type
        self.replays = 0

    def reset(self) -> None:
        self.static_inputs = []
        self.static_outputs = []
        reset_fn = getattr(self.graph, "reset", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass


class ACLGraphManager:
    """Multi-shape LRU cache of captured ``NPUGraph`` instances sharing one MemPool."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        max_entries: int = 16,
        warmup_iters: int = 2,
        capture_error_mode: str = "thread_local",
    ) -> None:
        self._device_index = int(device_index)
        self._max_entries = int(max_entries)
        self._warmup_iters = int(warmup_iters)
        self._capture_error_mode = capture_error_mode
        self._entries: collections.OrderedDict[tuple[Any, ...], _GraphEntry] = (
            collections.OrderedDict()
        )
        self._lock = threading.RLock()
        self._capture_stream: Any = None
        self._pool_handle: Any = None
        self.captures = 0
        self.replays = 0

        with _LIVE_MANAGERS_LOCK:
            _LIVE_MANAGERS.add(self)

    def _ensure_capture_resources(self) -> tuple[Any, Any]:
        tp = _tp()
        if self._capture_stream is None:
            self._capture_stream = _shared_capture_stream(self._device_index)
        if self._pool_handle is None:
            pool_fn = getattr(tp.npu, "graph_pool_handle", None)
            if callable(pool_fn):
                self._pool_handle = pool_fn()
        return self._capture_stream, self._pool_handle

    def get(self, signature: tuple[Any, ...]) -> _GraphEntry | None:
        entry = self._entries.get(signature)
        if entry is not None:
            self._entries.move_to_end(signature)
        return entry

    def capture(
        self,
        signature: tuple[Any, ...],
        fn: Callable[..., Any],
        args: Sequence[Any],
        *,
        staged_positions: frozenset[int] = frozenset(),
        warmup_on_copies: bool = False,
    ) -> _GraphEntry:
        tp = _tp()
        with self._lock:
            existing = self._entries.pop(signature, None)
            if existing is not None:
                existing.reset()

            while len(self._entries) >= self._max_entries:
                _, evicted = self._entries.popitem(last=False)
                evicted.reset()

            tensor_positions = tuple(
                idx for idx, arg in enumerate(args) if _is_tensor(arg)
            )
            static_inputs: list[Any] = []
            actual_staged: set[int] = set()
            for idx, arg in enumerate(args):
                if idx in staged_positions and _is_tensor(arg):
                    buf = _stage_tensor(arg)
                    if buf is not None:
                        static_inputs.append(buf)
                        actual_staged.add(idx)
                        continue
                static_inputs.append(arg)
            staged_frozen = frozenset(actual_staged)

            capture_stream, pool_handle = self._ensure_capture_resources()
            caller_stream = tp.npu.current_stream(self._device_index)
            capture_stream.wait_stream(caller_stream)

            graph = _new_npu_graph()
            with tp.npu.device(self._device_index):
                with tp.npu.stream(capture_stream):
                    restore_triton = _pin_triton_stream(capture_stream.npu_stream)
                    try:
                        for _ in range(self._warmup_iters):
                            warmup_args = (
                                [
                                    a.clone() if _is_tensor(a) else a
                                    for a in static_inputs
                                ]
                                if warmup_on_copies
                                else static_inputs
                            )
                            _ = fn(*warmup_args)
                        capture_stream.synchronize()

                        graph.capture_begin(
                            pool=pool_handle,
                            capture_error_mode=self._capture_error_mode,
                            stream=capture_stream,
                        )
                        try:
                            raw_outputs = fn(*static_inputs)
                        except BaseException:
                            try:
                                graph.capture_end()
                            except Exception:
                                pass
                            try:
                                graph.reset()
                            except Exception:
                                pass
                            raise
                        graph.capture_end()
                    finally:
                        restore_triton()

            caller_stream.wait_stream(capture_stream)

            # ``aclmdlRICaptureBegin``/``End`` records work into the graph
            # without executing it on the device; replay once now so
            # ``static_outputs`` carry the computed values for this first call.
            graph.replay()

            if isinstance(raw_outputs, (list, tuple)):
                single_output = False
                output_type = type(raw_outputs)
                out_list = list(raw_outputs)
            else:
                single_output = True
                output_type = type(raw_outputs)
                out_list = [raw_outputs]

            input_ptrs = tuple(
                int(static_inputs[pos].data_ptr()) for pos in tensor_positions
            )
            entry = _GraphEntry(
                signature=signature,
                graph=graph,
                static_inputs=static_inputs,
                static_outputs=out_list,
                tensor_positions=tensor_positions,
                input_ptrs=input_ptrs,
                staged_positions=staged_frozen,
                single_output=single_output,
                output_type=output_type,
            )
            self._entries[signature] = entry
            self.captures += 1
            return entry

    def replay(
        self,
        entry: _GraphEntry,
        args: Sequence[Any],
        *,
        clone_outputs: bool = True,
    ) -> Any:
        staged = entry.staged_positions
        moved: list[int] = []
        for pos, recorded_ptr in zip(entry.tensor_positions, entry.input_ptrs):
            if pos in staged:
                continue
            if int(args[pos].data_ptr()) != recorded_ptr:
                moved.append(pos)
        if moved:
            raise ACLGraphInputDrift(
                f"input tensor(s) moved at position(s) {moved}", moved
            )

        for pos in staged:
            entry.static_inputs[pos].copy_(args[pos])

        entry.graph.replay()
        entry.replays += 1
        self.replays += 1

        outputs = (
            _clone_outputs(entry.static_outputs)
            if clone_outputs
            else list(entry.static_outputs)
        )
        if entry.single_output:
            return outputs[0]
        return entry.output_type(outputs)

    def clear(self) -> None:
        with self._lock:
            for entry in self._entries.values():
                entry.reset()
            self._entries.clear()
            if self._capture_stream is not None:
                try:
                    self._capture_stream.synchronize()
                except Exception:
                    pass

    def __len__(self) -> int:
        return len(self._entries)


def clear_aclgraph_cache() -> None:
    """Release every cached ``NPUGraph`` across all live ``ACLGraphManager``s."""

    with _LIVE_MANAGERS_LOCK:
        managers = list(_LIVE_MANAGERS)
    for manager in managers:
        manager.clear()


def _atexit_cleanup() -> None:
    clear_aclgraph_cache()
    try:
        tp = _TP_MOD
        if tp is not None and hasattr(tp, "npu") and tp.npu.is_available():
            tp.npu.synchronize()
            tp.npu.empty_cache()
    except Exception:
        pass


atexit.register(_atexit_cleanup)


class ACLGraphRunner:
    """Callable wrapping a compiled/eager region with multi-shape ACLGraph replay."""

    def __init__(
        self,
        compiled: Callable[..., Any],
        graph_module: Any,
        example_inputs: Sequence[Any],
        settings: CompilationSettings,
        *,
        codegen_tag: str = "npu-stax+aclgraph",
    ) -> None:
        self._compiled = compiled
        self._settings = settings
        self._tensorplay_codegen = codegen_tag
        self._mutates_inputs = _region_writes_inputs(graph_module)
        self._is_backward = bool(
            getattr(graph_module, "meta", {}).get("aot_backward", False)
        )
        self._needs_eager_when_grad = not self._is_backward and not any(
            getattr(x, "requires_grad", False) for x in example_inputs
        )

        device_index = 0
        for value in example_inputs:
            if _is_npu_tensor(value):
                idx = value.device.index
                device_index = 0 if idx is None or idx < 0 else int(idx)
                break
        self._device_index = device_index
        self._manager = ACLGraphManager(
            device_index=device_index,
            max_entries=settings.max_graph_entries,
            warmup_iters=settings.warmup_iters,
            capture_error_mode=settings.capture_error_mode,
        )
        self._staged_by_sig: dict[tuple[Any, ...], frozenset[int]] = {}
        self._promotions_by_sig: dict[tuple[Any, ...], int] = {}
        self._fallback = False
        self._fallback_count = 0
        # Steady-state fast path: remember the last replayed entry and the exact
        # objects/shapes it matched so hot replay loops skip signature building.
        self._last_entry: _GraphEntry | None = None
        self._last_args: tuple[Any, ...] = ()
        self._last_shapes: tuple[Any, ...] = ()
        self._last_strides: tuple[Any, ...] = ()

    def _remember_fast(self, entry: _GraphEntry, args: Sequence[Any]) -> None:
        self._last_entry = entry
        self._last_args = tuple(args)
        self._last_shapes = tuple(
            a.shape if _is_tensor(a) else None for a in args
        )
        self._last_strides = tuple(
            a.stride() if _is_tensor(a) else None for a in args
        )

    def _try_fast_entry(self, args: Sequence[Any]) -> _GraphEntry | None:
        entry = self._last_entry
        if entry is None:
            return None
        last_args = self._last_args
        if len(args) != len(last_args):
            return None
        for arg, prev, shp, st in zip(
            args, last_args, self._last_shapes, self._last_strides
        ):
            if arg is prev:
                if shp is not None and (arg.shape != shp or arg.stride() != st):
                    return None
                continue
            return None
        return entry

    def _can_use_graph(self, args: Sequence[Any]) -> bool:
        if self._fallback:
            return False
        tp = _tp()
        if self._needs_eager_when_grad and tp.is_grad_enabled():
            if any(getattr(a, "requires_grad", False) for a in args):
                return False
        is_capturing = getattr(tp.npu, "is_current_stream_capturing", None)
        if callable(is_capturing) and is_capturing(self._device_index):
            return False
        return True

    def _capture_and_return(
        self,
        signature: tuple[Any, ...],
        args: Sequence[Any],
        staged: frozenset[int],
    ) -> Any:
        try:
            entry = self._manager.capture(
                signature,
                self._compiled,
                args,
                staged_positions=staged,
                warmup_on_copies=self._mutates_inputs,
            )
        except Exception as exc:
            if self._settings.pass_through_build_failures:
                raise
            log.warning(
                "ACLGraph capture failed (%s); falling back to compiled callable",
                exc,
            )
            self._fallback = True
            self._fallback_count += 1
            return self._compiled(*args)

        self._remember_fast(entry, args)
        outputs = (
            _clone_outputs(entry.static_outputs)
            if self._settings.clone_outputs
            else list(entry.static_outputs)
        )
        if entry.single_output:
            return outputs[0]
        return entry.output_type(outputs)

    def __call__(self, *args: Any) -> Any:
        if not self._can_use_graph(args):
            self._fallback_count += 1
            return self._compiled(*args)

        entry = self._try_fast_entry(args)
        signature: tuple[Any, ...] | None = None
        if entry is None:
            signature = _layout_signature(args)
            entry = self._manager.get(signature)
            if entry is None:
                staged = self._staged_by_sig.get(signature, frozenset())
                return self._capture_and_return(signature, args, staged)

        try:
            out = self._manager.replay(
                entry, args, clone_outputs=self._settings.clone_outputs
            )
            if self._last_entry is not entry:
                self._remember_fast(entry, args)
            return out
        except ACLGraphInputDrift as drift:
            self._last_entry = None
            if self._mutates_inputs:
                self._fallback_count += 1
                return self._compiled(*args)
            if signature is None:
                signature = entry.signature
            prev_staged = self._staged_by_sig.get(signature, frozenset())
            promotions = self._promotions_by_sig.get(signature, 0)
            if promotions >= _PROMOTION_LIMIT:
                # Stage all tensor inputs for this layout once drift is pervasive.
                new_staged = frozenset(entry.tensor_positions)
            else:
                new_staged = prev_staged | frozenset(drift.positions)
            self._staged_by_sig[signature] = new_staged
            self._promotions_by_sig[signature] = promotions + 1
            return self._capture_and_return(signature, args, new_staged)
        except Exception as exc:
            self._last_entry = None
            if self._settings.pass_through_build_failures:
                raise
            log.warning(
                "ACLGraph replay failed (%s); falling back to compiled callable",
                exc,
            )
            self._fallback = True
            self._fallback_count += 1
            return self._compiled(*args)

    def stats(self) -> dict[str, Any]:
        """Return capture/replay/fallback telemetry for diagnostics and tests."""

        return {
            "codegen": self._tensorplay_codegen,
            "mode": self._settings.mode,
            "entries": len(self._manager),
            "captures": self._manager.captures,
            "replays": self._manager.replays,
            "fallbacks": self._fallback_count,
            "fallback_active": self._fallback,
        }

    def clear(self) -> None:
        self._last_entry = None
        self._last_args = ()
        self._last_shapes = ()
        self._last_strides = ()
        self._manager.clear()
        self._staged_by_sig.clear()
        self._promotions_by_sig.clear()

    def close(self) -> None:
        self.clear()
