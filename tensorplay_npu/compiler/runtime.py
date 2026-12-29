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
import sys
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
    "ACLGraphStaticBlock",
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
_PROMOTION_LIMIT = 3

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


class _ACLGraphOutputAliased(Exception):
    """Internal signal that a previous zero-copy output is still live in caller."""

    def __init__(self, positions: Sequence[int]) -> None:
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


def _layout_signature(
    args: Sequence[Any], live_positions: tuple[int, ...] | None = None
) -> tuple[Any, ...]:
    sig: list[Any] = []
    append = sig.append
    indices = range(len(args)) if live_positions is None else live_positions
    for idx in indices:
        arg = args[idx]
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


def _materialize_outputs(
    entry: "_GraphEntry", *, clone_outputs: bool
) -> list[Any]:
    """Return replay outputs with adaptive liveness-guarded zero-copy aliasing.

    When ``clone_outputs`` is ``True``, each output tensor not yet observed to
    outlive the next replay is returned as a zero-copy ``detach()`` wrapper
    recorded in ``entry.last_aliases``.  Before the next replay overwrites
    ``entry.static_outputs``, we check ``sys.getrefcount`` on each alias: if
    the caller dropped it (the steady-state training case for saved activations
    and zeroed gradients), replay runs with zero clones and zero downstream
    address drift; if the caller still holds it, that position is permanently
    promoted to ``entry.clone_positions`` without corrupting the live tensor.
    """

    static_outputs = entry.static_outputs
    if not clone_outputs:
        return list(static_outputs)

    clone_pos = entry.clone_positions
    out: list[Any] = []
    aliases: list[Any] = [None] * len(static_outputs)
    for idx, val in enumerate(static_outputs):
        if not _is_tensor(val):
            out.append(val)
        elif idx in clone_pos or getattr(val, "requires_grad", False):
            out.append(val.clone())
        else:
            alias = val.detach()
            aliases[idx] = alias
            out.append(alias)
    entry.last_aliases = aliases
    return out


def _pin_triton_stream(stream_handle: int) -> Callable[[], None]:
    """Ensure Triton's active driver reports ``stream_handle`` during capture."""

    if "triton" not in sys.modules:
        return lambda: None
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
        "unstaged_checks",
        "staged_pairs",
        "n_args",
        "fast_unstaged",
        "fast_unstaged_weak",
        "fast_staged",
        "fast_scalars",
        "clone_positions",
        "last_aliases",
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
        clone_positions: set[int] | None = None,
        *,
        n_args: int = 0,
        fast_unstaged: tuple[tuple[int, Any, int, Any], ...] = (),
        fast_unstaged_weak: tuple[tuple[int, int, Any, Any, Any, Any], ...] = (),
        fast_staged: tuple[tuple[int, Any, Any, Any, Any, Any], ...] = (),
        fast_scalars: tuple[tuple[int, type, Any], ...] = (),
    ) -> None:
        self.signature = signature
        self.graph = graph
        self.static_inputs = static_inputs
        self.static_outputs = static_outputs
        self.tensor_positions = tensor_positions
        self.input_ptrs = input_ptrs
        self.staged_positions = staged_positions
        self.unstaged_checks = tuple(
            (pos, ptr)
            for pos, ptr in zip(tensor_positions, input_ptrs)
            if pos not in staged_positions
        )
        self.staged_pairs = tuple(
            (pos, static_inputs[pos]) for pos in sorted(staged_positions)
        )
        self.n_args = n_args
        self.fast_unstaged = fast_unstaged
        self.fast_unstaged_weak = fast_unstaged_weak
        self.fast_staged = fast_staged
        self.fast_scalars = fast_scalars
        self.clone_positions: set[int] = (
            set(clone_positions) if clone_positions is not None else set()
        )
        self.last_aliases: list[Any] = [None] * len(static_outputs)
        self.single_output = single_output
        self.output_type = output_type
        self.replays = 0

    def reset(self) -> None:
        self.last_aliases = []
        self.fast_unstaged = ()
        self.fast_unstaged_weak = ()
        self.fast_staged = ()
        self.fast_scalars = ()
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
        clone_positions: set[int] | None = None,
        live_positions: tuple[int, ...] | None = None,
        retain_unstaged_identity: bool = False,
    ) -> _GraphEntry:
        tp = _tp()
        with self._lock:
            existing = self._entries.pop(signature, None)
            if existing is not None:
                if clone_positions is None:
                    clone_positions = set(existing.clone_positions)
                else:
                    clone_positions = set(clone_positions) | existing.clone_positions
                existing.reset()

            while len(self._entries) >= self._max_entries:
                _, evicted = self._entries.popitem(last=False)
                evicted.reset()

            live_set = (
                frozenset(live_positions)
                if live_positions is not None
                else frozenset(range(len(args)))
            )
            tensor_positions = tuple(
                idx for idx in sorted(live_set) if _is_tensor(args[idx])
            )
            static_inputs: list[Any] = []
            actual_staged: set[int] = set()
            for idx, arg in enumerate(args):
                if idx in staged_positions and idx in live_set and _is_tensor(arg):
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
            # Build single-pass fast-replay metadata. For forward/inference
            # regions, unstaged inputs are static weights/buffers whose Python
            # identity rarely changes; for backward regions, avoid strong refs
            # to caller activations so forward's alias refcounts stay accurate.
            fast_unstaged_list: list[tuple[int, Any, int, Any]] = []
            fast_unstaged_weak_list: list[tuple[int, int, Any, Any, Any, Any]] = []
            fast_staged_list: list[tuple[int, Any, Any, Any, Any, Any]] = []
            for pos, ptr in zip(tensor_positions, input_ptrs):
                t = static_inputs[pos]
                if pos in staged_frozen:
                    fast_staged_list.append(
                        (pos, t, t.shape, t.stride(), t.dtype, t.device)
                    )
                elif retain_unstaged_identity:
                    fast_unstaged_list.append((pos, t, ptr, t.shape))
                else:
                    fast_unstaged_weak_list.append(
                        (pos, ptr, t.shape, t.stride(), t.dtype, t.device)
                    )
            fast_scalars = tuple(
                (idx, type(args[idx]), args[idx])
                for idx in sorted(live_set)
                if not _is_tensor(args[idx])
            )
            kept_inputs = [
                (buf if idx in staged_frozen else None)
                for idx, buf in enumerate(static_inputs)
            ]
            entry = _GraphEntry(
                signature=signature,
                graph=graph,
                static_inputs=kept_inputs,
                static_outputs=out_list,
                tensor_positions=tensor_positions,
                input_ptrs=input_ptrs,
                staged_positions=staged_frozen,
                single_output=single_output,
                output_type=output_type,
                clone_positions=clone_positions,
                n_args=len(args),
                fast_unstaged=tuple(fast_unstaged_list),
                fast_unstaged_weak=tuple(fast_unstaged_weak_list),
                fast_staged=tuple(fast_staged_list),
                fast_scalars=fast_scalars,
            )
            self._entries[signature] = entry
            self.captures += 1
            return entry

    def replay_fast(
        self,
        entry: _GraphEntry,
        args: Sequence[Any],
        *,
        clone_outputs: bool = True,
    ) -> tuple[bool, Any]:
        """Single-pass layout+pointer validation and ACLGraph replay.

        Returns ``(True, outputs)`` on a steady-state hit, or ``(False, None)``
        when layout/shape/scalar metadata changed and the caller should fall
        back to signature lookup.  Raises ``ACLGraphInputDrift`` on pure
        address drift or ``_ACLGraphOutputAliased`` when a prior output is live.
        """

        if len(args) != entry.n_args:
            return False, None

        for pos, expected_type, expected_val in entry.fast_scalars:
            a = args[pos]
            if type(a) is not expected_type or a != expected_val:
                return False, None

        moved: list[int] | None = None
        for pos, obj, recorded_ptr, shp in entry.fast_unstaged:
            a = args[pos]
            if a is obj:
                if int(a.data_ptr()) != recorded_ptr:
                    if moved is None:
                        moved = [pos]
                    else:
                        moved.append(pos)
                elif a.shape != shp:
                    return False, None
            else:
                if not _is_tensor(a) or a.shape != shp:
                    return False, None
                if int(a.data_ptr()) != recorded_ptr:
                    if moved is None:
                        moved = [pos]
                    else:
                        moved.append(pos)

        for pos, recorded_ptr, shp, st, dt, dev in entry.fast_unstaged_weak:
            a = args[pos]
            if (
                not _is_tensor(a)
                or a.shape != shp
                or a.stride() != st
                or a.dtype != dt
                or a.device != dev
            ):
                return False, None
            if int(a.data_ptr()) != recorded_ptr:
                if moved is None:
                    moved = [pos]
                else:
                    moved.append(pos)

        for pos, _static_buf, shp, st, dt, dev in entry.fast_staged:
            a = args[pos]
            if (
                not _is_tensor(a)
                or a.shape != shp
                or a.stride() != st
                or a.dtype != dt
                or a.device != dev
            ):
                return False, None

        if moved is not None:
            raise ACLGraphInputDrift(
                f"input tensor(s) moved at position(s) {moved}", moved
            )

        if clone_outputs and entry.last_aliases:
            aliases = entry.last_aliases
            live: list[int] = []
            for idx in range(len(aliases)):
                if aliases[idx] is not None and sys.getrefcount(aliases[idx]) > 2:
                    live.append(idx)
            entry.last_aliases = [None] * len(aliases)
            if live:
                entry.clone_positions.update(live)
                raise _ACLGraphOutputAliased(live)

        for pos, static_buf, _shp, _st, _dt, _dev in entry.fast_staged:
            static_buf.copy_(args[pos])

        entry.graph.replay()
        entry.replays += 1
        self.replays += 1

        outputs = _materialize_outputs(entry, clone_outputs=clone_outputs)
        if entry.single_output:
            return True, outputs[0]
        return True, entry.output_type(outputs)

    def replay(
        self,
        entry: _GraphEntry,
        args: Sequence[Any],
        *,
        clone_outputs: bool = True,
    ) -> Any:
        moved: list[int] = []
        for pos, recorded_ptr in entry.unstaged_checks:
            if int(args[pos].data_ptr()) != recorded_ptr:
                moved.append(pos)
        if moved:
            raise ACLGraphInputDrift(
                f"input tensor(s) moved at position(s) {moved}", moved
            )

        if clone_outputs and entry.last_aliases:
            aliases = entry.last_aliases
            live: list[int] = []
            for idx in range(len(aliases)):
                # Refcount 2 == aliases[idx] + getrefcount() temporary arg.
                if aliases[idx] is not None and sys.getrefcount(aliases[idx]) > 2:
                    live.append(idx)
            entry.last_aliases = [None] * len(aliases)
            if live:
                entry.clone_positions.update(live)
                raise _ACLGraphOutputAliased(live)

        for pos, static_buf in entry.staged_pairs:
            static_buf.copy_(args[pos])

        entry.graph.replay()
        entry.replays += 1
        self.replays += 1

        outputs = _materialize_outputs(entry, clone_outputs=clone_outputs)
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
        self._drift_counts_by_sig: dict[tuple[Any, ...], dict[int, int]] = {}
        self._live_positions: tuple[int, ...] | None = self._compute_live_positions(
            graph_module, len(example_inputs)
        )
        self._initial_staged: frozenset[int] = self._compute_initial_staged(
            graph_module, example_inputs
        )
        self._fallback = False
        self._fallback_count = 0
        # Steady-state fast path: remember the last replayed entry for
        # single-pass validation without rebuilding layout tuples.
        self._last_entry: _GraphEntry | None = None

    @staticmethod
    def _compute_live_positions(
        graph_module: Any, n_inputs: int
    ) -> tuple[int, ...] | None:
        graph = getattr(graph_module, "graph", None)
        if graph is None:
            return None
        placeholders = list(getattr(graph, "placeholders", ()))
        if len(placeholders) != n_inputs or not placeholders:
            return None
        live = tuple(
            idx
            for idx, node in enumerate(placeholders)
            if len(getattr(node, "users", ())) > 0
        )
        return live if len(live) < n_inputs else None

    def _compute_initial_staged(
        self, graph_module: Any, example_inputs: Sequence[Any]
    ) -> frozenset[int]:
        """Pre-stage inputs known to change address every training step.

        * In an AOTAutograd training forward region (has ``requires_grad``
          parameters and no in-place input mutations), non-parameter tensor
          inputs (the per-step mini-batch tensors) almost always change
          address on step 2.  Pre-staging them on step 1 lets forward capture
          ONCE and keep its saved-activation addresses fixed for backward.
        * In an AOTAutograd backward region, incoming ``tangent*`` placeholders
          are freshly allocated each step by ``loss.backward()``; pre-staging
          them avoids an extra capture during timed steps.
        """

        if self._mutates_inputs:
            return frozenset()
        live_set = (
            frozenset(self._live_positions)
            if self._live_positions is not None
            else frozenset(range(len(example_inputs)))
        )
        staged: set[int] = set()
        if self._is_backward:
            graph = getattr(graph_module, "graph", None)
            if graph is not None:
                placeholders = list(getattr(graph, "placeholders", ()))
                for idx, (node, val) in enumerate(zip(placeholders, example_inputs)):
                    if idx not in live_set or not _is_tensor(val):
                        continue
                    name = str(getattr(node, "name", "")).lower()
                    if name.startswith("tangent") or name.startswith("grad_"):
                        staged.add(idx)
            return frozenset(staged)

        tp = _tp()
        if not tp.is_grad_enabled():
            return frozenset()

        has_params = any(
            idx in live_set and _is_tensor(x) and getattr(x, "requires_grad", False)
            for idx, x in enumerate(example_inputs)
        )
        if has_params:
            param_cls = getattr(getattr(tp, "nn", None), "Parameter", None)
            non_grad = [
                idx
                for idx, val in enumerate(example_inputs)
                if idx in live_set
                and _is_tensor(val)
                and not getattr(val, "requires_grad", False)
                and (param_cls is None or not isinstance(val, param_cls))
                and (val.numel() * val.element_size() <= 8 * 1024 * 1024)
            ]
            # Avoid pre-staging large static module buffer sets (e.g. dozens of
            # BatchNorm running_mean/running_var buffers or frozen LoRA weights /
            # KV/recurrent states); let drift promotion stage only inputs that
            # actually change address across steps.
            if len(non_grad) <= 12:
                staged.update(non_grad)
        return frozenset(staged)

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
                live_positions=self._live_positions,
                retain_unstaged_identity=not self._is_backward,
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

        self._last_entry = entry
        outputs = _materialize_outputs(
            entry, clone_outputs=self._settings.clone_outputs
        )
        if entry.single_output:
            return outputs[0]
        return entry.output_type(outputs)

    def __call__(self, *args: Any) -> Any:
        if not self._can_use_graph(args):
            self._fallback_count += 1
            return self._compiled(*args)

        entry = self._last_entry
        signature: tuple[Any, ...] | None = None
        try:
            if entry is not None:
                matched, out = self._manager.replay_fast(
                    entry, args, clone_outputs=self._settings.clone_outputs
                )
                if matched:
                    return out
                entry = None

            signature = _layout_signature(args, self._live_positions)
            entry = self._manager.get(signature)
            if entry is None:
                staged = self._staged_by_sig.get(signature)
                if staged is None:
                    staged = self._initial_staged
                    if staged:
                        self._staged_by_sig[signature] = staged
                return self._capture_and_return(signature, args, staged)

            out = self._manager.replay(
                entry, args, clone_outputs=self._settings.clone_outputs
            )
            self._last_entry = entry
            return out
        except _ACLGraphOutputAliased:
            # Caller still holds an output from the previous replay; run the
            # underlying callable once so those live outputs stay untouched.
            # Subsequent replays automatically clone those specific outputs.
            return self._compiled(*args)
        except ACLGraphInputDrift as drift:
            self._last_entry = None
            if self._mutates_inputs:
                self._fallback_count += 1
                return self._compiled(*args)
            if signature is None:
                assert entry is not None
                signature = entry.signature
            prev_staged = self._staged_by_sig.get(signature, frozenset())
            promotions = self._promotions_by_sig.get(signature, 0)
            counts = self._drift_counts_by_sig.setdefault(signature, {})
            for pos in drift.positions:
                counts[pos] = counts.get(pos, 0) + 1
            if promotions >= _PROMOTION_LIMIT:
                # Stage all live tensor inputs for this layout once drift is pervasive.
                assert entry is not None
                new_staged = frozenset(entry.tensor_positions)
            elif (
                promotions == 0
                and self._is_backward
                and len(drift.positions) > 8
            ):
                assert entry is not None
                tangent_stage = (
                    frozenset({0})
                    if 0 in drift.positions and 0 in entry.tensor_positions
                    else frozenset()
                )
                new_staged = prev_staged | tangent_stage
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
        self._manager.clear()
        self._staged_by_sig.clear()
        self._promotions_by_sig.clear()
        self._drift_counts_by_sig.clear()

    def close(self) -> None:
        self.clear()


class _StaticBlockEntry:
    __slots__ = (
        "graph",
        "static_inputs",
        "static_states",
        "static_outputs",
        "input_ptrs",
        "state_ptrs",
    )

    def __init__(
        self,
        graph: Any,
        static_inputs: tuple[Any, ...],
        static_states: tuple[Any, ...],
        static_outputs: tuple[Any, ...],
    ) -> None:
        self.graph = graph
        self.static_inputs = static_inputs
        self.static_states = static_states
        self.static_outputs = static_outputs
        self.input_ptrs = tuple(int(t.data_ptr()) for t in static_inputs)
        self.state_ptrs = tuple(int(t.data_ptr()) for t in static_states)

    def reset(self) -> None:
        try:
            self.graph.reset()
        except Exception:
            pass
        self.static_inputs = ()
        self.static_states = ()
        self.static_outputs = ()
        self.input_ptrs = ()
        self.state_ptrs = ()


class ACLGraphStaticBlock:
    """Zero-copy state-persistent ACLGraph wrapper for static decode blocks.

    Captures ``fn(inputs, states) -> (outputs, next_states)`` once per distinct
    ``(shape, stride, dtype, device)`` signature on ``device_index``.  Inside
    the captured graph, ``next_states`` are written back into the persistent
    ``static_states`` buffers in-place, so autoregressive decode steps 2..N
    pass back ``static_states`` with identical device addresses (zero state
    staging copies, zero output clones, single ``aclmdlRIExecuteAsync`` replay).
    """

    def __init__(
        self,
        fn: Callable[[tuple[Any, ...], tuple[Any, ...]], tuple[tuple[Any, ...], tuple[Any, ...]]],
        *,
        device_index: int = 0,
        pool: Any = None,
        max_entries: int = 8,
        capture_error_mode: str = "thread_local",
    ) -> None:
        self._fn = fn
        self._device_index = int(device_index)
        self._pool = pool
        self._max_entries = max(1, int(max_entries))
        self._capture_error_mode = str(capture_error_mode)
        self._entries: collections.OrderedDict[tuple[Any, ...], _StaticBlockEntry] = (
            collections.OrderedDict()
        )
        self._lock = threading.RLock()
        self.captures = 0
        self.replays = 0
        with _LIVE_MANAGERS_LOCK:
            _LIVE_MANAGERS.add(self)  # type: ignore[arg-type]

    def _ensure_pool(self) -> Any:
        if self._pool is None:
            self._pool = _tp().npu.MemPool()
        return self._pool

    @staticmethod
    def _sig(
        inputs: tuple[Any, ...], states: tuple[Any, ...]
    ) -> tuple[Any, ...]:
        return (
            tuple(
                (tuple(t.shape), tuple(t.stride()), str(t.dtype), str(t.device))
                for t in inputs
            ),
            tuple(
                (tuple(t.shape), tuple(t.stride()), str(t.dtype), str(t.device))
                for t in states
            ),
        )

    def _capture(
        self,
        sig: tuple[Any, ...],
        inputs: tuple[Any, ...],
        states: tuple[Any, ...],
    ) -> _StaticBlockEntry:
        tp = _tp()
        dev = self._device_index
        pool = self._ensure_pool()
        cap_stream = _shared_capture_stream(dev)
        caller_stream = tp.npu.current_stream(dev)

        with tp.npu.device(dev):
            static_inputs = tuple(t.detach().clone() for t in inputs)
            static_states = tuple(t.detach().clone() for t in states)
            warm_inputs = tuple(t.detach().clone() for t in inputs)
            warm_states = tuple(t.detach().clone() for t in states)

            # Synchronize caller stream before switching to the shared capture
            # stream so all input/state data and weights are visible.
            ev_in = tp.npu.Event()
            ev_in.record(caller_stream)
            cap_stream.wait_event(ev_in)

            graph = tp.npu.NPUGraph()
            with tp.npu.stream(cap_stream):
                # Warmup once on clones so lazy Triton/aclnn caches init.
                _ = self._fn(warm_inputs, warm_states)
                del warm_inputs, warm_states
                cap_stream.synchronize()

                restore_triton = _pin_triton_stream(int(cap_stream.npu_stream))
                try:
                    with tp.npu.graph(
                        graph,
                        pool=pool,
                        stream=cap_stream,
                        capture_error_mode=self._capture_error_mode,
                    ):
                        static_outputs, next_states = self._fn(
                            static_inputs, static_states
                        )
                        if len(next_states) != len(static_states):
                            raise ACLGraphError(
                                f"state arity mismatch: expected {len(static_states)}, "
                                f"got {len(next_states)}"
                            )
                        for ss, ns in zip(static_states, next_states):
                            if int(ss.data_ptr()) != int(ns.data_ptr()):
                                ss.copy_(ns)
                finally:
                    restore_triton()

            cap_stream.synchronize()
            entry = _StaticBlockEntry(
                graph=graph,
                static_inputs=static_inputs,
                static_states=static_states,
                static_outputs=tuple(static_outputs),
            )
            if len(self._entries) >= self._max_entries:
                _, evicted = self._entries.popitem(last=False)
                evicted.reset()
            self._entries[sig] = entry
            self.captures += 1
            return entry

    def __call__(
        self,
        inputs: Sequence[Any],
        states: Sequence[Any],
    ) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        in_t = tuple(inputs)
        st_t = tuple(states)
        sig = self._sig(in_t, st_t)
        tp = _tp()
        dev = self._device_index

        with self._lock:
            entry = self._entries.get(sig)
            if entry is None:
                entry = self._capture(sig, in_t, st_t)
            else:
                self._entries.move_to_end(sig)

            with tp.npu.device(dev):
                for src, dst, dst_ptr in zip(
                    in_t, entry.static_inputs, entry.input_ptrs
                ):
                    if int(src.data_ptr()) != dst_ptr:
                        dst.copy_(src)
                for src, dst, dst_ptr in zip(
                    st_t, entry.static_states, entry.state_ptrs
                ):
                    if int(src.data_ptr()) != dst_ptr:
                        dst.copy_(src)
                entry.graph.replay()
            self.replays += 1
            return entry.static_outputs, entry.static_states

    def clear(self) -> None:
        with self._lock:
            for entry in self._entries.values():
                entry.reset()
            self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
