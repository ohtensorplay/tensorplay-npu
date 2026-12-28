"""Compilation settings for the next-gen ``npu`` hybrid compiler backend.

The ``npu`` backend combines Stax Gen-3 Triton-Ascend kernel fusion with
native CANN 9.2+ ACLGraph (``tp.npu.NPUGraph``) capture/replay and
multi-shape graph caching — zero offline ONNX export or ATC subprocesses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = ["CompilationSettings", "Settings", "MODES", "list_mode_options"]

#: Supported optimization modes for ``tp.compile(..., backend="npu", mode=...)``.
_MODE_PRESETS: dict[str, dict[str, Any]] = {
    "default": {
        "use_stax": True,
        "use_aclgraph": True,
        "max_autotune": False,
        "coordinate_descent_tuning": False,
        "fusion": True,
    },
    "reduce-overhead": {
        "use_stax": True,
        "use_aclgraph": True,
        "max_autotune": False,
        "coordinate_descent_tuning": False,
        "fusion": True,
        "warmup_iters": 2,
    },
    "max-autotune": {
        "use_stax": True,
        "use_aclgraph": True,
        "max_autotune": True,
        "coordinate_descent_tuning": True,
        "fusion": True,
    },
    "max-autotune-no-aclgraph": {
        "use_stax": True,
        "use_aclgraph": False,
        "max_autotune": True,
        "coordinate_descent_tuning": True,
        "fusion": True,
    },
    "max-autotune-no-cudagraphs": {
        "use_stax": True,
        "use_aclgraph": False,
        "max_autotune": True,
        "coordinate_descent_tuning": True,
        "fusion": True,
    },
    "eager-graph": {
        "use_stax": False,
        "use_aclgraph": True,
        "max_autotune": False,
        "coordinate_descent_tuning": False,
        "fusion": False,
    },
}

MODES: tuple[str, ...] = tuple(_MODE_PRESETS.keys())

_CAPTURE_ERROR_MODES = frozenset({"global", "thread_local", "relaxed"})

_OPTION_KEYS = frozenset(
    {
        "mode",
        "use_stax",
        "use_aclgraph",
        "max_autotune",
        "coordinate_descent_tuning",
        "freezing",
        "fusion",
        "max_graph_entries",
        "warmup_iters",
        "clone_outputs",
        "capture_error_mode",
        "pass_through_build_failures",
    }
)

# Keywords injected by ``tensorplay.compile`` that describe the region rather
# than backend options.
_FRONTEND_KEYS = frozenset({"options", "name", "dynamic", "strict_native"})


def list_mode_options(mode: str | None = None) -> dict[str, Any]:
    """Return the option preset for ``mode``, or all mode presets if ``None``."""

    if mode is None:
        return {name: dict(preset) for name, preset in _MODE_PRESETS.items()}
    if mode not in _MODE_PRESETS:
        raise ValueError(
            f"unsupported npu compiler mode {mode!r}; expected one of {MODES}"
        )
    return dict(_MODE_PRESETS[mode])


@dataclass(frozen=True)
class CompilationSettings:
    """Immutable configuration for one ``backend="npu"`` compiled region."""

    #: Optimization preset: ``"default"``, ``"reduce-overhead"``,
    #: ``"max-autotune"``, ``"max-autotune-no-aclgraph"``, or ``"eager-graph"``.
    mode: str = "default"
    #: Enable Stax Gen-3 Triton-Ascend lowering/fusion before graph capture.
    use_stax: bool = True
    #: Enable native CANN ACLGraph (``NPUGraph``) capture and replay.
    use_aclgraph: bool = True
    #: Enable Stax + Triton exhaustive autotuning.
    max_autotune: bool = False
    #: Enable coordinate-descent refinement during autotuning.
    coordinate_descent_tuning: bool = False
    #: Fold constant inference weights inside Stax.
    freezing: bool = False
    #: Enable Stax kernel fusion and pattern matching.
    fusion: bool = True
    #: Maximum distinct input shape/layout entries cached per region.
    max_graph_entries: int = 16
    #: Warmup runs on the capture stream before ``capture_begin``.
    warmup_iters: int = 2
    #: Clone captured graph outputs on replay so callers never observe aliasing.
    clone_outputs: bool = True
    #: ACLGraph capture error mode: ``"thread_local"``, ``"global"``, ``"relaxed"``.
    capture_error_mode: str = "thread_local"
    #: Raise compilation / capture failures instead of falling back cleanly.
    pass_through_build_failures: bool = False

    def __post_init__(self) -> None:
        if self.mode not in _MODE_PRESETS:
            raise ValueError(
                f"unsupported npu compiler mode {self.mode!r}; expected one of {MODES}"
            )
        if not isinstance(self.max_graph_entries, int) or self.max_graph_entries < 1:
            raise ValueError(
                f"max_graph_entries must be a positive int, got {self.max_graph_entries!r}"
            )
        if not isinstance(self.warmup_iters, int) or self.warmup_iters < 1:
            raise ValueError(
                f"warmup_iters must be a positive int, got {self.warmup_iters!r}"
            )
        if self.capture_error_mode not in _CAPTURE_ERROR_MODES:
            raise ValueError(
                f"unsupported capture_error_mode {self.capture_error_mode!r}; "
                f"expected one of {sorted(_CAPTURE_ERROR_MODES)}"
            )

    @classmethod
    def from_kwargs(cls, kwargs: Mapping[str, Any]) -> "CompilationSettings":
        """Build settings from ``tp.compile(..., backend="npu", mode=..., options=...)``."""

        raw_options = kwargs.get("options")
        if raw_options is not None and not isinstance(raw_options, Mapping):
            raise TypeError(
                f"npu backend options must be a mapping, got {type(raw_options).__name__}"
            )
        options = dict(raw_options or {})

        # Support convenient ``npu.*`` / ``stax.*`` prefixed option aliases.
        normalized_options: dict[str, Any] = {}
        for key, value in options.items():
            if key.startswith("npu."):
                key = key[4:]
            elif key == "stax.cudagraphs":
                key = "use_aclgraph"
            elif key == "stax.max_autotune":
                key = "max_autotune"
            elif key == "stax.coordinate_descent_tuning":
                key = "coordinate_descent_tuning"
            elif key == "stax.freezing":
                key = "freezing"
            elif key == "stax.fusion":
                key = "fusion"
            normalized_options[key] = value

        unknown_kw = set(kwargs) - _OPTION_KEYS - _FRONTEND_KEYS
        unknown_opt = set(normalized_options) - _OPTION_KEYS
        unknown = unknown_kw | unknown_opt
        if unknown:
            raise TypeError(
                f"npu backend received unsupported option(s): {sorted(unknown)}"
            )

        mode = kwargs.get("mode")
        if "mode" in normalized_options:
            if mode is not None:
                raise TypeError("npu backend option 'mode' given twice")
            mode = normalized_options.pop("mode")
        resolved_mode = "default" if mode is None else str(mode)
        if resolved_mode not in _MODE_PRESETS:
            raise ValueError(
                f"unsupported npu compiler mode {resolved_mode!r}; expected one of {MODES}"
            )

        payload: dict[str, Any] = {"mode": resolved_mode}
        payload.update(_MODE_PRESETS[resolved_mode])

        if kwargs.get("strict_native") and "pass_through_build_failures" not in normalized_options:
            payload["pass_through_build_failures"] = True

        for key in _OPTION_KEYS - {"mode"}:
            in_opt = key in normalized_options
            in_kw = key in kwargs
            if in_opt and in_kw:
                raise TypeError(f"npu backend option {key!r} given twice")
            if in_opt:
                payload[key] = normalized_options[key]
            elif in_kw:
                payload[key] = kwargs[key]

        return cls(**payload)


Settings = CompilationSettings
