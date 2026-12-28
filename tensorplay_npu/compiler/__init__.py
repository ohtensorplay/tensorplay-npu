"""Next-gen Ascend NPU compiler backend (Stax Gen-3 + Triton-Ascend 3.6 + ACLGraph).

Registered under the ``tensorplay_compiler_backends`` entry-point group as
``"npu"`` so ``tensorplay.compile(model, backend="npu")`` lowers NPU regions
through Stax Triton-Ascend fusion and native CANN 9.2+ ACLGraph capture/replay.
"""

from .backend import backend
from .runtime import (
    ACLGraphError,
    ACLGraphInputDrift,
    ACLGraphManager,
    ACLGraphRunner,
    aclgraph_skip_reason,
    clear_aclgraph_cache,
)
from .settings import MODES, CompilationSettings, Settings, list_mode_options

__all__ = [
    "ACLGraphError",
    "ACLGraphInputDrift",
    "ACLGraphManager",
    "ACLGraphRunner",
    "CompilationSettings",
    "MODES",
    "Settings",
    "aclgraph_skip_reason",
    "backend",
    "clear_aclgraph_cache",
    "list_mode_options",
]
