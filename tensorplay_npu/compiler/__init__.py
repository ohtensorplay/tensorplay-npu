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
    ACLGraphStaticBlock,
    aclgraph_skip_reason,
    clear_aclgraph_cache,
)
from .settings import MODES, CompilationSettings, Settings, list_mode_options
from .triton_gdn import (
    triton_gdn_available,
    triton_gdn_chunk_decay,
    triton_gdn_chunk_decay_bwd,
    triton_gdn_chunk_decay_fwd,
    triton_gdn_gated_rms_norm,
    triton_gdn_qkv_prep,
    triton_gdn_recurrent_step,
)

__all__ = [
    "ACLGraphError",
    "ACLGraphInputDrift",
    "ACLGraphManager",
    "ACLGraphRunner",
    "ACLGraphStaticBlock",
    "CompilationSettings",
    "MODES",
    "Settings",
    "aclgraph_skip_reason",
    "backend",
    "clear_aclgraph_cache",
    "list_mode_options",
    "triton_gdn_available",
    "triton_gdn_chunk_decay",
    "triton_gdn_chunk_decay_bwd",
    "triton_gdn_chunk_decay_fwd",
    "triton_gdn_gated_rms_norm",
    "triton_gdn_qkv_prep",
    "triton_gdn_recurrent_step",
]
