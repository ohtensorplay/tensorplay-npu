"""Utilities for building custom Ascend extensions."""

from . import cpp_extension
from .cpp_extension import (
    AscendExtension,
    BuildExtension,
    NpuExtension,
    load,
    load_inline,
    resolve_npu_arch,
    resolve_symbol,
)

__all__ = [
    "AscendExtension",
    "BuildExtension",
    "NpuExtension",
    "cpp_extension",
    "load",
    "load_inline",
    "resolve_npu_arch",
    "resolve_symbol",
]
