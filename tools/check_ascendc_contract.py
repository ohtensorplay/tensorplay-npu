#!/usr/bin/env python3
"""Keep the two halves of the fused-kernel ``dlopen`` in step.

The backend reaches a fused kernel through three names that have to agree:

* the device entry point in ``ascendc/kernels`` -- ``tp_<op>``;
* the launch stub in ``ascendc/host`` -- ``tp_<op>_launch``, which calls the
  generated ``aclrtlaunch_tp_<op>``;
* the string the backend passes to ``dlsym`` in ``tensorplay_npu/csrc``.

Nothing at run time notices when one of them drifts: the lookup simply fails
and the operator takes the operator-library composition, which is correct and
slower.  That is how the library sat unbuilt in the tree while every fused
operator quietly ran the slow path, so the names are checked here instead --
without a device, without the toolkit, and without building anything.

Usage: ``tools/check_ascendc_contract.py`` (from anywhere; exit status 1 lists
every disagreement).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "ascendc" / "kernels"
HOST = ROOT / "ascendc" / "host"
CSRC = ROOT / "tensorplay_npu" / "csrc"

# Device-only micro-probes: they exist to read a primitive's behaviour on the
# card, are launched by hand, and have neither a host stub nor a caller.
PROBES = {"ascendc/kernels/sel_probe.cpp"}

KERNEL_ENTRY = re.compile(r'extern\s+"C"\s+__global__\s+__aicore__\s+void\s+(tp_\w+)\s*\(')
HOST_STUB = re.compile(r'extern\s+"C"\s+int\s+(tp_\w+)\s*\(')
HOST_LAUNCH = re.compile(r"aclrtlaunch_(\w+)\s*\(")
DLSYM = re.compile(r'dlsym\s*\(\s*handle\s*,\s*"(\w+)"\s*\)')


def kernel_entries() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in sorted(KERNELS.glob("*.cpp")):
        if path.relative_to(ROOT).as_posix() in PROBES:
            continue
        for name in KERNEL_ENTRY.findall(path.read_text()):
            found[name] = path
    return found


def host_launch_symbols() -> tuple[dict[str, Path], dict[str, str]]:
    stubs: dict[str, Path] = {}
    launches: dict[str, str] = {}
    for path in sorted(HOST.glob("*.cpp")):
        text = path.read_text()
        for name in HOST_STUB.findall(text):
            stubs[name] = path
            targets = HOST_LAUNCH.findall(text)
            if targets:
                launches[name] = targets[0]
    return stubs, launches


def wanted_symbols() -> dict[str, Path]:
    wanted: dict[str, Path] = {}
    for path in sorted(CSRC.glob("*")):
        if path.suffix not in {".cpp", ".h"}:
            continue
        for name in DLSYM.findall(path.read_text()):
            wanted[name] = path
    return wanted


def library_output_dir() -> str:
    cmake = (ROOT / "ascendc" / "CMakeLists.txt").read_text()
    match = re.search(r"LIBRARY_OUTPUT_DIRECTORY\s+([^\s)]+)", cmake)
    return match.group(1) if match else ""


def main() -> int:
    problems: list[str] = []

    entries = kernel_entries()
    stubs, launches = host_launch_symbols()
    wanted = wanted_symbols()

    if not entries:
        problems.append("no device entry point found under ascendc/kernels")

    for entry, path in entries.items():
        stub = f"{entry}_launch"
        if stub not in stubs:
            problems.append(f"{path.name}: {entry} has no host stub named {stub}")
            continue
        target = launches.get(stub)
        if target != entry:
            problems.append(
                f"{stubs[stub].name}: {stub} launches {target or 'nothing'}, "
                f"but the kernel is {entry}"
            )

    for symbol, path in wanted.items():
        if symbol not in stubs:
            problems.append(
                f"{path.name}: looks up {symbol!r} through dlsym, "
                "but no host stub exports it"
            )

    csrc_text = "".join(
        p.read_text() for p in sorted(CSRC.glob("*")) if p.suffix in {".cpp", ".h"}
    )
    for stub, path in stubs.items():
        if stub not in wanted and stub not in csrc_text:
            problems.append(f"{path.name}: exports {stub}, which the backend never looks up")

    output = library_output_dir()
    if not output.endswith("tensorplay_npu/lib"):
        problems.append(
            f"ascendc/CMakeLists.txt writes the library to {output or 'nowhere'}; "
            "the loader only searches tensorplay_npu/lib"
        )

    if problems:
        print("ascendc contract:")
        for line in problems:
            print(f"  - {line}")
        return 1

    print(
        "ascendc contract: "
        f"{len(entries)} kernel(s), {len(stubs)} stub(s), "
        f"{len(wanted)} lookup(s), output tensorplay_npu/lib"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
