# Contributing to tensorplay-npu

Thanks for helping!  This backend is small and deliberately follows the
patterns of the TensorPlay out-of-tree device slot.  Please keep changes in
the same style so the whole file stays readable in one pass.

## Development setup

You need a machine with:

- a Huawei Ascend NPU card and the **CANN toolkit**
  (`/usr/local/Ascend/cann-8.5.0`, or set `ASCEND_TOOLKIT_HOME`);
- TensorPlay installed (`pip install tensorplay`) or a checkout on
  `PYTHONPATH`;
- Python 3.10+ and `pytest`.

```bash
pip install -e .[dev]
pre-commit install --hook-type pre-commit --hook-type commit-msg
pytest tests
```

The tests compare every kernel against the same computation on the host and
skip cleanly when no toolkit or device is present.  A change to a kernel needs
the suite run **on a card**, which is what `tools/device_acceptance.sh` is for:
it checks the fused-kernel library, runs the suite, and writes a report a pull
request can attach.

## Quality gates

| Gate | Runs where | Command |
| --- | --- | --- |
| lint | pre-commit and CI | `ruff check tensorplay_npu tools` |
| fused-kernel contract | pre-commit and CI | `python tools/check_ascendc_contract.py` |
| release metadata | pre-commit and CI | `python tools/check_release.py` |
| commit shape | commit-msg hook and CI | `python tools/check_commits.py --range origin/main..HEAD` |
| suite | CI (structure), a card (numerics) | `tools/device_acceptance.sh` |

The hosted lanes have no Ascend card, so they check structure only.  A kernel
change whose report says it ran on a card is the difference between a reviewed
change and a hopeful one.

## Adding or changing a kernel

- Kernels live in `tensorplay_npu/csrc/*.cpp`, grouped by area
  (`CopyKernels`, `BinaryKernels`, `UnaryKernels`, `MatmulKernels`,
  `ReduceKernels`).
- Cast a kernel to its exact signature from
  `tensorplay/ops/KernelSignatures.h` (`sig::add__Tensor`, ...) so a mismatch
  is a compile error, not undefined behaviour.
- Follow the host kernels' conventions exactly (statistics shapes and
  dtypes, mask dtypes, which total a reduction reports) so a forward on the
  device pairs with a backward on either side.
- If the device kernel does not cover an input (shape, dtype, stride), fall
  back to the host path instead of guessing.
- Add a case to `tests/` that checks the device result against the host.
- New operator-library calls need the `aclnnXxxGetWorkspaceSize` /
  `aclnnXxx` pair; add the symbol to `AscendOpApi.*` rather than resolving
  it at each call site.

## Fused Ascend C kernels

A fused kernel replaces a chain of operator-library calls with one device pass.
They are optional at run time, which makes a build that never happened
invisible — so the build is scripted and checked:

```bash
tools/build_ascendc.sh
tools/build_ascendc.sh --check
```

`tools/check_ascendc_contract.py` runs in CI and keeps the device entry point,
the host stub, the `dlsym` string and the output directory agreeing.  See
`ascendc/README.md` for the layout and the two toolkit-layout problems the
script solves.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/): `type(scope):
summary`, at most 72 characters, no trailing period.

- types: `build`, `chore`, `ci`, `docs`, `feat`, `fix`, `perf`, `refactor`,
  `release`, `revert`, `style`, `test`;
- scopes: `allocator`, `bench`, `build`, `ci`, `compiler`, `deps`, `docs`,
  `kernels`, `npu`, `release`, `runtime`, `test`.

The lists live in `tools/check_commits.py` and are enforced by the commit-msg
hook and by CI.

## Reporting issues

Include:

- the Ascend card (`npu-smi info`) and the CANN toolkit version
  (`ASCEND_TOOLKIT_HOME`);
- the TensorPlay and `tensorplay-npu` versions;
- a minimal reproducer.

Security reports do not go in the issue tracker; see `SECURITY.md`.
