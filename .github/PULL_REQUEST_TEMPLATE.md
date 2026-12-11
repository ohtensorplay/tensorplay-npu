## Summary

<!-- What this PR does and why. -->

## Test plan

- [ ] `pytest tests` passes on an Ascend NPU with the CANN toolkit
- [ ] New kernels compare against the host (same shapes, dtypes, tolerances)
- [ ] No host-fallback regression for covered shapes
- [ ] `tools/device_acceptance.sh` ran on a card and its report is attached
      (required for kernel changes; add `--bench 60` when a number is claimed)

## Numbers

<!-- For a performance change: the case, both sides, and the command that
     produced them. A ratio without its command is not reviewable. -->

| case | before | after | torch_npu |
| --- | ---: | ---: | ---: |
|  |  |  |  |

## Notes

<!-- Stream ordering, dtype limitations, fallback paths, ... -->
