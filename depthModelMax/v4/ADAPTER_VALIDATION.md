# Adapter and Lambda validation status

The exact pinned upstream model sources and checkpoints were not available in the macOS repair environment. The
registry entries describe assumptions; none of the following has been verified here by a real upstream forward pass.

| Family | Pinned source | Status and next inspection |
|---|---|---|
| MoGe-2 ViT-B / ViT-S | `microsoft/MoGe@74fbce054ebed49800de42d0ad0e83495065719a` | Pending: local checkpoint loader, forward/infer signatures, masks, units, feature hooks and the focal/shift solver. The preflight contains a known/unknown-camera two-aspect comparison but it has not run. |
| MoGe-3 ViT-L | Same MoGe commit | Pending: loader, inference signature, refinement dependencies, output depth units, mask and normal shape/convention. Teacher cache use requires this contract. |
| Depth Anything 3 Metric | `ByteDance-Seed/depth-anything-3@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` | **Blocked**: inspect actual inference object fields, camera requirements, resize behavior and metric-depth conversion before enabling the adapter. No focal/300 conversion is applied. |
| UniDepthV2 | `lpiccinelli-eth/UniDepth@8d8cfe4c7ee15297099983607febf0d4f32eb3d6` | Pending: local checkpoint loader, input range, camera representation, returned fields and units. |
| Metric3D v2 | `YvanYin/Metric3D@eb5b6fac0dc155e4e52f576e304fbf11655ff339` | Pending: checkpoint keys, model config, inference signature, resize/padding and focal conversion. Loading now rejects unmatched keys. |

The initial campaign enables only MoGe-3 ViT-L and MoGe-2 ViT-B. DA3, Metric3D, UniDepthV2, and MoGe-2 ViT-S are
EXCLUDED and do not block this scope. Preflight verifies enabled checkpoint/source identity, then requires actual MoGe
official-inference parity and plausible metric scale in known- and unknown-camera modes. No GPU checks run while a critical
CPU prerequisite fails. None of those runtime checks has been executed on Lambda; the campaign must not launch until they pass.

The evaluation validity policy requires valid positive depth at every GT-scored pixel; measure its coverage on the
real baseline before assuming any candidate is eligible. Old teacher-cache shards and unchecksummed checkpoints are
rejected, not deleted or migrated. Hashing full dataset and teacher-cache content has a potentially substantial I/O
cost; measure this on Lambda before budgeting the campaign.

The stage-3 extension now retains its parent's learning rates and warmup when enabling encoder blocks, but the current
schedule still lacks a same-duration, frozen-encoder stage-3 continuation control. Do not attribute a stage-3 gain to
encoder unfreezing alone. Actual per-model compute, camera availability, gate behavior, data coverage and teacher/student
context differences also require measurement on the target host.

Tests using NumPy, Torch, checkpoint serialization, real processes, official model code or GPUs have not been executed
on the Mac. A successful syntax or standard-library test run is not evidence of upstream compatibility or campaign
readiness.
