# V6 Session 5 — user prompt (verbatim), saved 2026-12-18 before substantial work

Begin V6 Session 5: Controlled Multi-View Metric Supervision.

Read AGENTS.md, CURRENT_STATE.md, NEXT_EXPERIMENTS.md,
and all four V6 session reports before proceeding.

Session 4 established that representation adaptation on
the existing cohort does not produce transferable metric
information. Do not repeat those experiments.

We are changing the supervision and data, not increasing
model capacity.

Environment:
- MacBook, MPS, 32 GB unified memory.
- Always activate:
  source /Users/Shared/Code/Globals/globalEnv/bin/activate
- No shared environment modifications.
- One heavy compute job at a time.
- No paid compute or remote machines.

Data authorization:
- Maximum additional downloads: 4 GB.
- Existing cumulative downloads: 17,281,869,330 bytes.
- Preserve the original 30 GB cumulative campaign cap.
- Prioritize AV2 calibration and metric ego poses.
- Investigate and acquire a suitable ETH3D subset.
- Verify download sizes, licensing, camera calibration,
  depth conventions, overlapping views and scene identity.
- Do not bypass dataset access restrictions.
- Delete temporary downloaded data once verified results
  and reproducibility manifests are saved.

Phase 1: Establish geometric correctness.
Implement metric reprojection between calibrated views.
Account for occlusion, invalid pixels and moving objects.
Validate every transformation using synthetic unit tests
and real ground truth before evaluating model outputs.

Phase 2: Diagnose the foundations.
Measure cross-view depth consistency for frozen MoGe-2
ViT-B, ViT-L and FoundationGeo where feasible.
Separate focal error, global scale error and local geometry
error. Determine whether metric-pose supervision contains
useful information beyond ordinary per-image depth labels.

Phase 3: Conditional training.
Only if Phase 2 establishes useful supervision, implement
a small ViT-B prototype using calibrated cross-view metric
supervision alongside ordinary supervised depth loss.

Compare:
- Unmodified foundation.
- Constant calibration.
- Ordinary single-image supervised training.
- Identical training with cross-view supervision.

Use matched training budgets and scene-disjoint partitions.
Start at 150 steps, then extend to 600 and 2,000 steps only
if held-out results justify it.

Multiple images, true poses and ground-truth intrinsics may
be used during training, but never at unknown-camera
deployment. Inference must remain single-image.

Do not weaken the existing generalization gate.
Insufficient statistical power must be reported as
inconclusive, not as a pass.

Never access the locked confirmation or final partitions.

Preserve all previous experiments.
Maintain per-image metrics, experiment logs, checkpoints,
download accounting, SHA-256 manifests and negative results.

Save the final report as:
V6_MULTIVIEW_SUPERVISION_REPORT.md

Stop if evidence does not justify additional training.
Do not fill available compute time with unproductive runs.

Storage management authorization:

You may delete previously downloaded datasets, reproducible
feature caches, unused pretrained weights and intermediate
checkpoints to make room for new experiments.

Before deletion, verify that:
- Experimental results and logs are preserved.
- Dataset sources, splits and checksums are recorded.
- No queued experiment depends on the files.
- Important trained checkpoints remain available.

Never delete archived Lambda evidence or unique research
artifacts. Record every deletion in a cleanup ledger.

The 30 GB cumulative download limit remains unchanged.
You may dynamically manage local storage within that limit.
