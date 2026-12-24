# Frozen plan (written after the dev run, before any judge-half look)

Ideas: shared-bias-1, error-model-1, other-fields-3, tested as one family. Code: `test.py` (frozen). Dev output: `result_dev.json`.

## Method
- e from `lib.published`, no intrinsics. Ensemble e = mean of the four members' e. This approximates the median of the log-averaged map; the maps do not exist here.
- Delta = mean over MoGe-2, UniDepthV2, UniK3D of (e_ViT-L - e_ViT-S). Truth cancels. new = base + k*Delta.
- One pooled k per held-out set, grid -0.5..2 step 0.01, minimising set-averaged |e| (mean per scene, then per set) on the DEV half of the other six sets, on the ensemble arm. Frozen values (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER):
  - ensemble arm: .08 .11 .13 .05 .08 .03 .04 (also applied to each single large model)
  - three-large-model arm (other-fields-3 comparator, fitted on that arm): .11 .12 .17 .09 .15 .03 .02
  - per-lineage own k (needed for the "per lineage" rules): as in result_dev.json
- Images where a model is missing keep the base (none missing).

## Judge calls
Registered arms: `ens_primary` (logged for shared-bias-1 and again for error-model-1, same method), `large3_primary` (other-fields-3).
Required arms/controls: w=0.5, single-lineage arms, unrelated small model (Depth Pro 2 S in place of each sibling), cross-lineage difference (UniK3D-L minus UniDepthV2-L), constant shift fitted the same way, shuffled Delta, small siblings with positive weight (equal average), swapped siblings on single models.
True-intrinsics repeat: dev only.

## Kill rules (from the idea texts, unchanged)
- shared-bias-1: kill if ensemble gain < 5%, or 95% interval includes 0, or any set > 5% worse; or slope at w=0 favours extrapolation (negative) in fewer than 5 of 7 sets. Drop the shrinkage explanation if the cross-lineage control recovers >= 80% of the gain.
- error-model-1: kill unless ensemble gain >= 4% with interval above 0, k > 0 in all 7 folds, no more than 2 sets > 5% worse, and gain >= twice the best control's. Drop the capacity explanation if fewer than 3 of 4 lineages gain >= 3% alone.
- other-fields-3: kill if k not positive in all folds, or gain over the three-large average < 6%, or interval includes 0, or more than one set > 5% worse. Trained form killed unless >= 2 of 4 lineages gain 5% alone.

## Changes forced by the data
- Published per-image scale errors stand in for maps (idea texts assumed this).
- Swapping small siblings between lineages does not change a three-lineage mean, so that control (other-fields-3) is run on single models only.
- The "trained on this set or not" split of shared-bias-1 is not run: no training-data lists are available here.

## Dev status
Dev already fails every threshold (ensemble gain -0.7% [-3.4, 1.1]; three-large -1.5% [-4.3, 0.7]). The judge look is a single confirmation and cannot change the method.
