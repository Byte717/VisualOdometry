# R2 Gate 2 result: multi-view labels are not reliably better than the single-image ensemble

All exposed data. |e| = mean |ln(pred/truth)|, averaged within scene, then over scenes. Gains are against L1, scene bootstrap. Labels use RGB only, except L4.

| Family | scenes | L1 single-image ensemble | L2 shared size | L3 shared size + SfM focal | L4 true focal | L3 gain, % |
|---|---:|---:|---:|---:|---:|---:|
| ETH3D indoor | 5 | .093 | .066 | .064 | .064 | 30.8 [0.6, 49.5] |
| ETH3D outdoor | 5 | .136 | .108 | .073 | .073 | 46.6 [25.8, 58.5] |
| ARKitScenes video | 20 | .109 | .111 | .097 | .098 | 11.2 [-0.8, 21.7] |
| Argoverse 2 | 20 | .026 | .134 | .141 | .134 | -439 [-1005, -53] |

**Verdict.** The registered bar (15%, interval above 0, one indoor and one outdoor family) is met only by the two halves of ETH3D, five scenes each. The protocol said before scoring that ETH3D is too small to carry the outdoor claim alone. Both 20-scene families miss the bar. **Read as: not passed as a general claim.** A literal reading would say "pass"; the driver should rule on it.

**Why**
- *Registration.* ETH3D 359/373 frames, Argoverse 553/799, ARKit video 418/800, ARKit sparse frames 30/391.
- *Self-calibration.* SfM focal is within 0.5% of truth in all ETH3D scenes. On Argoverse about half the drives give a focal off by more than 15%, up to 8 times. The ensemble's own focal is within 6% there and within 10% on ARKit, so bad SfM focals replace good guesses.
- *Little to fix on Argoverse.* All four members trained on Argoverse 2; the ensemble is already at .026.
- *Shared bias.* On ARKit the ensemble overestimates by 9% in the mean. Views of one room share this, so pooling them cannot remove it: L2 gains nothing there.

**Post hoc, development evidence only** (`g2_reliability.py`). Accept SfM only if at least half the frames register and its focal is within 10% of the ensemble's:
- ARKit L3 gain 10.1% [3.5, 17.9], with 10 of 20 scenes accepted; L2 1.1%.
- Argoverse -50% [-162, 9]: one accepted scene still fails 12-fold.
- So on ordinary handheld video the usable gain is from **measured focal**, not from pooling size across views.

**Problems to note.** Aligned AbsRel on Argoverse is .25, far above other sets, with delta1 .90. A few lidar points have gross errors, probably returns from the car itself. The median-based |e| resists this, but raw AbsRel on that set should not be quoted.

## Ruling (appended 2026-12-23)
The prompt driver ruled **NOT PASSED**. ETH3D indoor and outdoor are two halves of one source with five scenes each, and both 20-scene families missed the bar. Under the KILL rule the consensus student is **dropped**, with no rescue by registration filters, focal checks or label subsets. The post hoc ARKit figure (10.1%) stays development evidence.
