# Frozen plan, written 2026-12-23 after the dev half, before the judge half
Code: `test.py` (`python test.py judge`), unchanged after this file.

## driver-6 (predict metres per pixel)
- e_Z = per-image median ln(pred/truth). e_f = ln(f_pred/f_true) from horizontal fov. Error of ln(Z/f) = e_Z - e_f (own predicted focal on the prediction, true focal on the truth).
- Primary: MoGe-2, no intrinsics, the seven benchmarks (`records('bench/<set>')`), judge half. Spread = sd over images with equal weight per scene.
- **Kill rule (from the idea):** kill unless sd(e_Z - e_f) is at least 10% smaller than sd(e_Z) in at least 4 of 7 sets (point estimate).
- Also reported: mean |e| of e_Z - e_f (that is, ln(Z/f) times the true focal) through `judge()`; the same spreads for five models and the ensemble on the three video packs (4 families).
- Forced change: saved focal for the seven benchmarks exists only for MoGe-2.

## driver-15 (AbsRel readout)
- s = sd over the four members of their median log offset from the ensemble (whole map, U). New log depth = ensemble - k*s^2.
- k (one number) minimises macro raw AbsRel on the dev half of the other three families; applied to the judge half of the held-out family.
- Control: constant shift c, fitted the same way. Also reported: spread against constant, and |e|.
- **Kill rule (from the idea):** kill if macro raw AbsRel improves by less than 1.5%.
- Forced changes: per-pixel ensemble predictions exist only for the video packs, so "leave one set out" is over 4 families (ETH3D indoor, ETH3D outdoor, ARKit, Argoverse 2; the two ETH3D ones share a source). AbsRel is over the truth samples with nearest-pixel lookup into the low-resolution maps.

## Seen on dev
driver-6 reduces the spread by 10% or more in 4 of 7 sets. driver-15 passes on AbsRel but breaks |e| through a few ETH3D `electro` images where the members disagree hugely (s up to 2.2). The method is not changed for this.
