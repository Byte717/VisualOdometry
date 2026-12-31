# Rules fixed before any score was seen (2026-12-27)

Adopted from the outside design review (external_design_gpt62pro.md).
1. Screen: the arm list, code commit, split manifest, pair sampler, seed and 3,000 steps are frozen when the queue starts. One
   seed per arm. Arms added later form a separate, exploratory round. No loss-weight sweep in the screen: each pair arm's
   weight is set once by calibrate.py (gate G3: pair gradient on the depth model = 0.25 x label gradient, measured on train
   batches only; jepa_dir takes jepa_motion's). Added before any score existed, because the default weights left some arms
   with about 1 % of the labels' say.
2. Primary score: dev AbsRel, raw metres, mean over visits. Arms that need the camera (K) and runs with all labels are listed in
   separate tables and cannot win the scarce-label, no-camera comparison.
3. A challenger is taken forward only if it beats `plain` by at least 0.005 AbsRel on dev. The single best one, `plain` and its
   controls then run on three new seeds (1, 2, 3). It advances if the mean gain over those seeds is >= 0.005 and positive on two.
4. Test is read once, for the locked checkpoints. Claim "better than plain" only if the 95 % paired interval over visits is above
   zero; then, in this order, against photometric warping, then against the direction-only control (the "metres" claim).
5. A failed or non-finite run is a result, not a dropped row. No selection on intermediate (500-step) scores or on NYU / iBims.
6. Nothing here can show that any model beats the established ones: small encoder, small indoor data.
7. Recorded before any score: test depth files have been read by model-free data checks (sensor registration, file integrity);
   no model has seen a test photo.  distcond's distance signal was changed from 6 to 2 frequencies because it could not learn
   8 photos (gate G2).  Pair-arm bugs found by two outside reviews were fixed and those arms re-gated.
