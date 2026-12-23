# Frozen plan (written after dev, before any judge-half score)
SIMULATION ONLY. No photo metadata is read. The "autofocus reading" is LiDAR truth in a window plus noise. Real tag quality, units, availability and window location are untested.

## distillation-1, step 1
- Reading t: median truth z of the truth samples in a central window of side .15 (fraction of image width and height), times lognormal noise sd .05 (seed 0, per image id). Fewer than 5 samples = no label. Reading > 5 m = censored (t > 5 m).
- r = ln(median ensemble-U depth at the same samples / t). Label check (a): pooled per-image mean(r - e) and sd(r - e), ETH3D and ARKit judge halves.
- Correction: delta(pixel) = a + b (L - ln 2) where L = ln predicted depth < ln 3 m, else 0; output L - delta. Fit a, b on images with predicted window depth < 3 m, Student-t (nu=4) with fitted width, censored likelihood (Tobit). Gate fixed at 3 m (from the idea's mechanism), not fitted.
- Parameters fitted on the SOURCE dev half only; scored on the TARGET judge half. ETH3D->ARKit and ARKit->ETH3D. One lib.judge call holds both directions; the direction-level macro and interval are lib.compare on the same numbers.
- Controls: true image-median labels (ceiling); Tobit term dropped; no predicted-depth selection and censored readings discarded; Argoverse do-no-harm with both fits.
- Kill (idea text), if any: |mean(r-e)| > .03 or sd(r-e) > .20 on either set; gain < 8% or scene interval includes 0 in either direction; Argoverse |e| rises > .005.
- If the ceiling is < 8% in a direction, that direction is "uninformative on transfer", not a pass.

## weak-supervision-1, step 1 only
- Perfect reading (no noise, no censoring): median truth in the same window. ln S_A = ln t - ln(median ensemble-K depth in window). ln S_true = -e_K.
- Quantity: sd of ln S_A - ln S_true per image, ARKit and ETH3D-indoor judge halves, computed once (not through lib.judge, it is not an |e|).
- Kill (idea text): sd > .08 on either set. Noise 5/10/20% and ten log-spaced 0.3-5 m steps are reported, not gating.

## Forced changes
- ARKit truth stops at 5 m, so no ARKit reading is ever censored.
- z-depth truth is used as the reading (no ray-range conversion: simulation).
- "Real within-window spread": the primary reading is the window median (favourable). A one-random-point reading was checked on dev only (sens_dev.json).
- Dev has 3 ETH3D-indoor, 3 ETH3D-outdoor, 10 ARKit and 10 Argoverse scenes.

## Seen on dev
The Tobit term is inert: no image selected by predicted window depth < 3 m had a censored reading. Window position changes the ETH3D->ARKit result a lot (from -73% to +32%). The primary (central, .15) is kept.
