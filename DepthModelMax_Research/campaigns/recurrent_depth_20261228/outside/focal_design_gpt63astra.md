# C — DetailFocal

## What limits focal recovery?

- RGB carries no explicit K. A centred object of size S at distance Z spans
  roughly fx*S/Z pixels. A tighter crop can resemble moving closer. Room
  geometry, perspective and familiar sizes help, but one view is ambiguous.
- The 6:2 batch mix favours iPad (median 707 px); renders always start at
  554 px. Recognising the source gives a cheap prior. Zoom scales K correctly
  (up to pixel conventions); it changes neither Z nor the source viewpoint.
- Half the original log-uniform draws are below 1. Mean-colour padding reveals
  the shrink factor. On full-frame crops the original zoom is only 1–1.25;
  1.6 is outside that range. Resampling blur can also give away digital zoom.
  NYU's 519 px lies inside the augmented range but below every native fx:
  training examples that wide have borders and no extra scene content.
- DetailDepth already predicts log(Z*W/fx); predict adds log(fx/W), using
  supplied K when available. In unknown-K loss, opposite scale and focal
  errors cancel. Calibrated depth and K losses constrain this, but the metric
  gradient can still pull fx away from its label. No missing conversion.

## Design

- Depth Pro estimates horizontal FoV with a separate image encoder and
  convolutional fusion of detached depth features. For a centred camera
  fx/W = 1/(2*tan(FoV/2)). Regress log focal ratios directly: a crop adds
  log zoom, relative errors are natural, and off-centre crops need no angle
  convention. Keep separate fx and fy as in B; only fx sets metric scale.
- Use independent DINO-S blocks 1–4 on an 18x24 grid at VGA. Fuse patches
  with detached, centred decoder output and width-normalised coordinates.
  This exposes spatial perspective cues. Keep both CLS+mean summaries
  (depth detached): pooled models had the best early crop response here.
- Only direct K supervision updates the focal branch. Detach estimated K
  in metric loss; retain B's weights, masks, sharp edges and calibrated loss.
  Centre stays on the scene head; allow ±0.65 W since a 2x crop alone
  can shift a centred principal point by 0.5 W. C thus tests a package;
  isolate gradient routing and centre range in controls before crediting ViT.
- Four blocks ~7.098M, patch/position/tokens/norm ~0.754M, spatial and
  pooled heads ~0.111M: <7.97M added before subtracting two scene outputs.
  Both prefixes load strictly at encoder LR. Static review only; no runs.

## Prediction and test

- Run B and C with identical external 0.8–2.0 log zoom, seeds and steps.
  data.py is unchanged (still 0.8–1.25). B puts ~76% of draws above 1
  and covers both test crops. I'd bet on B for most crop-response gains.
  C may reduce gradient conflict, but the dedicated copy got 1.02/1.04
  versus pooled 1.11/1.19 at 2k; one seed cannot establish a ceiling.
- Neither supplies real wider views. The higher prior may hurt NYU. Add
  native wide cameras across sources for that gap. At 8k compare paired
  crop ratios, absolute focal errors by source including unpadded NYU,
  and unknown vs supplied-K AbsRel. Vary resize kernels to probe shortcuts.
