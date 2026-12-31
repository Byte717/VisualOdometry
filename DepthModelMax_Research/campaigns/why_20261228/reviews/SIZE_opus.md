# Size round — Opus review (effort max, ran experiments on the Mac copy; condensed by the lead from its report)

- Cause: the training zoom.  Zooming out leaves a grey border and no training photo is ever exactly un-zoomed, so a test
  photo without a border reads as zoomed in.  A 3 px grey margin lowers the guessed focal by 0.065-0.071 and the size by
  0.052-0.061; the copy barely reacts.  The lean is present on un-zoomed training photos (+0.030/+0.068/+0.048).
- Seed part: each run has its own offset, equal on training and development photos with the camera given.  Origin not
  settled.  The 30 ARKit development rooms add about +0.03 for every seed, within chance.
- The log-symmetric loss is not a cause.  Per-photo error is not special to our design (same small head on either
  encoder: nearly the same errors); attention, voting, dropout, ridge and multi-layer readouts gave no consistent gain.
- Fix 1: centre each finished run with constants from 2 un-zoomed photos per training room, both models.  Raw
  0.2083 -> 0.1941 over our three seeds; the copy 0.1976 -> 0.1998.
- Fix 2: train on a share of un-zoomed photos (still views).  Head-only test: 0.2126 -> 0.1977, focal lean +0.055 ->
  +0.001.  Adopt only on 3 paired seeds; if adopted the copy gets them too.
- Fix 3: 16,000 steps on the winning recipe.
- Would not help: zoom-min 1.0, detail12_moge5_rel, mirrored passes, constants fitted on development.
- Limits: iBims gets worse with centring (0.138 -> 0.145); several options were compared on development, so the fresh
  seed matters; training photos have been seen by the models.
