# Checkpoint 5: the camera guess   (numbers from C5.md; nothing re-measured here: I have no per-photo files for Test C or NYU)

## 1. The blur fix is the right first step, with changes; test one alternative beside it
Why ours suffers more: our depth is multiplied by the guessed focal (candidates.py:183), so +.25 in log focal makes everything 28 % too large.  The
copy's size does not pass through its focal.  The blur cue may also sit in the photos themselves [my inference from DATA.md]: ARKit's fx/W
is .83 or 1.11, a ratio of 4:3, as if upright photos were cut to landscape and enlarged 1.33x.  Check that in the preparation code.

**A: `detail12_blur`** (data.py `augment`, just before the colour changes; flag off by default)
- Shrink the FINISHED canvas, after zoom, to a random e and enlarge it back.  Only then is the final sharpness, not just the added blur, free of zoom.
- 75 % of photos, e uniform in .35-.9 (not 50 %, .4-1.0): sharpness says nothing about the lens only below about e = .6, and the proposal puts
  just 1 photo in 6 there; this puts about 1 in 3.  Leave 25 % untouched.  Pick the filter at random (area, linear, cubic).  Depth and K unchanged.
**B: `detail12_metric`** = existing `variants.DetailMetric` on `Detail12`: the network outputs metres directly, no focal multiplied in.  It removes
  the 1:1 path from focal error to size, as in the copy, but could still learn blur implicitly.
- Control for both: detail12_all (.2106), plain loss, 8k, 32 min each, whatever the 05:10 rule picks; carry the result over to the recipe.
- **Adopt** if (1) dev raw and shape are each no more than 2 % worse (1 % is probably inside seed noise), (2) blur-only changes predicted SIZE by under
  .03 in log (measure depth, not only focal, for the copy too), and (3) raw on blurred dev beats the control's.  Test with a filter not used
  in training (Gaussian), or the test only checks the augmentation.  Both pass: take the lower raw on blurred dev.
**C, for unseen lenses, only if A passes:** A + `--zoom-max 1.6` (existing flag; reaches fx/W 1.78, past DIODE's 1.29).  Without A it would teach more
  blur reading.  Adopt if a 1.3x centre cut moves focal by at least +.20 (ideal +.26) and dev raw is within 2 % of A.
Nothing cheaper is safe: pulling the guess towards .9 would copy the other model's luck on NYU, and development could not justify it.

## 2. Queue from 07:10
| run | min | note |
|---|---:|---|
| reference_fit_all | 2 | bar without the fix; keep it as the clean link to earlier results |
| A, then B, then C if A passes | 32 each | decide by ~08:55 |
| OURS final recipe, seed 0 | 65 | skip if the plain loss was chosen: A, B or C is then already this run |
| moge_s + fit, same augmentation, seed 0 | 120 | the fair bar |
| OURS seed 1; moge_s + fit seed 1 | 65 + 120 | verdict at 8k |
| OURS 24k; moge_s + fit 24k | 195 + 355 | does it hold with enough training |
About 17 h.  **Drop rel, and do not run moge_s_all seed 1 yet**: seeds on a recipe about to change are wasted.  If A, B and C all fail, run both seeds as planned.

## 3. What this does to earlier conclusions
I was wrong to call the camera guess harmless: that held only on development photos sharing our training lenses.  "Ours matches the copy" now holds at
most for known cameras or familiar lenses; the shape, loss and photo findings stand.
