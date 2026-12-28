# Round 2 (exploratory), written 2026-12-27 after the first four screen scores and before any round-2 score

Code: research_reset/jepa_r2 (copy of research_reset/jepa plus arms/arms_round2.py; the screen's code is untouched).
Outside input: external_why_gpt62sol.md, external_round2_gpt63.md.  Prediction is from one RGB photo in every arm.

Side lane, run beside the screen (seed 0, same labelled and pair streams as the screen's photo_warp, 3000 steps):
1. photo_warp_shuffle: photo_warp fed the camera motion of another pair.  Own G3 weight.
2. photo_warp_12: photo_warp with pairs from the 12 labelled visits only.  photo_warp's screen weight.

Reading them (dev AbsRel, raw metres, protocol U; NYU / iBims are diagnostic only):
- Correct motion matters only if photo_warp beats photo_warp_shuffle and plain.  If shuffle keeps the gain, the gain is not
  from correct motion, whatever its size.
- photo_warp_12 against photo_warp says how much comes from seeing 35 more visits; photo_warp_12 against plain says whether
  motion helps with no extra places at all.
- One seed: differences under 0.005 on dev are not called.

Not used to select anything.  Later round-2 arms (photo_min, photo_anchor, rgb_consistency) start after the screen ends.
