# K24 part 0, result (scored once, 2026-12-23 15:36 EST): OPEN, not resolved
**The stored predictions do not settle whether most of C1's extra gain on training material belongs to the video or to the single photo.** It opens and closes nothing (D83). The arms of K24 stay untrained.

Asked was "places or photos". The data can only tell "video or photo" (`PART0.md`, section 1). Setup: C1 runs b0 to b2 at step 1,700, MetricScenes videos, no camera, errors in ln metres, photos equal in a place, places equal. Script md5 `64bada08c112ddcef388e9fd4131aef7`, reviewed before the score.

| | main (791 photos, 155 places) | apart: no drawn photo near or alike (464, 104) |
|---|---|---|
| N: error never drawn over error drawn, the same photo in different runs | **+42.4% [30.5, 56.2]** | +43.5% [28.0, 61.3] |
| G: whole gap to new videos (ln) | .617 [.324, .872] | .575 [.266, .845] |
| T = N - .5 G (video below 0, photo above 0) | .045 [-.104, .212] | .073 [-.097, .258] |
| P = N / G (share of the gap that sits in the drawn photo) | .57 [.38, 1.09] | .63 [.38, 1.38] |

**Fixed words:** "Not resolved", P = .57 [.38, 1.09] in main and .63 [.38, 1.38] in apart.

**Levels in main, same weights (from the lead's recount):** MoGe-2 .265; C1 on photos it drew .093; on photos it did not draw, from videos it did, .132; on new videos .173 (MoGe-2 there .267).

**What can be said:** drawing the very photo matters (N is clear of 0 in both sets, so it is not only near copies). How much of the whole gap that is stays open, because only 33 new videos carry the other side.

**What may not be said:** anything about places, other data families, benchmarks, K11, or that more photos or places would help.

**Recounted by the lead** (`recount_part0.py`, `results/x3/K24/part0/recount_lead.txt`): states of all 791 + 464 photos from the replayed draws (0 differences), N, G, T, P and own redraws; all point values agree, interval ends within .015 (P in apart: 1.33 against 1.38).
