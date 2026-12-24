# K18 (X2.11): choices written before scoring
State 2026-12-23. **Not scored.** Script `code/x2_grid.py`. Rules: `AMENDMENT_1.md`. The marks there are unchanged.

**Words.** A *search* = one plane and one direction in it. *Lag* = a shift along that direction, in metres. *Band* = a narrow range of lags handled at one resolution. t = ln(pitch).

## Open points and the reading chosen
| Open in the text | Choice |
|---|---|
| Planes | Fitted to true depth, largest first, at most 8. A point belongs if it is within 1 cm + .5% of its depth. Worked out on cells of 8 px, so thin laser depth counts too; a cell without depth takes the vote of cells up to two away. Pieces below 1% of the photo are dropped. All pieces of one plane count together |
| Directions | The two sharpest peaks of the edge directions in the plane, and their perpendiculars: at most four. Repetition plays no part in the choice, so the choice cannot favour the real photo over its copies |
| "At least 8 pixels per repeat" | Along the searched direction. For each band only the part of the plane with 8 photo pixels per shortest lag of the band is used, and it must cover 1% of the photo. Bands are a factor 1.26 wide |
| "At least 5 repeats" | That part is at least 5 lags long, and 10% of it still overlaps itself after a shift of 4 lags |
| Score of a lag L | Mean over k = 1 to 4 of A(kL) - A((k - 1/2)L). A = autocorrelation along the direction, only where the plane is visible, times the root of the overlap share, so that long lags are not noisier. A smooth surface scores 0 or less, a clean repeat near 1 or more, and a lag of two pitches near 0 |
| Light | Slow changes along the direction are taken out and the contrast is evened, once, before the strips are cut. So the cuts add no edges of their own. Contrast below 2 grey levels is not raised |
| "Shortest lag within 10% of the best" | Among local maxima only. Otherwise the falling flank next to lag 0 would count |
| Strips | Cut afresh for each band and each copy |
| "Units of its own copies" | Real photo: mean and spread of its 49 copies. A copy: mean and spread of the other 48. A search with a valid lag in fewer than 45 copies is dropped |
| Best search of a photo | The highest score in those units, not the highest raw score |
| Merging within a site | Neighbours in ln pitch less than .03 apart form a chain; the chain counts as its median |
| Smooth curve of mark 2 | Kept inside .06 to 1.25 m and scaled to 1 there, because no pitch can be found outside. **This makes the PASS harder**, not easier |
| Intervals | 95%, 2,000 draws. Mark 2 over all sites with a vote. Marks 1 and 3 over sites within families, report only |
| Mark 3, grid -.7 to .7 | Centred on the wrong scale, because a real user does not know the true one |
| Mark 3, comb | Smooth part and weights both come from the other sites. Votes are merged and weighted within that kind. No vote from another site: a flat curve instead of the smooth part |
| Readers | They see the photo, the surface outlined and a running number. No pitch, no score, no file name, no data set name |
| A found photo whose readers differ | "Other repeat": it stays in mark 2 and does not count for marks 1 and 3, as the amendment says |

## Data
- ARKitScenes: role `train` by `train_c1.load()` over all eight target dirs. The script asserts 1,513 photos, 381 sites and no gate or stop site.
- Dev half: 330 photos, 198 sites, asserted. Judge rows are dropped when the index is read; their files are never opened. The three closed ETH3D scenes are asserted absent.
