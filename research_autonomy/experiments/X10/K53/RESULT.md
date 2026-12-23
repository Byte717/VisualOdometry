# K53, result (scored once, 2026-12-23 15:15 EST; explanation only)
**Giving each photo the average lens guess of other photos of the same camera cuts the ensemble's size error by 7.0% [2.3, 11.5] on ten exposed sets.** By the fixed wording rule: shown in the direct run, on exposed photos; explanation only. It is not a new method, not a result on new cameras and not a single-photo gain.

Setup: Block B's dev half, 330 photos, 198 places, 15 cameras; frozen ensemble of four; common protocol, no true lens given except in arm K; mean |e|, sets and places equal. Script md5 `710cd53ca6d6745103e9cac0e227d8b7`, reviewed before the score.

| Gain in mean abs(e) | Ten sets | Without KITTI and DDAD |
|---|---|---|
| **pooled lens, really run, over no camera** | **7.0% [2.3, 11.5]** | 5.2% [.1, 10.1] |
| pooled lens by formula (.65 x change of lens) | 7.4% [3.0, 11.6] | 5.9% [1.0, 10.4] |
| own guess given back, over no camera (control) | .1% [-.1, .2] | .0% [-.2, .2] |
| true lens over no camera | -2.6% [-14.5, 7.3] | -8.3% [-22.7, 3.2] |
| pooled over no camera, own set average removed | 11.1% [6.1, 17.7] | 9.7% [4.2, 17.1] |

- **The change of mode does not matter:** the control moves mean |e| by .0001, at most .0015 in one set (limits .01 and .02). So pooled against no camera is told.
- **Single sets:** clear gain in KITTI 30%, NYUv2 18%, DDAD 15%, ZEDD 14%. Nothing shown in iBims-1, DIODE, RELLIS-3D, ETH3D, HAMMER. FIORD (20 photos, 2 places) keeps its own guess, which slightly dilutes the ten-set number.
- **The true lens is worse on average only because of RELLIS-3D (-166%) and HAMMER (-31%);** in the other eight sets its point value is better than no camera.

**Correction of an older number.** The estimate written before (13.5% [9.5, 17.2], D76, `code/x10_judge/r.py`) is about twice as large. It did not pool guesses inside a camera: it gave every photo its **true** lens and one offset per set. In sets with several cameras that uses knowledge a pooled guess does not have (DDAD 56% there, 15% here). It also used other and more photos. **13.5% is not used any more; 7.0% is the number.**

**Recounted by the lead** (`recount.py`, `results/x10/K53/recount.txt`): ensemble errors from the stored maps, cameras, pools, set averages and draws with own code. All point values in the table agree to the last digit; interval ends differ by up to about 2 points (600 draws of mine). This also covers the intervals with the set average fitted again in every draw, which no self test covered.

**Limits:** exposed photos only; needs several photos of one camera, so it is outside the goal; pools are small in HAMMER (3 places) and ETH3D (4); no upright photo; places inside fixed sets are drawn, so nothing is said about new cameras; sharing one lens over photos is known (GeoCalib, MegaSaM).

**What follows:** nothing is built (D83, D76 as amended). Files: `results/x10/K53/`.
