# Claim 2, the line change and M1 to M3: recount, paper check and last judge

> **Where the files are (added 2026-12-24, text below unchanged).** The temporary folders named on this page are saved in Git: `judge_x7` and `recount_x7` in `experiments/X6_claim1/evidence/`, `lines_A` to `lines_D` in `experiments/X6_claim1/lines/`. The public per-photo files that the programs read are stored as errors in `results/dimed_errors/errors_44runs.npz`; how to run everything from there: `experiments/X6_claim1/evidence/WHERE.md`.
Filed by the lead 2026-12-23 13:21 EST, before registration. Exposed photos only. The ruling's text stands in `PROTOCOL.md`; this file keeps the reasons.

# 1. Judge's note
**Do not register yet.** The line change is confirmed, claim 2 becomes a table without marks, and M1 to M3 stay, with M3 made harder. The slots, above all the ruler error, are still empty.

## 1. Lines: confirmed
- **Reason:** MetricAnything starts from MoGe-2's weights. FoundationGeo starts from DINOv3 and only borrows MoGe's decoder, losses and solver. I relied on the ancestry table in `LINES_RESULT.md` and looked only at a few saved source files.
- **Against it:** DIMED counts FoundationGeo in the MoGe family. The plan now says so.
- **Effect on power:** close to neutral at τ .02. Both sets pass in .17 of redraws before and .20 after. At least one set is refuted in .48 before and .53 after.
- **Effect on text:** FoundationGeo was the only one of the five without A2D2 in the training lists I could search. So now all four models in the marks learned from it.

## 2. Claim 2: report only
- **The set decides, not the places.** For the constant (B1), seven of ten exposed sets pass in either all or none of my redraws at τ .02. The gain differs between sets by 9.7 points (standard deviation). Two new sets would tell us about two cameras, not about "one constant".
- **The ruler is as large as the effect.** The constant is .04. With evenly spread errors, a 3% gain needs MoGe-2 to read about .03 too near, and the ruler is known to .02 at best.
- **Power** for both sets at τ .02: B1 .34 and B2 .46 with today's lens errors, .04 and .10 with half of them. The driver's 1 in 8 and 1 in 5 lie between.
- **Novelty:** most of B2 is already in DIMED's tables. The constant as a control was not found elsewhere, but a table can show that too.
- **Double use:** a fresh test of .0407 would be lawful, since the number is fixed. But a pass would easily be read as a rescue of C1, which failed.
- **More marks** would hardly create false double passes. They would add more single-set sentences to pick from.
- **What we lose:** we can never write "confirmed" for the constant.

## 3. M1 to M3: right question, one hole
- **KITTI does not break the marks.** The claim has two halves, and KITTI fails the second. In a made-up KITTI (averages −.13 and +.05, c_place .69), averaging gains 37% in total but only 8% around the averages. M1 holds in .75 to .88 of runs, M3 never, and c is refuted every time. That is the right answer.
- **I did not ease anything for it.** Judging only around the set averages would be an easing. "Place by place only" may be written, but it is not a pass.
- **The hole:** M3 took off only τ². A ruler that is off by the same amount everywhere also shifts both averages. With a true c of .10 and the truth .02 to .03 too far, the old marks passed in .05 to .15 of runs. The new M3 brings this to .01 or less. It costs little overall (.19 to .18 for both sets), but an NYUv2-like set drops from .37 to .20.

## Limits
- My power numbers come from 100 to 300 runs per case and from exposed sets, some with only 4 to 10 places. They are planning help, not forecasts with known error.
- I used the functions of `x6_score.py` as they are now, so a fault in them would also be in my numbers.
- **Not checked:** the ruler script, the map cells, the 65° cut, licences, the cluster files, and the DIMED tables cited in 9a (taken from the reading given to me).
- No depth model was run, no fresh or reserved photo or laser file was opened, and no repo file or git state was changed. Locked ETH3D rows were skipped while reading.
- Scripts are in /private/tmp/claude-501/s/926784174036/scratchpad/judge_x7 (`load.py`, `pow.py`, `pow2.py`, `shift.py`, `m3.py`, `tau.py`, `b.py`, `bh.py`, `last.py`). The folder is temporary.

## Points the judge left open
- [ ] **Ruler error first.** It decides the run: my chance of a pass is .20 at τ .02, .10 at .025 and .03 at .03. My advice, for the lead to rule on before τ is known: above .025 in either set, do not run and ask again. The run uses up both fresh sets.
- [ ] **Is the run worth it?** Even with a perfect plan, about 1 in 5 passes and about half of the runs refute the claim in at least one set. The lead should tell the owner this before registration.
- [ ] **Change `code/x6_score.py`, then review it again:** new M3; cell rule, photo rule and 5% rule on the four mark models only (`photo_e` now takes all five); FoundationGeo scored on the same cells; gain printed twice; new rows of section 8; gain around the set averages; the table of section 9a (mean |e| per photo, truth moved both ways).
- [ ] **New selftest worlds:** (1) averages −.09 and +.03, place spread .08, c_place .6, truth .02 and .03 too far: must almost never pass. (2) A made-up KITTI, averages −.13 and +.05, c_place .69: must give 'refuted, half 2' and print that half 1 held if M1 and M2 hold.
- [ ] **Count again** after the truth rules and before registration: Wanderland groups, truck places, 5 km map cells. The number of map cells is still unknown. Under 60 groups or 30 cells: no run.
- [ ] **Depth Pro 2 giant:** check licence and GPU cost, then fill the SLOT in 9a. It is the strongest known case against 'the leads shrink away', so leaving it out must be said in the text.
- [ ] **True camera:** check for all five models how the camera of the 65° cut is passed in. DIMED notes that MoGe-type models use only the focal length and assume a centred image centre.
- [ ] **Wording of the line rule.** `LINES_SPEC.md` also counted 'a training start'. Taken literally, that would join both lines, because all four models start from DINO encoders. The new rule leaves the image encoder out. Please note this in DECISIONS.md.
- [ ] **Correct X7 section 1.3 before anyone quotes it:** same places as `c1_score.py`, name the DDAD change, add Depth Pro 2 giant.
- [ ] **Rehearsal on DDAD and Argoverse 2** with the truck cut may test code and formats. Its numbers change no mark.

# 2. Independent recount
## Reading
**The driver's numbers can be reproduced, and his main picture holds with the correct places.**

- **The constant acts like a lens repair.** Without the camera it helps the seven-set mean by 7.9% [5.4, 10.7]. With the camera it hurts by 15.3% [11.7, 19.7]. With the camera it is worse on all ten sets by point value. The interval excludes 0 on seven of them, not on ETH3D, iBims-1 and FIORD.
- **MetricAnything is the firm case.** Its gain falls by 32.6 points [23.8, 42.6] once both models get the camera, by 20.8 [12.1, 30.9] without KITTI, and by 18.9 [11.3, 26.2] on the Gate 1 sets.
- **For UniK3D, FoundationGeo and Depth Pro 2 L, the fall comes from KITTI.** Without KITTI they show no gain even without the camera, and the change with the camera is unclear (-1.1, -6.1 and +0.6 points, all intervals include 0).

**Point 3 of the driver's summary is too broad.** It says the published gains vanish when every model gets the camera. His table leaves out Depth Pro 2 giant, which has both runs. With the camera it is still ahead: +8.8% [-6.0, +21.0] on seven sets, and +16.4% [+2.2, +28.1] without KITTI. A sentence the data support: on these seven exposed sets, MetricAnything's gain turns into a loss with the camera; UniK3D, FoundationGeo and Depth Pro 2 L show no gain left; Depth Pro 2 giant keeps part of its gain, and that part is unclear on all seven sets.

**MetricAnything's loss with the camera leans on NYUv2.** Without NYUv2 it is -5.1% [-12.4, +0.8]. So 'the gain is gone' is safe, but 'it is worse than MoGe-2' is less so.

**The two lines:** the pattern in section 2 stands. On KITTI the lines share errors place by place (c_place .69 [.31, .81]) while their set averages point in opposite directions. On RELLIS-3D the opposite averages are clear, but the place part is open (.35 [-.13, +.83]).

## Differences from the driver
**One cause explains every difference in the point values above rounding: other places on NYUv2 and DDAD.** The driver's loader (`code/driver_x5/x7_c2.py`, function `load`) sorts the photos and cuts them into blocks by position: 8 photos on NYUv2 (82 blocks), 20 on DDAD (50 blocks). `code/c1_score.py` uses the photo number // 8 on NYUv2 (157 places) and the frame number // 80 on DDAD (also 50 places, but cut elsewhere). I put his two cuts into my code, and all his point values then came out, except last-digit rounding.

**His text names only the NYUv2 change. The DDAD change is not mentioned,** and the equal count (50) hides it.

**Section 1.2 (20 cells): 17 agree, 3 differ**

| Cell | His | Mine | Mine with his places |
|---|---:|---:|---:|
| NYUv2, camera | -16 | -15.0 | -15.9 |
| DDAD, no camera | 0 | -0.7 | +0.2 |
| DDAD, camera | -25 | -27.5 | -25.0 |

**Section 1.3**
- **Columns 1 and 2:** all 12 point values agree. They are K42's and use the places of `c1_score.py`. Interval ends differ by at most .4 (random draws).
- **Last column:**

| Model | His | Mine | Mine with his places |
|---|---:|---:|---:|
| MetricAnything | -12.2 [-19.8, -5.9] | -12.0 [-19.7, -6.0] | -12.2 |
| UniK3D | -2.2 [-19.5, 11.1] | -2.4 [-18.6, 11.0] | -2.2 |
| FoundationGeo | -15.1 [-30.8, -1.7] | -15.0 [-31.8, -1.7] | -15.1 |
| Depth Pro 2, L | -4.1 [-16.9, 5.6] | -4.3 [-16.8, 5.2] | -4.1 |
| MoGe-3 | +4.2 [-1.8, 9.6] | +4.2 [-1.7, 9.7] | +4.2 |
| UniDepthV2 | -33.7 [-53.9, -17.8] | -33.9 [-54.0, -17.6] | -33.7 |

  Interval ends differ by up to 1.0. All 12 of his ends lie inside the spread I get from ten seeds with his places, so that part is draw noise.
- **Without KITTI:** MetricAnything +10.9 to -10.2 (mine +10.7 to -10.1); FoundationGeo -3.5 (mine -4.3); UniK3D -.2 (mine -.8). With his places I get his numbers.
- **Gate 1, with camera:** UniK3D 24 and UniDepthV2 38 agree (mine 23.7 and 37.5).
- **Mixed places in one table:** columns 1 and 2 use 157 NYUv2 places, while the last column and the KITTI line use 82. The effect is .2 points or less in the last column and up to .8 in the KITTI line.

**Section 2.** Eight of ten rows agree. The other two:

| Row | c / c_place, no camera: his | mine | c / c_place, camera: his | mine |
|---|---:|---:|---:|---:|
| NYUv2 | .35 / .84 | .40 / .77 | -.04 / .85 | +.06 / .78 |
| DDAD | .66 / .55 | .61 / .50 | -.07 / .55 | -.10 / .56 |

- With his places I get .35 / .84 / -.04 / .85 and .66 / .55 / -.07 / .55. The set averages of these two rows move by .004 or less.
- **Last digit, four averages:** ETH3D Uni, no camera, .10 (exact .1054, so .11); ZEDD MoGe, no camera, -.30 (exact -.2947, so -.29); iBims-1 Uni, camera, +.01 (exact .0047, so .00); NYUv2 MoGe, camera, -.05 (exact with his places -.0448, so -.04). Likely cause: a three-digit printout was rounded again. Harmless.
- **Rule of thumb:** .42 and .06 are right. The third value is -.255, so -.26 rather than -.25.
- **Intervals:** KITTI .31 to .80 (mine .81), DIODE -.19 to .45 (mine .465), RELLIS-3D the same. He used 500 draws, I used 2,000.
- **Sentences checked and right:** the KITTI gap between the lines falls from .18 to .05; MoGe-2 moves from -.20 to 0 on KITTI; both line errors there are about .035 with the camera; the lens part of the MoGe line on RELLIS-3D is -.50.

## Tables
**1. MoGe-2 plus .0407 against MoGe-2.** Gain in mean |e| in %, raw size error, no alignment, exposed photos. 95% intervals from 2,000 draws of places, seed 0. Change = gain with camera minus gain without, same draws.

| Set | Photos / places | MoGe-2 error, no camera / camera | No camera | True camera | Change, points |
|---|---:|---:|---:|---:|---:|
| NYUv2 | 654 / 157 | .058 / .049 | -8.2 [-15.4, -1.1] | -15.0 [-23.6, -6.2] | -6.8 [-12.1, -2.0] |
| KITTI | 652 / 28 | .199 / .036 | +19.7 [+16.9, +22.8] | -38.8 [-58.2, -19.7] | -58.5 [-80.5, -37.5] |
| ETH3D | 373 / 10 | .092 / .092 | -6.7 [-22.0, +10.0] | -11.3 [-23.0, +2.3] | -4.6 [-16.4, +6.0] |
| iBims-1 | 100 / 100 | .127 / .079 | +12.5 [+6.6, +19.1] | -2.6 [-12.6, +7.8] | -15.1 [-24.8, -7.6] |
| DDAD | 1,000 / 50 | .121 / .057 | -0.7 [-4.3, +2.8] | -27.5 [-36.2, -19.5] | -26.8 [-33.8, -20.5] |
| DIODE | 771 / 20 | .183 / .135 | +11.3 [+8.6, +13.8] | -8.0 [-14.2, -2.1] | -19.4 [-25.5, -13.9] |
| HAMMER | 775 / 7 | .210 / .196 | +6.6 [-1.6, +19.1] | -19.4 [-43.3, -12.2] | -26.0 [-62.2, -11.8] |
| ZEDD | 46 / 46 | .388 / .254 | +8.1 [+6.1, +10.3] | -8.0 [-12.7, -4.1] | -16.1 [-22.5, -10.8] |
| RELLIS-3D | 200 / 20 | .234 / .479 | +17.2 [+15.7, +19.1] | -8.3 [-8.9, -7.8] | -25.5 [-27.2, -24.2] |
| FIORD | 92 / 4 | .083 / .063 | +14.3 [-12.2, +28.9] | -6.1 [-53.7, +22.4] | -20.4 [-65.5, -0.4] |
| **Seven-set mean** | 4,325 | .141 / .092 | **+7.9 [+5.4, +10.7]** | **-15.3 [-19.7, -11.7]** | -23.1 [-28.7, -18.3] |
| Six sets, no KITTI | 3,673 | .132 / .101 | +4.9 [+1.9, +8.3] | -13.9 [-18.2, -10.4] | -18.8 [-24.4, -14.0] |
| Three Gate 1 sets | 338 | .235 / .265 | +11.8 [+8.7, +14.8] | -8.1 [-11.4, -4.8] | -19.9 [-23.8, -16.5] |

For a mean over sets, the errors are averaged first and the ratio is taken last, as in K42.

**2 and 3. Large models against MoGe-2.** Gain in mean |e| in %, raw size error, exposed photos, 95% intervals over places. Change = gain with camera minus gain without (both against MoGe-2 without the constant), same draws. Below 0 = the gain shrinks.

**Seven-set mean**

| Model | No camera, over MoGe-2 | No camera, over MoGe-2 plus .0407 | Both with the true camera | Change, points |
|---|---:|---:|---:|---:|
| MetricAnything (point map) | +20.6 [+14.6, +26.8] | +13.8 [+8.3, +19.2] | **-12.0 [-19.7, -6.0]** | **-32.6 [-42.6, -23.8]** |
| UniK3D-L | +11.9 [+2.4, +21.1] | +4.3 [-5.8, +13.6] | -2.4 [-18.6, +11.0] | -14.3 [-28.6, -2.3] |
| FoundationGeo | +11.3 [+1.1, +20.2] | +3.7 [-8.5, +13.7] | -15.0 [-31.8, -1.7] | -26.3 [-41.2, -13.1] |
| Depth Pro 2, L | +9.1 [+1.9, +15.5] | +1.3 [-7.1, +8.4] | -4.3 [-16.8, +5.2] | -13.4 [-25.1, -3.8] |
| Depth Pro 2, giant | +23.7 [+17.2, +29.4] | +17.1 [+8.8, +24.4] | **+8.8 [-6.0, +21.0]** | -14.9 [-27.5, -5.3] |
| MoGe-2 L, normal version | +0.2 [-4.2, +4.1] | -8.4 [-15.8, -2.0] | +5.0 [-1.1, +10.9] | +4.8 [-0.4, +11.1] |
| MoGe-3 L | -5.4 [-12.7, +0.8] | -14.4 [-24.3, -5.6] | +4.2 [-1.7, +9.7] | +9.6 [+2.2, +18.1] |
| MoGe-3 giant | -1.8 [-8.8, +4.3] | -10.5 [-19.4, -2.3] | -7.7 [-21.2, +3.3] | -5.9 [-16.8, +3.8] |
| UniDepthV2-L | -11.9 [-23.9, -0.4] | -21.5 [-34.6, -9.5] | -33.9 [-54.0, -17.6] | -22.0 [-38.5, -8.0] |
| Depth Pro | -99.4 [-133.1, -70.0] | -116.5 [-154.4, -84.1] | -154.3 [-216.9, -104.4] | -54.9 [-100.4, -22.1] |

**Six sets, without KITTI**

| Model | No camera, over MoGe-2 | Over MoGe-2 plus .0407 | True camera | Change |
|---|---:|---:|---:|---:|
| MetricAnything | +10.7 [+4.0, +17.6] | +6.1 [-0.1, +11.9] | -10.1 [-17.9, -3.9] | -20.8 [-30.9, -12.1] |
| UniK3D-L | -0.8 [-12.5, +9.7] | -6.0 [-18.7, +4.9] | -1.9 [-18.8, +12.2] | -1.1 [-15.8, +11.3] |
| FoundationGeo | -4.3 [-17.9, +7.1] | -9.7 [-25.0, +2.9] | -10.4 [-27.3, +3.4] | -6.1 [-21.9, +9.3] |
| Depth Pro 2, L | -1.4 [-10.4, +5.9] | -6.6 [-16.7, +1.5] | -0.8 [-13.8, +8.6] | +0.6 [-10.4, +10.4] |
| Depth Pro 2, giant | +15.1 [+6.6, +22.0] | +10.7 [+0.4, +19.2] | **+16.4 [+2.2, +28.1]** | +1.4 [-9.1, +9.4] |
| MoGe-2 L, normal | -0.4 [-6.2, +4.5] | -5.6 [-14.4, +1.7] | +5.2 [-1.3, +11.5] | +5.6 [-0.0, +13.0] |
| MoGe-3 L | -4.3 [-13.3, +3.2] | -9.7 [-21.3, -0.0] | +4.2 [-2.0, +10.1] | +8.5 [-0.2, +18.6] |
| MoGe-3 giant | -2.6 [-10.8, +5.2] | -7.9 [-18.6, +1.6] | -7.9 [-22.1, +3.8] | -5.3 [-16.7, +4.8] |
| UniDepthV2-L | -32.1 [-47.7, -18.6] | -38.9 [-55.0, -25.1] | -36.2 [-57.6, -18.9] | -4.1 [-21.3, +10.6] |
| Depth Pro | -115.6 [-158.9, -79.4] | -126.7 [-172.8, -88.3] | -155.1 [-222.3, -101.8] | -39.5 [-85.3, -7.1] |

**Mean of the three Gate 1 sets** (runs exist for four models)

| Model | No camera, over MoGe-2 | Over MoGe-2 plus .0407 | True camera | Change |
|---|---:|---:|---:|---:|
| MetricAnything | +16.5 [+8.5, +24.3] | +5.3 [-5.4, +15.8] | -2.4 [-8.0, +3.1] | -18.9 [-26.2, -11.3] |
| UniK3D-L | +24.1 [+3.7, +41.4] | +13.9 [-10.5, +34.0] | +23.7 [+12.9, +34.7] | -0.4 [-13.1, +14.1] |
| FoundationGeo | +15.7 [+0.7, +28.2] | +4.4 [-11.2, +18.0] | +7.7 [-3.0, +18.0] | -8.0 [-22.6, +6.8] |
| UniDepthV2-L | +4.1 [-17.9, +22.1] | -8.8 [-36.2, +12.2] | +37.5 [+28.2, +46.6] | +33.4 [+19.8, +50.0] |

**Per set.** Each cell: no camera over MoGe-2 / over MoGe-2 plus .0407 / both with camera

| Model | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | DIODE | HAMMER | ZEDD | RELLIS-3D | FIORD |
|---|---|---|---|---|---|---|---|---|---|---|
| MetricAnything | -24/-15/-95 | +60/+50/-45 | -5/+2/+1 | -3/-18/-17 | +43/+44/+12 | +13/+2/+2 | +15/+9/-5 | +25/+18/+9 | +27/+12/+4 | -52/-78/-99 |
| UniK3D-L | -40/-29/+1 | +62/+53/-12 | -53/-43/-15 | +41/+33/+26 | -13/-12/-19 | +13/+2/+8 | +2/-5/-10 | +25/+19/-1 | +53/+43/+51 | -63/-90/-83 |
| FoundationGeo | -11/-2/-3 | +73/+67/-93 | -74/-63/-53 | +22/+11/+25 | -20/-19/-13 | -9/-23/-3 | +25/+20/-11 | -1/-10/+32 | +55/+45/-1 | -17/-36/-24 |
| Depth Pro 2, L | -38/-27/-48 | +51/+39/-64 | -58/-48/-8 | +3/-11/+1 | +7/+8/-16 | +14/+3/+4 | +13/+6/+14 | no run | no run | no run |
| Depth Pro 2, giant | -18/-9/-28 | +58/+48/-120 | -32/-24/+7 | +4/-9/+10 | +24/+25/+8 | +14/+3/+9 | +47/+43/+42 | no run | no run | no run |
| MoGe-2 L, normal | +8/+15/+12 | +3/-21/+2 | -4/+2/+9 | -7/-23/-7 | +3/+3/+3 | +4/-9/+9 | -2/-10/+5 | no run | no run | no run |
| MoGe-3 L | +7/+14/+6 | -10/-37/+4 | -4/+2/+8 | -17/-33/-8 | -6/-5/-3 | +3/-10/+11 | -5/-13/+4 | no run | no run | no run |
| MoGe-3 giant | +3/+11/+7 | +1/-23/-3 | -43/-34/-12 | +8/-5/+11 | +5/+6/0 | +8/-4/0 | -6/-14/-25 | no run | no run | no run |
| UniDepthV2-L | -51/-40/-23 | +68/+60/+4 | -114/-101/-50 | +35/+26/+25 | -7/-6/-37 | -56/-76/-69 | -25/-34/-35 | +30/+24/+10 | -4/-26/+64 | -94/-127/-54 |
| Depth Pro | -47/-36/-48 | -35/-68/-142 | -431/-398/-421 | -4/-19/-29 | -226/-224/-568 | -100/-126/-142 | -13/-21/+2 | no run | no run | no run |

**Per set, change with the camera, with interval**

| Model | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | DIODE | HAMMER | ZEDD | RELLIS-3D | FIORD |
|---|---|---|---|---|---|---|---|---|---|---|
| MetricAnything | -71 [-92, -53] | -105 [-139, -77] | +6 [-11, +18] | -14 [-29, -2] | -31 [-37, -25] | -11 [-20, -2] | -20 [-60, +2] | -16 [-24, -9] | -23 [-36, -6] | -46 [-92, -22] |
| UniK3D-L | +41 [+29, +52] | -74 [-99, -56] | +38 [+15, +70] | -15 [-26, -5] | -6 [-22, +9] | -5 [-18, +9] | -12 [-93, +24] | -26 [-53, -5] | -2 [-10, +8] | -20 [-102, +55] |
| FoundationGeo | +8 [0, +17] | -166 [-206, -132] | +21 [-6, +54] | +3 [-12, +16] | +7 [-3, +17] | +7 [-6, +22] | -37 [-100, +12] | +33 [+2, +62] | -56 [-68, -42] | -7 [-53, +37] |
| Depth Pro 2, L | -11 [-25, +5] | -115 [-150, -88] | +50 [+25, +84] | -1 [-25, +23] | -23 [-32, -15] | -10 [-22, 0] | +2 [-29, +30] | no run | no run | no run |
| Depth Pro 2, giant | -10 [-24, +5] | -178 [-218, -147] | +39 [+25, +65] | +6 [-20, +31] | -16 [-25, -7] | -6 [-18, +6] | -4 [-37, +6] | no run | no run | no run |
| MoGe-2 L, normal | +4 [+1, +7] | -1 [-8, +5] | +13 [-2, +37] | +1 [-6, +7] | 0 [-4, +4] | +5 [0, +11] | +7 [-8, +42] | no run | no run | no run |
| MoGe-3 L | -1 [-5, +3] | +13 [+4, +23] | +12 [-6, +36] | +9 [0, +18] | +3 [-1, +7] | +9 [+2, +17] | +9 [-19, +60] | no run | no run | no run |
| MoGe-3 giant | +4 [-1, +9] | -5 [-20, +9] | +31 [-3, +78] | +3 [-11, +16] | -5 [-11, 0] | -8 [-20, +4] | -19 [-61, +3] | no run | no run | no run |
| UniDepthV2-L | +28 [+19, +37] | -64 [-86, -48] | +64 [+24, +141] | -10 [-19, 0] | -30 [-50, -12] | -13 [-35, +7] | -10 [-90, +26] | -20 [-44, 0] | +68 [+52, +89] | +40 [-38, +113] |
| Depth Pro | -1 [-12, +10] | -106 [-153, -66] | +11 [-68, +102] | -25 [-56, +3] | -342 [-402, -288] | -42 [-72, -15] | +15 [-53, +63] | no run | no run | no run |

**Runs that always had the camera,** against MoGe-2 with the camera, seven sets: metric3d_v2 -51.2 [-77.9, -28.2]; metricanything_depthmap -18.4 [-47.6, +3.6]. They have no run without a camera, so they have no change value.

The interval of every per-set cell, and the small models, are in /private/tmp/claude-501/s/926784174036/scratchpad/recount_x7/out0.txt.

**4. Two line averages.** MoGe line = MoGe-2 with MetricAnything (point map). Uni line = UniDepthV2-L with UniK3D-L. One value per place = mean over its photos. e = ln(predicted / true), minus = too near. c and c_place as in PROTOCOL.md section 6; the set averages are recomputed in every draw.

**Without camera**

| Set (places) | Average, MoGe line | Average, Uni line | c | c_place |
|---|---:|---:|---:|---:|
| NYUv2 (157) | -.003 | +.076 | +.40 [+.23, +.52] | +.77 [+.69, +.84] |
| KITTI (28) | -.128 | +.047 | -.32 [-.71, -.03] | +.69 [+.31, +.81] |
| ETH3D (10) | -.004 | +.105 | +.09 [-.51, +.66] | +.20 [-.52, +.69] |
| iBims-1 (100) | -.058 | -.007 | +.69 [+.44, +.81] | +.73 [+.47, +.82] |
| DDAD (50) | -.024 | -.045 | +.61 [+.46, +.71] | +.50 [+.30, +.63] |
| DIODE (20) | -.113 | -.041 | +.30 [-.10, +.69] | +.14 [-.19, +.47] |
| HAMMER (7) | +.051 | +.228 | +.60 [-.41, +.88] | +.77 [-.07, +.95] |
| ZEDD (46) | -.295 | -.016 | +.55 [+.37, +.72] | +.71 [+.57, +.86] |
| RELLIS-3D (20) | -.036 | +.151 | -.24 [-.48, -.03] | +.35 [-.13, +.83] |
| FIORD (4) | -.079 | -.082 | +.60 [-.51, +.73] | +.41 [-.85, +.98] |

**With the true camera**

| Set (places) | Average, MoGe line | Average, Uni line | c | c_place |
|---|---:|---:|---:|---:|
| NYUv2 (157) | -.043 | +.039 | +.06 [-.09, +.19] | +.78 [+.69, +.85] |
| KITTI (28) | -.022 | +.031 | -.28 [-.56, +.02] | +.66 [+.40, +.82] |
| ETH3D (10) | -.003 | +.071 | +.32 [-.41, +.84] | +.51 [-.24, +.91] |
| iBims-1 (100) | -.013 | +.005 | +.83 [+.63, +.91] | +.84 [+.64, +.92] |
| DDAD (50) | +.011 | -.067 | -.10 [-.32, +.09] | +.56 [+.35, +.75] |
| DIODE (20) | +.022 | +.084 | -.26 [-.55, +.19] | -.52 [-.78, -.15] |
| HAMMER (7) | +.197 | +.236 | +.92 [+.70, +.99] | +.81 [+.18, +.96] |
| ZEDD (46) | +.112 | +.151 | +.67 [+.48, +.84] | +.61 [+.45, +.79] |
| RELLIS-3D (20) | +.466 | +.202 | +.73 [+.68, +.76] | +.62 [+.30, +.85] |
| FIORD (4) | -.067 | -.063 | +.73 [-.47, +.94] | +.55 [-.98, +.87] |

In FIORD, draws that pick one place four times give no c_place and were skipped. With 4, 7 and 10 places (FIORD, HAMMER, ETH3D) the intervals are only a rough guide.

## Warnings
- Section 1.3 should be corrected before anyone quotes it: use the places of c1_score.py throughout, state the DDAD change as well as the NYUv2 one, and add Depth Pro 2 giant. The largest effect of the places on a number is .10 in c (NYUv2, with camera) and 2.5 points (DDAD, constant with camera).
- All photos are exposed, and the driver says he found the last column after many cuts. My recount checks the arithmetic, not whether the finding holds on new places. No interval is corrected for the number of cuts tried.
- Novelty: the driver calls the table in 1.3 'ours'. The local text of the DIMED paper (2611.20518) already reports that the model ranking changes with and without the camera, on another measure than size error. I read only a few lines of that text. The bias statement in 1.2 (within .03 on every set except HAMMER) is in the paper.
- Neither place rule was checked against the real room or drive lists of NYUv2 and DDAD. Both are stand-ins. On iBims-1 every photo counts as its own place, although some may show the same room.
- Few places: FIORD 4, HAMMER 7, ETH3D 10. Their intervals are rough.
- On RELLIS-3D MoGe-2 gets much worse with the true camera (error .234 to .479). So UniDepthV2's +64% there, and much of its +38% on the Gate 1 mean, is measured against a weakened reference. I did not look for the reason.
- My change values are plain percentage points. Section 1.5 of the driver's text defines points for mark B2 as 100 times a difference of ln(error ratio). For MetricAnything on seven sets that would be about 34 instead of 33. A protocol must name one of the two.
- For RELLIS-3D I used rellis.jsonl.gz (motion-compensated), as K42 and the driver did. With rellis_nocomp the constant gives +16.5 and -8.4 instead of +17.2 and -8.3.
- Not checked: that metric_scale and the camera runs in the public files are right; that metric3d_v2 and metricanything_depthmap had the true camera (taken from the task text); that depthpro2 is the L size (taken from the order in K42 and the driver's text); sections 1.4 to 1.7 and 3 to 6, including the power numbers and the refitted constant.
- Order of work: my script and results were finished and hashed (FROZEN.txt) before I opened X7_ideas.md or any x7_*.py. While looking for the constant I had read K42's code, and a file listing showed me the names of the x7 scripts, not their content. After the freeze I read, but did not run, five x7 scripts, x7_new.py only in part.
- No repo file and no git state was changed. No depth model was run, and no reserved, locked, Wanderland, TruckScenes or Xperience 2 file was opened. Rows of locked ETH3D scenes in the public result files were dropped while reading. Files are in /private/tmp/claude-501/s/926784174036/scratchpad/recount_x7 (recount.py, compare.py, noise.py, out0.txt, recount_seed0.json); that folder is temporary.

# 3. What is already published
(a) LARGELY PUBLISHED AS NUMBERS, and too broad as a general sentence.
- DIMED (2611.20518v2), Sec. 4.1 and Table 3 (seven MoGe-2 benchmarks, sets weighted equally): says the ranking depends on whether the camera is given. With the camera, MoGe-2, MoGe-3, MetricAnything point map and UniK3D lie within .003 in delta1. Without it MetricAnything leads (.857) and the MoGe models drop to .74 to .77. Version 1 already says nearly the same (within .005).
- DIMED Table 3, absolute size error without / with camera: MoGe-2 .146/.094, MetricAnything .116/.106, FoundationGeo .123/.107, UniK3D .127/.097, Depth Pro 2 L .129/.097, MoGe-3 .150/.090, UniDepthV2 .163/.131. Per set: Tables H.1 to H.7. So the size leads of four models turn into small deficits in a published table. The text does not say it in those words, and gives no paired gain or interval against MoGe-2.
- ContextDepth (2612.15290), Table S8 (3,406 full photos), delta1 without / with camera: MoGe-2 78.35/86.77, UniK3D 80.85/83.94, MoGe-3 79.63/84.83. Table S2 (2,635 crops) shows the same flip for UniK3D and UniDepthV2.
- MetricAnything (2601.22054), its own Tables 5 and 6 (4 sets): its AbsRel lead over MoGe-2 shrinks from 9.81 vs 14.90 to 9.69 vs 11.32 with the camera. The text does not point this out.
- Against (a) as a general rule: Depth Pro 2 H+ with camera still leads MoGe-2 in delta1 (.917 vs .877 to .879) and failures (5.1% vs 8.0 to 8.1%) (DIMED Tables K.1, K.3). Depth Pro 2 (2611.26603), Table 2, 11 sets: H+, UniK3D and UniDepthV2 keep better average ranks than MoGe-2 with the true camera. MetricScenes/WildMoGe (2606.02379), Table 1: WildMoGe keeps its lead on the MetricScenes test set with the true camera (AbsRel 26.0 vs 35.1).

(b) IDEA PUBLISHED, THIS TEST NOT FOUND.
- DIMED App. D defines the part of the size error that one global constant could remove: median 14% over 140 model-set cells. It is computed in hindsight per set; no constant is applied. Sec. 3.3 says a large spread cannot be fixed this way.
- Dana et al. (2303.07662): one scalar fitted on a labelled domain and moved to another, for self-supervised models without metric size.
- Polyp sizing (2605.20461), Table 1 and the scale section: one factor fitted on the training set, used as a control in a medical size task. It slightly hurts (.725 to .716).
- H-MoGe (2612.03132), Table 2: older models with one factor per photo, from people's height, shown beside the new method. MoGe-2 AbsRel .2023 to .1697.
- Contrary evidence to cite: ContextDepth Table S2. Rescaling MoGe-2 by its error on one retrieved reference photo hurts (62.63 to 48.70 with references from other datasets). That is a per-photo factor, not one constant.

(c) PREMISE PUBLISHED, THE TEST OF THE CONSTANT NOT FOUND.
- DIMED App. F: without the camera MoGe-2 predicts too near on 6 of 7 sets; with it the bias is within .03 except on HAMMER (+.20). Table 3: average bias -.069 to +.032. App. B explains how the camera enters MoGe-type models (through the shift, not the scale output).
- FoundationGeo (2607.11588), Sec. 3.3 and Fig. 4: blames most of the remaining gap on unusual focal lengths, without a true-camera run.
- Noor and Arifin (2611.17903), Table 2: with the true camera the size error of unzoomed photos falls for MoGe-2-S (.214 to .146) and UniDepthV2-S (.138 to .104), but rises for Depth Pro (.136 to .189). So the camera does not help every model.
- Zsoldos (2612.32398), Sec. 4: the models' own focal guess explains 73% of the size change under digital zoom. Zoom only, not the standing bias on normal photos.
- Limit: Insta360 paper (2610.35554), Sec. 5.9: with known field of view MoGe-2 still has a mean absolute bias of 11% outdoors and 5% indoors.

(d) HALF PUBLISHED.
- DIMED Sec. 5.2 and Table G.1 (with camera): failure flags of models correlate .24 within scenes on HAMMER and DIODE; on shared-failure photos 99.5% (HAMMER) and 82% (DIODE) of failing models err in the same direction. Sec. 6.2 and App. J (12 models, 8 TUM sequences): the sequence explains 84% of the variation, the model 7%.
- DIMED Sec. 5.3: what separates the models' averages is mainly a size bias per dataset. Together these are close to (d). It does not split signed errors of two model lines into a place part and a set average.

(e) CAMERA HALF PUBLISHED, CONSTANT HALF NOT FOUND.
- Reporting with and without the true camera is common: MoGe-2 (2507.02546) Tables 3 and B.4, Depth Pro 2 Table 2, MetricScenes Table 1. DIMED Sec. 9 item (iv) recommends it as a separate condition.
- Nearest to the constant half: H-MoGe Table 2 (a per-photo factor).

## Still new, as far as the search shows
New only as far as about 14 searches and the papers listed here show.

(a) Only the paired gains with place intervals. This is a recount of DIMED's public results, not a discovery. My own light check (4,325 exposed photos, sites equal in a set, sets equal, 2,000 draws; it reuses K42's site and weight code, so it is NOT an independent recount) gives this gain over MoGe-2 in size error, without camera then with camera:
- MetricAnything point map +20.6 [14.7, 26.8], then -12.0 [-19.7, -5.9]
- FoundationGeo +11.3 [.7, 20.2], then -15.0 [-32.0, -1.7]
- UniK3D L +11.9 [2.3, 21.0], then -2.4 [-18.8, 10.9]
- Depth Pro 2 L +9.1 [1.7, 15.4], then -4.3 [-16.7, 5.3]
- Depth Pro 2 H+ +23.7 [17.0, 29.3], then +8.8 [-6.1, 20.9]
- MoGe-3 L -5.4 [-12.6, .9], then +4.2 [-1.8, 9.7]
- UniDepthV2 L -11.9 [-24.2, -.6], then -33.9 [-54.6, -17.5]
Five of 18 runs clearly beat MoGe-2 without the camera; none of 18 does with it. All five lose ground, each with an interval that excludes no change. H+ is missing from the X7 table and must be added: its lead shrinks but is not shown to be gone.

(b) One fixed constant, fitted on other data, put on MoGe-2 and used as a control for newer general depth models. Not found elsewhere.

(c) The same constant tested with and without the true camera. My check on the seven sets: +7.9% [5.4, 10.8] without, -15.3% [-19.5, -11.6] with, and worse on 7 of 7 sets with the camera. The camera alone lowers MoGe-2's error by 34.9% [26.8, 43.2]. X7's three other sets (ZEDD, RELLIS-3D, FIORD) were not rechecked.

(d) The signed split: two model lines whose set averages have opposite signs while their place parts agree. Not found elsewhere. It is clear on KITTI only among the opposite-sign sets.

(e) Asking for both controls side by side, above all the constant. Not found elsewhere. It is a reporting suggestion, not a finding.

## Wording allowed
(a) "On the seven MoGe-2 benchmarks, five of 18 published model runs have a clearly lower size error than MoGe-2 without the camera, and none has with the true camera. The averages behind this were already in DIMED (Table 3); we add paired intervals over places."
Add next to it: "Depth Pro 2 H+ still leads by 8.8% [-6.1, 20.9], so a real lead is not ruled out, and it leads in delta1. On other sets some leads stay."
Do not write "vanish", "recent models" without the list, or "equal to MoGe-2". Use only after the independent recount agrees. Our own three Gate 1 sets speak against a general rule: with camera UniK3D is 24% and UniDepthV2 38% better than MoGe-2 there (X7 notes, not rechecked).

(b) "On seven exposed sets without the camera, one constant (+.0407) fitted on other data lowers MoGe-2's size error by 7.9% [5.4, 10.8]. Of the five published runs that clearly beat plain MoGe-2, two still clearly beat MoGe-2 plus the constant."
Do not write "most published runs do not beat it": true by count, but 13 of the 18 do not clearly beat plain MoGe-2 either, and sizes of one family are not separate methods. Cite ContextDepth Table S2 as contrary evidence for per-photo factors.

(c) "Without the camera the constant lowers MoGe-2's average size error. With the true camera the same constant raises it on all ten exposed sets. This fits DIMED's finding that most of MoGe-2's too-near bias goes away with the true camera."
Do not write "is a lens repair" or "proves". Without the camera the constant already hurts on NYUv2 (-8%) and ETH3D (-7%), and KITTI gives the largest gain (+20%).

(d) "On KITTI without the camera, the MoGe line and the Uni line have set averages of opposite sign (-.13 and +.05), yet their errors rise and fall together from place to place (+.69 [.31, .80]). DIMED already showed that models share failures within scenes and differ by a bias per dataset."
Do not write it as a general rule. RELLIS-3D (+.35 [-.13, .83]) and DIODE (+.14 [-.19, .45]) are open. These numbers come from the X7 notes; I did not recompute them.

(e) "We suggest showing a new model's size gain beside two controls: the older model plus one constant fitted elsewhere, and both models with the true camera. The second is common and recommended by DIMED; we did not find the first for general depth models."

## Sources
- https://arxiv.org/abs/2611.20518 (DIMED; v2 read in full with Appendices A-K; v1 compared by keyword only): Sec. 3.3, 4.1, 4.2, 5.2, 5.3, 6.2, 7, 9; Tables 3, G.1, H.1-H.7, K.1, K.3; App. B, C, D, F, J, K
- https://arxiv.org/abs/2507.02546 (MoGe-2): Tables 3 and B.4
- https://arxiv.org/abs/2601.22054 (MetricAnything): Tables 5 and 6
- https://arxiv.org/abs/2611.26603 (Depth Pro 2): Tables 2, 8, 14
- https://arxiv.org/abs/2606.02379 (MetricScenes / WildMoGe): Table 1
- https://arxiv.org/abs/2612.15290 (ContextDepth): App. C.1, Tables S2 and S8
- https://arxiv.org/abs/2612.03132 (H-MoGe): Table 2, global scaling baseline
- https://arxiv.org/abs/2605.20461 (polyp sizing): Table 1 and the scale passages only, one global factor from the training set
- https://arxiv.org/abs/2303.07662 (Dana et al.): one scalar moved between domains, Table 3 and ablation
- https://arxiv.org/abs/2610.16945 (UniMetric): one scale per sequence, not a fixed constant
- https://arxiv.org/abs/2612.32398 (Zsoldos): Eq. 1, Sec. 4.2-4.4, Table 1
- https://arxiv.org/abs/2611.17903 (Noor and Arifin): Table 2 and the same-network, true-camera section
- https://arxiv.org/abs/2607.11588 (FoundationGeo): Sec. 3.3, Fig. 4
- https://arxiv.org/abs/2610.12423 (PUMPIRE): Table 9, App. E; true camera only in back-projection worsens 47 of 56 pairs
- https://arxiv.org/abs/2610.35554 (Insta360 paper): Sec. 5.9, Table 4
- https://arxiv.org/abs/2612.17342 (MAGE): Table S5, strong retraining control, no constant and no true camera
- https://arxiv.org/abs/2609.01172 (survey by Liu et al.): aligns metric models before comparing, so size is not compared
