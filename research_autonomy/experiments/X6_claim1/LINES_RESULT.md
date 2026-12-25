# Averaging counted in model lines: result

> **Where the files are (added 2026-12-24, text below unchanged).** The temporary folders named on this page are saved in Git: `judge_x7` and `recount_x7` in `experiments/X6_claim1/evidence/`, `lines_A` to `lines_D` in `experiments/X6_claim1/lines/`. The public per-photo files that the programs read are stored as errors in `results/dimed_errors/errors_44runs.npz`; how to run everything from there: `experiments/X6_claim1/evidence/WHERE.md`.
2026-12-23, spec `LINES_SPEC.md` (commit 5037f68, before any number). Exposed photos, public results. **Description, no mark, no claim.** Two agents computed it separately; 9,284 numbers agree to 1e-13 once the random seed is the same. Scripts and outputs: `lines/`.

**In short**
- **True camera given:** the 6th line adds 1.7% [1.2, 2.2]. This depends on HAMMER (7 places); without that set the 6th line still adds 2.9% [2.2, 3.6].
- **No camera:** only three lines exist (four with FoundationGeo apart). The last one still adds 9.5% [7.2, 12.1] (5.5% [4.4, 6.8]). A stop is not seen.
- **A relative adds less:** as second member without camera 7.4%, a model of another line 17.0%.
- **FoundationGeo is its own line by weights** (starts from DINOv3). It shares MoGe's decoder, losses, camera solver and most training sets. The MetricAnything depth map does not belong to Depth Pro.

## Reading
**True camera given:** averaging is flat from the 6th line (1.7% [1.2, 2.2]). The 5th just misses (2.3%, upper end 3.02). Place part only: from the 4th (2.1% [1.6, 2.7]). Corrected table: 6th, and 5th for the place part. This rests on HAMMER (7 places): without it, the 6th line still adds 2.9% [2.2, 3.6].

**No camera:** only three lines exist (four if corrected). The last still adds 9.5% [7.2, 12.1] (corrected 5.5% [4.4, 6.8]); place part 5.9% (3.5%). Not flat; where it would be is unknown.

**Counting models misleads.** The five frozen models are two lines (three if corrected). As a second member without camera, a relative adds 7.4%, a model of another line 17.0%. In the frozen order UniK3D adds 0.5% [-1.6, 2.8], yet the fifth model is not flat.

**A1 (errors shared):** supported on average, c = .39 [.21, .52] without camera. For the plan's two lines it holds on NYUv2, iBims-1 and DDAD, fails on KITTI (-.33 [-.76, -.01]), and cannot be read on the three small sets.
**A2 (averaging stops):** dropping it was right. Its fifth model is a relative, and two lines cannot show a stop. The driver's other A2 (two lines gain 5%) holds on all seven sets, but only says c is below about .8. D46 has since replaced both marks.

**It cannot say** anything about new places, other lines, or a stop without camera. All photos are exposed, and some models trained on these sets.

## Differences between the two calculations
**A and B agree. The only cause of every difference is the random seed.** (Scripts and outputs: /private/tmp/claude-501/s/926784174036/scratchpad/lines_D)

**Raw data.** The error tables of A and B are identical for all 21 runs they share (4,325 photos). My own read of the public files gives the same 90,825 values, with locked ETH3D scenes skipped by name.

**Number by number.** I compared 9,284 numbers: K main, U main, five other line tables and the model curves.
- Every point value agrees to rounding (largest gap 1e-13).
- 5,088 interval ends differ. The largest gaps are .57 points in a gain and .014 in an error (HAMMER, 7 places).
- **Cause:** seed 0 (A) against 20261223 (B). When I ran A's code with B's seed, all 9,284 numbers matched to 1e-13 and no flag differed.

**Two "flat" flags differ, both from the seed:**

| Flag | A | B | Settled |
|---|---|---|---|
| K main, line average, 5th line | flat, upper end 2.997 | not flat, 3.041 | **B is right.** With 200,000 draws the upper end is 3.016. A's flag was luck: 27 of 100 runs of 2,000 draws fall below 3 |
| K five models, frozen order, place part with set averages held fixed (an extra outside the spec) | flat, 2.90 | not flat, 3.20 | Not settled; no result uses it |

**Where the agents judge differently**
1. **MetricAnything depth map.** The spec puts it under Depth Pro. All three agents find that wrong by the spec's own rule. Its model card says "trained from scratch using DINOv3". I also get C's cosines: .08 and .07 with the two Depth Pro models, .29 with the MetricAnything point map.
   - A and B move it to the MoGe line. That is right by the letter of the spec, which counts a shared maker: Li Auto also made the point map, and the point map is tuned from MoGe-2.
   - C gives it its own line. That fits weights and errors better, but not the spec's words.
   - I ran both. Both are flat from the 6th line.
2. **FoundationGeo.** All three agree it is its own line. Its paper and its training file say it starts from DINOv3.
3. **HAMMER.** Only B reports that the flat point depends on this one set. My own code confirms it.
4. **C's numbers.** On all photos, without MoGe-2, I get the same shares as C: .62 (NYUv2), .73 (iBims-1) and .48 (DDAD).

**Corrected tables.** A's code and B's code agree on them to 1e-13 with one seed. A slow loop of my own gives the same point values for the line averages I checked (two sizes per table).

**Without a twin in the other JSON:** three of A's extra versions (depth map moved alone, Metric3D plain run, no DepthVLM) and B's version with set averages removed fully. I did not check these.

## Tables
Raw metric error, no alignment: mean |ln(pred/truth)| per photo. 4,325 exposed photos, 7 sets with equal weight. K = true camera given, U = no camera. [ ] = 95% from 20,000 draws of places (ten blocks of the spec's 2,000, so the ends are steadier). "Place part" = each line's set average moved to the mean over lines. **flat** = upper end of the gain below 3%.

**1. Curve over lines, spec table**

| Lines | K, line average | K, one member | K, line average, place part | K, one member, place part |
|---|---|---|---|---|
| 1 | .118 [.102, .134] | .120 [.103, .137] | .109 [.092, .124] | .112 [.094, .128] |
| 2 | .103 [.087, .119] | .105 [.088, .122] | .098 [.081, .114] | .100 [.083, .118] |
| 3 | .097 [.081, .113] | .099 [.082, .116] | .094 [.078, .110] | .096 [.079, .113] |
| 4 | .093 [.077, .110] | .095 [.078, .113] | .092 [.076, .108] | .094 [.077, .111] |
| 5 | .091 [.075, .108] | .093 [.076, .110] | .091 [.074, .107] | .092 [.075, .110] |
| 6 | .090 [.074, .106] | .091 [.074, .109] | .090 [.074, .106] | .091 [.074, .109] |

| Lines | U, line average | U, one member | U, line average, place part | U, one member, place part |
|---|---|---|---|---|
| 1 | .143 [.129, .159] | .143 [.129, .157] | .130 [.115, .144] | .130 [.116, .144] |
| 2 | .118 [.104, .134] | .116 [.103, .131] | .114 [.099, .129] | .112 [.099, .127] |
| 3 | .107 [.092, .123] | .105 [.091, .120] | .107 [.092, .123] | .105 [.091, .120] |

**2. Gain of each added line, %, spec table**

| Line | Line average | One member | Line average, place part | One member, place part |
|---|---|---|---|---|
| K, 2nd | 12.8 [10.4, 15.5] | 12.3 [10.2, 14.8] | 10.0 [7.5, 11.8] | 10.3 [7.7, 12.3] |
| K, 3rd | 6.0 [4.8, 7.5] | 6.1 [4.9, 7.7] | 4.3 [3.2, 5.2] | 4.5 [3.3, 5.5] |
| K, 4th | 3.4 [2.7, 4.4] | 3.6 [2.8, 4.7] | 2.1 [1.6, 2.7] **flat** | 2.4 [1.8, 3.2] |
| K, 5th | 2.3 [1.8, 3.02], just not flat | 2.5 [1.9, 3.3] | 1.3 [1.0, 1.7] **flat** | 1.7 [1.2, 2.2] **flat** |
| K, 6th | 1.7 [1.2, 2.2] **flat** | 1.9 [1.4, 2.6] **flat** | .9 [.7, 1.2] **flat** | 1.2 [.9, 1.6] **flat** |
| U, 2nd | 17.6 [14.7, 20.7] | 18.3 [15.7, 21.2] | 12.5 [9.7, 15.1] | 13.5 [10.9, 15.9] |
| U, 3rd | 9.5 [7.2, 12.1] | 10.2 [8.2, 12.4] | 5.9 [4.4, 7.5] | 6.8 [5.2, 8.5] |

**3. Corrected line tables** (line average). FoundationGeo is its own line. The MetricAnything depth map leaves Depth Pro: version "maker" puts it in the MoGe line (7 lines), version "own" gives it its own line (8 lines, agent C). In U only FoundationGeo moves (4 lines).

Curve:

| Lines | K "maker" | K "own" | U corrected |
|---|---|---|---|
| 1 | .120 [.104, .137] | .120 [.107, .135] | .141 [.128, .155] |
| 2 | .104 [.089, .121] | .102 [.088, .116] | .118 [.105, .131] |
| 3 | .098 [.082, .114] | .094 [.079, .109] | .107 [.095, .120] |
| 4 | .094 [.078, .110] | .089 [.075, .104] | .101 [.089, .114] |
| 5 | .091 [.076, .108] | .086 [.072, .102] | - |
| 6 | .090 [.074, .106] | .085 [.070, .100] | - |
| 7 | .088 [.073, .105] | .083 [.068, .099] | - |
| 8 | - | .082 [.067, .098] | - |

Gain, %:

| Line | K "maker" | K "maker", place part | K "own" | K "own", place part | U corrected | U corrected, place part |
|---|---|---|---|---|---|---|
| 2nd | 13.1 [11.0, 15.5] | 10.8 [8.4, 12.7] | 15.5 [13.3, 18.0] | 11.3 [9.2, 13.4] | 16.8 [14.6, 19.1] | 13.1 [11.0, 14.9] |
| 3rd | 6.5 [5.3, 8.0] | 5.0 [3.7, 6.0] | 8.1 [6.4, 10.1] | 5.6 [4.1, 6.7] | 9.0 [7.5, 10.8] | 6.2 [4.9, 7.4] |
| 4th | 3.8 [3.0, 4.9] | 2.6 [2.0, 3.3] | 4.7 [3.6, 6.1] | 3.2 [2.4, 3.9] | 5.5 [4.4, 6.8] | 3.5 [2.7, 4.3] |
| 5th | 2.7 [2.0, 3.4] | 1.7 [1.2, 2.2] **flat** | 3.1 [2.4, 4.0] | 2.0 [1.5, 2.5] **flat** | - | - |
| 6th | 2.0 [1.5, 2.6] **flat** | 1.2 [.9, 1.7] **flat** | 2.2 [1.6, 2.9] **flat** | 1.4 [1.0, 1.8] **flat** | - | - |
| 7th | 1.5 [1.1, 2.0] **flat** | .9 [.6, 1.2] **flat** | 1.6 [1.2, 2.1] **flat** | 1.0 [.7, 1.3] **flat** | - | - |
| 8th | - | - | 1.2 [.9, 1.6] **flat** | .7 [.5, 1.0] **flat** | - | - |

With one member per line the first flat line is the same (6th; 5th for the place part).

**4. Shared share c/v between two different lines, spec table**

| Set (places) | K, line average | K, from set averages alone | K, one member | U, line average | U, from set averages alone | U, one member |
|---|---|---|---|---|---|---|
| NYUv2 (654) | .47 [.42, .51] | .00 [-.02, .02] | .35 [.30, .39] | .61 [.56, .65] | .10 [.06, .14] | .42 [.35, .47] |
| KITTI (28) | .24 [.16, .31] | -.05 [-.07, -.02] | .25 [.15, .33] | .19 [.09, .28] | .09 [.00, .18] | .05 [-.04, .12] |
| ETH3D (10) | .16 [.07, .25] | -.05 [-.07, .03] | .23 [.06, .44] | .12 [-.07, .25] | -.10 [-.18, -.02] | .38 [.25, .53] |
| iBims-1 (100) | .43 [.32, .51] | -.01 [-.03, .03] | .43 [.31, .51] | .63 [.32, .79] | -.05 [-.10, -.01] | .53 [.17, .74] |
| DDAD (1000) | .28 [.25, .30] | .16 [.14, .17] | .22 [.19, .26] | .29 [.25, .33] | .10 [.08, .13] | .46 [.42, .50] |
| DIODE (20) | .19 [.09, .32] | .03 [-.04, .13] | .15 [.05, .27] | .17 [.03, .37] | .15 [.06, .25] | .07 [-.06, .24] |
| HAMMER (7) | .63 [.44, .70] | .39 [.29, .51] | .68 [.52, .73] | .73 [.12, .86] | .11 [-.15, .33] | .64 [.00, .79] |
| **All sets** (mean c / mean v) | **.46 [.30, .55]** | .23 [.12, .35] | .49 [.31, .58] | **.39 [.21, .52]** | .07 [.01, .17] | .38 [.19, .52] |

Corrected tables, all sets: K "maker" .44 [.28, .54], K "own" .39 [.24, .48], U .38 [.24, .49]. The five models: K .60 [.38, .73], U .49 [.34, .60].

**5. Expected against measured** (root mean square, line average, spec table; the curve with the measured c equals the measured curve by algebra)

| Lines | K, measured | K, if only set averages were shared | U, measured | U, if only set averages were shared |
|---|---|---|---|---|
| 1 | .202 [.162, .239] | .202 [.162, .239] | .213 [.185, .239] | .213 [.185, .239] |
| 2 | .173 [.131, .210] | .159 [.122, .195] | .177 [.146, .206] | .155 [.133, .181] |
| 3 | .162 [.119, .199] | .141 [.105, .178] | .163 [.129, .195] | .131 [.110, .158] |
| 4 | .156 [.113, .194] | .132 [.096, .169] | - | - |
| 5 | .153 [.109, .190] | .126 [.090, .164] | - | - |
| 6 | .150 [.106, .188] | .121 [.085, .160] | - | - |
| endless (formula) | .138 [.091, .176] | .098 [.058, .139] | .132 [.087, .169] | .055 [.022, .097] |

**6. Curve over the five models** (order: MetricAnything point map, FoundationGeo, UniDepthV2, UniK3D, MoGe-2)

| Models | K, frozen order | K, any order | U, frozen order | U, any order |
|---|---|---|---|---|
| 1 | .103 [.087, .120] | .104 [.089, .120] | .112 [.097, .129] | .132 [.119, .146] |
| 2 | .092 [.077, .108] | .093 [.078, .108] | .105 [.093, .117] | .113 [.100, .127] |
| 3 | .087 [.072, .103] | .088 [.073, .104] | .100 [.086, .113] | .106 [.093, .119] |
| 4 | .085 [.070, .101] | .085 [.070, .101] | .099 [.085, .113] | .101 [.088, .115] |
| 5 | .083 [.068, .099] | .083 [.068, .099] | .098 [.085, .112] | .098 [.085, .112] |

Gain, %:

| Model | K, frozen order | K, any order | K, frozen, place part | U, frozen order | U, any order | U, frozen, place part |
|---|---|---|---|---|---|---|
| 2nd | 11.3 [5.9, 16.4] | 10.7 [8.9, 13.0] | 3.4 [-1.6, 7.4] | 6.3 [-.8, 11.8] | 14.0 [12.1, 16.1] | 8.7 [2.6, 13.1] |
| 3rd | 4.6 [.1, 9.4] | 5.1 [4.0, 6.6] | 7.4 [3.5, 11.7] | 5.4 [-.3, 11.3] | 7.0 [5.7, 8.4] | 2.8 [-1.3, 7.0] |
| 4th | 2.4 [.1, 4.7] | 3.2 [2.3, 4.4] | 2.9 [1.6, 4.5] | .5 [-1.6, 2.8] **flat** | 4.3 [3.5, 5.4] | .7 [-.9, 2.2] **flat** |
| 5th | 2.6 [.3, 5.1] | 2.3 [1.6, 3.4] | .6 [-.6, 2.0] **flat** | .9 [-1.9, 3.7] | 2.9 [2.3, 3.6] | .9 [-.9, 2.9] **flat** |

**7. Extras, not in the spec, made after the results were known**

*a) HAMMER left out* (4,000 draws)

| Table | Gains of the last lines, % | Flat from | c/v |
|---|---|---|---|
| K, spec | 5th 3.9 [3.1, 4.8]; 6th 2.9 [2.2, 3.6] | not within 6 | .23 [.16, .30] |
| K "maker" | 6th 3.3 [2.5, 4.1]; 7th 2.5 [1.9, 3.2] | not within 7 | .20 [.14, .26] |
| K "own" | 6th 3.2 [2.6, 3.9]; 7th 2.4 [1.9, 3.0]; 8th 1.9 [1.4, 2.4] | 8th | .21 [.16, .27] |
| U, spec | 3rd 9.5 [7.5, 11.8] | not within 3 | .25 [.16, .34] |

*b) Gain of averaging two models over their mean, %* (2,000 draws)

| Table | Same line | Different lines | Difference |
|---|---|---|---|
| K, spec | 10.0 [8.6, 11.7] | 14.4 [12.5, 16.6] | 4.3 [3.0, 5.9] |
| K "own" | 5.2 [4.3, 6.2] | 14.4 [12.6, 16.6] | 9.2 [7.9, 10.7] |
| U, spec | 7.4 [6.4, 8.6] | 17.0 [14.9, 19.4] | 9.6 [7.6, 11.8] |
| U corrected | 5.8 [4.9, 7.0] | 16.1 [14.2, 18.2] | 10.3 [8.8, 12.0] |

*c) All models in any order:* the first flat model is the 7th, both for the 12 models of K (1.8% [1.4, 2.4]) and the 8 models of U (2.1% [1.6, 2.7]).

*d) The claim 1 pair of lines* (MetricAnything + FoundationGeo + MoGe-2 against UniDepthV2 + UniK3D). Errors averaged inside a place first; no correction for ruler error; 4,000 draws; gain in root mean square over the mean of the two lines.

| Set | c, no camera | Gain, %, no camera | c, true camera | Gain, %, true camera |
|---|---|---|---|---|
| NYUv2 | .57 [.50, .62] | 10.6 [9.0, 12.3] | .35 [.26, .42] | 18.0 [15.8, 20.5] |
| KITTI | -.33 [-.76, -.01] | 40.0 [24.8, 65.4] | .55 [.26, .73] | 10.9 [6.1, 18.8] |
| ETH3D | .09 [-.33, .48] | 16.3 [3.6, 34.6] | .08 [-.27, .56] | 18.6 [5.8, 31.9] |
| iBims-1 | .73 [.49, .86] | 5.9 [3.1, 11.1] | .85 [.70, .92] | 3.8 [2.0, 7.1] |
| DDAD | .60 [.56, .63] | 10.5 [9.5, 11.6] | .18 [.12, .24] | 22.5 [20.6, 24.5] |
| DIODE | .22 [-.20, .68] | 21.7 [8.2, 36.6] | -.24 [-.53, .21] | 36.5 [20.7, 50.7] |
| HAMMER | .54 [-.32, .80] | 8.9 [2.0, 39.5] | .95 [.80, .99] | 1.1 [.2, 2.4] |

## Warnings
- A1 and A2 are no longer the current marks. While I worked, decision D46 and a new draft plan (experiments/X6_claim1/PROTOCOL.md, commit 9d2b60b, 12:47) replaced them with M1 to M3. A2 also had two meanings: 'averaging saturates' in batch 5 and 'two lines gain at least 5%' in batch 6. The reading covers both. I did not compute M1 to M3.
- The new draft still puts FoundationGeo in the MoGe line, but by the spec's own rule it is a separate line. This matters on KITTI with the true camera: c is .55 [.26, .73] with FoundationGeo in the line and -.28 [-.55, .00] without it. Without camera, taking it out changes little (NYUv2 .47, KITTI -.32, iBims-1 .69, DDAD .64). Decide this before registration.
- Do not quote 'flat at the 6th line' without naming HAMMER. That set has only 7 places and by far the largest error. Without it, no true-camera table with 6 or 7 lines is flat, and the 8-line table is flat only at the 8th line. Without DIODE, the spec table is flat from the 5th line.
- Intervals are probably too narrow. In NYUv2, iBims-1 and DDAD every photo counts as its own place, although photos of one room or drive are related. ETH3D (10 places), DIODE (20) and HAMMER (7) are rough: in A's made-up-data test with 12 places per set, the 95% intervals held the truth in 89 to 93% of trials.
- The final tables use 20,000 draws, not the spec's 2,000, to remove seed noise. Point values are unchanged. With 2,000 draws, the 5th line with true camera comes out flat in 27 of 100 seeds, so A's JSON flag for it should not be used.
- The corrected table has two versions, because the spec's rule 'shares a maker' and the evidence from weights and errors point to different places for the MetricAnything depth map. Both are given, and both are flat from the 6th line. The spec's table stays the main one.
- Folder trap: metric3d_v2 and metricanything_depthmap always use the true camera although their names lack '_withK'. I confirmed this in the saved DIMED README. Sorting by folder name gives a false no-camera curve with four lines.
- All of table 7 (HAMMER left out, relatives against other lines, all models in any order, the plan's pair of lines) was made after seeing results. It is description, not a test.
- The levels of the line curve and the model curve should not be compared. The lines include weaker models (Depth Pro 1, DepthVLM), and the frozen order is a single path with wide intervals.
- Two time stamps are later than the commits that hold them: the spec says 12:45 but its commit is from 12:33, and the new draft says 12:55 but its commit is from 12:47. This does not weaken 'before any number'. Please correct the stamps.
- Not checked: model origins other than the two disputed ones and the MetricAnything point map (I read only pages the other agents had saved); whether DIMED's foundationgeo run is the FoundationGeo-1.1 named in the plan; C's label tests, R2 comparison, ZEDD and RELLIS-3D numbers; three of A's extra versions and B's version with set averages removed fully, which have no twin.
- No depth model was run, no cluster used, no repo file or git state changed by me, and no reserved, locked or fresh data opened. Other work changed the repo while I ran. My scripts and outputs are in /private/tmp/claude-501/s/926784174036/scratchpad/lines_D, a temporary folder: copy final.py, extras.py, compare.py, tables.md and the final_*.json files into the repo if these results are to be cited.

# Check of the driver's numbers
Method: my own reader and code. Dev half of the seven public sets plus the spent Gate 1 sets, signed error averaged inside a place first, places equal in a set. I then ran the driver's scratch script `x6_lineage.py`: it agrees with mine to .01, apart from ETH3D at .03 (5 places).

**The driver's statements**

| Statement | Verdict | Mine |
|---|---|---|
| Cosine .57 inside a line, .24 across, mean of eight sets | Confirmed | .57 [.50, .63] and .24 [.13, .35] |
| Shared share NYUv2 .58, iBims-1 .58, DDAD .46, ZEDD .50 | Confirmed, but computed WITHOUT MoGe-2 | .58 [.50, .65], .58 [.39, .76], .46 [.38, .52], .50 [.25, .69] |
| Two lines bring 11 to 14%, against 29% if unrelated | Confirmed for the driver's three pools, in root mean square | Foot 14.1 [9.4, 19.5], driving 11.3 [9.8, 12.9], NYUv2 11.7 [9.5, 14.6]; unrelated 28 to 29. In mean abs error: 15.1, 12.7, 15.7 |
| R1.0: five models share .46 | Confirmed | .458 |
| R1.0: best trio .098, all five .097 | Confirmed | .0976 and .0973; difference .0003 [-.0031, .0040] |

**What the box should add**
1. **Two definitions are mixed.** The four shares use MetricAnything + FoundationGeo against Uni. The cosines, the 11 to 14% and the proposed mark A1 all include MoGe-2. With MoGe-2 the shares are: NYUv2 .52 [.43, .60], iBims-1 .54 [.34, .71], DDAD .58 [.52, .64], ZEDD .51 [.29, .69].
2. **The other four sets are not named.** With MoGe-2: KITTI -.30 [-.90, .10] (14 places), RELLIS-3D .05 [-.20, .24] (20), DIODE .02 [-.48, .91] (10), ETH3D -.33 [-.62, .03] (5). The proposed bar (lower bound at least .10) would pass on 4 of 8 exposed sets.
3. **.24 depends on tiny sets.** On the five sets with 20 or more places it is .58 inside and .42 across.
4. **.57 is mostly the Uni pair.** UniDepthV2 with UniK3D is .80; the three MoGe pairs average .49. On RELLIS-3D inside (.04) is below across (.23).
5. **The driving pool is 500 DDAD photos plus 14 KITTI places.** Its interval is too narrow (neighbouring frames), and KITTI alone points the other way. The power of 1.00 for driving rests on this pool; I did not recompute power.
6. **All exposed photos instead of the dev half** (nine sets): .61 and .34. Shares without MoGe-2: NYUv2 .62, iBims-1 .73, DDAD .48, ZEDD .50.

**R1.0 in lines.** The five models are three lines (MoGe-2 + FoundationGeo, Depth Pro 2, UniDepthV2 + UniK3D). The .46 splits into .63 inside and .42 across. The best trio is FoundationGeo + Depth Pro 2 + UniK3D, one per line. It was picked after seeing results, but picking the trio on six sets and scoring the seventh also gives .0976. The mean over all ten trios is .1065. The .46 is per photo with set averages removed, so do not compare it with the .46 to .58 above.

**Against `experiments/R2/A_RESULT.md`: no conflict.** R2 asked whether the label adds something once error correlation is known. The driver says the label goes with error correlation. R2's own file shows this: mean correlation .73 inside a line, .41 across. Label effect on pair gain, points per sd, my rerun:

| Labels used | Label alone | Label with correlation known |
|---|---|---|
| FoundationGeo separate (R2 main) | -4.6 [-6.5, -2.3] | -1.1 [-3.7, 0.7] |
| FoundationGeo in MoGe (as in the box) | -5.1 [-6.6, -2.6] | -2.3 [-4.6, -0.4] |
| Lines as in LINES_SPEC | -6.1 [-7.1, -4.9] | -4.2 [-5.6, -2.3] |

So the box's sentence "the lineage label added nothing" holds only for R2's main labels, not for the grouping the box itself uses. An interval that includes 0 is also not proof of nothing. The third row is my own, after the fact.

**Label test with shuffled labels** (seven sets, all exposed, spec labels, after the fact): no camera, 8 models, .67 inside and .35 across, p = .005. True camera, 12 models, .49 and .35, p = .026; with the MetricAnything depth map moved out of Depth Pro, .59 and .34, p = .001. With only the box's five models no such test can go below p = .10 (ten ways to split them); the MoGe/Uni split does rank first of ten.

# Ancestry
The spec defines a line by shared weights, training start or maker. By that rule two entries are wrong: `metricanything_depthmap` and `foundationgeo`. The table is the same as the DIMED authors' own family list, which groups by shared solver, authors or base model (Table 2 and Appendix G of https://arxiv.org/abs/2611.20518).

| Model | Starts from | Maker | Verdict on its line |
|---|---|---|---|
| moge2 | DINOv2 ViT-L (https://arxiv.org/html/2507.02546) | Microsoft Research, USTC | MoGe, right |
| moge3 | MoGe-2 weights (https://arxiv.org/html/2607.17967v2) | Microsoft Research, Tsinghua, USTC | MoGe, right |
| metricanything_pointmap | All weights from MoGe-2, then 10k steps on labels from Li Auto's teacher (https://huggingface.co/yjh001/metricanything_student_pointmap ; https://arxiv.org/html/2601.22054, training details) | Li Auto | MoGe by weights, right |
| **foundationgeo** | **DINOv3 ViT-L, not MoGe** (https://arxiv.org/html/2607.11588 ; https://github.com/mx-liu6/FoundationGeo/blob/main/configs/train/BaseModel.json) | Univ. of Hong Kong, Didi Voyager | **Wrong by the spec's rule: own line.** It shares MoGe's decoder, losses and camera solver, and 14 of its 19 training sets are in MoGe-2's 24. The repo thanks MoGe. |
| unidepth_v2 | DINO weights; DIMED lists DINOv2 (https://arxiv.org/html/2502.20110) | ETH Zurich | Uni, right |
| unik3d | DINO weights; DIMED lists DINOv2 (https://arxiv.org/html/2503.16591) | ETH Zurich, same seven authors | Uni, right. All 23 UniDepthV2 training sets are among its 26. I found no statement that it starts from UniDepth weights. |
| depth_pro | DINOv2 ViT-L (https://arxiv.org/html/2410.02073) | Apple | Depth Pro, right |
| depthpro2 | DINOv3, not Depth Pro weights (https://arxiv.org/html/2611.26603) | Apple; three authors in common | Right by maker only |
| **metricanything_depthmap** | **DINOv3 ViT-H+, trained from scratch** (https://huggingface.co/yjh001/metricanything_student_depthmap) | Li Auto | **Wrong: not Depth Pro.** It only reuses Depth Pro's network design and focal formula. Maker and teacher labels are those of the MetricAnything point map. |
| metric3d_v2 | DINOv2 with registers (https://arxiv.org/html/2404.15506) | HKUST and others | Own line, right |
| da3_metric | DINOv2 (https://arxiv.org/html/2511.10647, section 4.4) | ByteDance Seed | Own line by weights, but it uses Metric3D v2's camera method and shares 10 of its 13 listed training sets |
| depthvlm | Qwen3-VL-4B (https://huggingface.co/JonnyYu828/DepthVLM-4B ; https://arxiv.org/html/2605.15876) | separate team | Own line, right; 6 of its 8 training sets are in Metric3D v2's list |

**Do the errors agree with the corrections?**
- **MetricAnything depth map:** cosine .08 with Depth Pro and .07 with Depth Pro 2 (true camera), against .29 with its sister point map. It is not a Depth Pro relative in its errors.
- **FoundationGeo:** undecided. Eight-set mean cosine .42 to the MoGe pair and .27 to the Uni pair, difference .15 [-.04, .26]. On the four large sets it sides with MoGe: shared share .62 to .74 with MoGe-2 + MetricAnything, against .31 to .62 with Uni.
- As a separate line, inside and across become .72 [.67, .74] and .28 [.21, .37].

**Corrected table I propose**

| Line | Models |
|---|---|
| MoGe | moge2, moge3, metricanything_pointmap |
| FoundationGeo | foundationgeo (also report it inside MoGe) |
| Uni | unidepth_v2, unik3d |
| Depth Pro | depth_pro, depthpro2 (by maker) |
| MetricAnything depth map | metricanything_depthmap (same teacher as the point map; never under Depth Pro) |
| Metric3D | metric3d_v2 |
| Depth Anything 3 | da3_metric |
| DepthVLM | depthvlm |

**Lines are not independent, even when corrected**
- **Image backbone.** If "training start" included it, almost everything would be two lines: DINOv2 and DINOv3. In the errors, sharing a backbone shows nothing: mean correlation .45 and .40 with the same backbone, .46 with different ones. The definition should say "a depth model's weights".
- **Training data.** Waymo is in the list of every model except Depth Pro 1. MetricAnything's citations cover 17 of Metric3D v2's 18 training sets and 10 of the 13 listed for DA3.
- **The strongest pair across lines is DA3 with the MetricAnything point map, .70** (true camera), as high as inside a line. Shared data may explain it; I did not test that. So adding Metric3D and DA3 does not add two clean new lines.

**The driver's box:** "MetricAnything's point map is fine-tuned from MoGe-2", "FoundationGeo builds on MoGe code" and "UniDepthV2 and UniK3D come from one group" are all confirmed. "About two lines" is two by recipe and three by weights.

# Problems found
- Folder trap for LINES_SPEC: the runs `metric3d_v2` and `metricanything_depthmap` have no `_withK` suffix but ARE true-camera runs (DIMED `eval/run.sh` and `analysis/load_results.py`; these models have no no-camera form). A script that sorts by suffix puts them in the no-camera condition. I made this mistake in my first label test and fixed it; the numbers here are after the fix. The no-camera condition has only three lines in the spec's table (MoGe, Uni, Depth Pro), or four with FoundationGeo apart.
- The box mixes two definitions: the shared shares leave MoGe-2 out, while the cosines, the 11 to 14% and the proposed mark A1 include it. One definition must be fixed before the judge rules.
- The box names four of eight sets. The driver's own output also has KITTI .10, DIODE -.04, ETH3D -.45 and RELLIS-3D .85 (without MoGe-2). They are small sets, but the .24 average includes them.
- The driver's scripts for these numbers, `x6_lineage.py` and `x6_line2.py`, are only in the scratchpad, not in `code/driver_x5`. They should be saved in the repo.
- DDAD is in the training data of five models according to DIMED: DepthVLM, Metric3D v2, DA3METRIC and both MetricAnything models. This matters for the DDAD share and for the driving pool.
- Small time mismatch: LINES_SPEC says it was written at 12:45 EST, but its commit `5037f68` is from 12:33. The commit is the earlier one, so this does not weaken 'before any number'.
- Not checked: I did not download or compare any weights. Ancestry rests on papers, model cards and code pages. The FoundationGeo-1.1 card holds only a licence line. The public training config lists sets that are not in the paper (ScanNet++, OptiGeo, PointOdyssey); that it belongs to version 1.1 is my guess.
- MetricAnything gives no training table. I read its data from the citations in its section 3.1, so the counts of 17 of 18 and 10 of 13 are approximate. DA3 says 14 sets but I could read only 13 names.
- Not done: the curves asked for in LINES_SPEC, the driver's power numbers (1.00, .98, .84, .71), and the truth-error part. I did not open the folders lines_A and lines_B.
- Everything here is exposed data, and my label tests were made after seeing results. They support the wording but confirm nothing about new places. All model pairs share models, so the pairs are not independent.
- No depth model was run, no repo file or git state was changed, and no locked or reserved data was opened. Locked ETH3D scenes were skipped by name before their results were read. I downloaded public paper pages, model cards and code readmes (about 12 MB in total) to the `web` folder inside my folder.
