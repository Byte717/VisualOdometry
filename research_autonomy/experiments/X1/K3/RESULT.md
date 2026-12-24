# K3 (X1.9): is the shared error a DINO error? And K4 (X1.10): can a memory of measured patches tell size?
**K3: NOT READ.** The DINOv2 control's errors spread by .246 within families. Amendment 1 allows .20. So there is no PASS and no KILL, X1.9 is parked without a prototype, and "use another encoder" ideas are **not** closed.

**K4: KILL, for both trunks.** Size from the measured patches spreads 2.0 times as much as the ensemble's. The limit is 1.5.

Scored once, 2026-12-23 13:50 EST. No mark, setting or line of code was changed.

## Question
- **K3:** the models and the ensemble are wrong about size on the same photos. Is it because they all start from DINO? If so, the same small head on a trunk from outside that family should share less of the ensemble's error.
- **K4:** look up each patch of a photo among patches with measured metres. Does the vote give the photo's size?

## Data and protocol
- **Training:** 16,455 views (2,280 sites, role `train`) of seven families, true metres. Another 1,129 views (165 sites, role `stop`) choose the step. The 274 gate sites are left out.
- **Scored:** the exposed dev half of the Block B panel, 330 photos, 198 sites, ten families. All 330 are used, no failure. The judge half stayed closed.
- One RGB photo, no camera given, raw metres, no alignment. e = ln(predicted / true depth), median per photo.
- Sites equal within a family, families equal, 2,000 site draws, 95% intervals.
- MoGe-2 repeated the stored training errors: median difference .00000, 99% under .0018, largest .013.

## K3: numbers
"Within family" = after the family mean is removed. The ensemble's own spread is .163 [.120, .186].

| Head on frozen features | Spread | Correlation with the ensemble's error | Share of the ensemble's error | Mean absolute error |
|---|---:|---:|---:|---:|
| **DINOv2, 518 px (control)** | **.246 [.211, .258]** | .489 [.281, .595] | .76 [.47, .94] | .252 |
| DINOv2, 378 px (control for SigLIP 2) | .247 [.210, .264] | .477 [.263, .595] | .74 [.43, 1.00] | .237 |
| DINOv2, 224 px (control for V-JEPA 2) | .258 [.223, .272] | .458 [.283, .551] | .76 [.51, .98] | .258 |
| SigLIP 2 | .240 [.210, .259] | .311 [.182, .418] | .46 [.25, .78] | .246 |
| V-JEPA 2 | .299 [.258, .316] | .362 [.211, .465] | .73 [.42, 1.14] | .285 |
| MoGe-2 features (positive control) | .195 [.163, .211] | .593 [.424, .695] | .71 [.55, .86] | .190 |

| Trunk against control | Fall of correlation | Spread ratio | Fall of share | Mark, had the test been read |
|---|---:|---:|---:|---|
| SigLIP 2, DINOv2 518 px | .178 [-.012, .298] | .97 [.87, 1.15] | .29 [-.11, .49] | inconclusive |
| SigLIP 2, DINOv2 378 px | .167 [-.018, .275] | .97 [.86, 1.14] | .28 [-.09, .47] | inconclusive |
| V-JEPA 2, DINOv2 518 px | .127 [-.082, .276] | 1.21 [1.09, 1.39] | .03 [-.53, .32] | inconclusive |
| V-JEPA 2, DINOv2 224 px | .097 [-.090, .238] | 1.16 [1.03, 1.32] | .03 [-.47, .36] | inconclusive |

### Verdict against each mark
| Mark | Needed | Result |
|---|---|---|
| Can it be read: control's spread | <= .20 | **.246, lower end .211: fails, NOT READ** |
| Can it be read: MoGe-2 head's share | lower end above 0 | .55: met |
| PASS | fall >= .15, interval above 0, spread <= 1.15 x, against both controls | does not apply. SigLIP 2 has the fall and the spread, but its interval includes 0. V-JEPA 2 has none of the three |
| KILL | (fall < .05 or spread > 1.3 x) and upper end of the fall of share < .20 | does not apply; not met by any pair |

## K4: numbers
Errors on covered photos, around their overall mean (not within families), as in Block B.

| | DINOv2 | SigLIP 2 | Limit |
|---|---:|---:|---|
| Covered photos | 97.8% [95.6, 99.6] (324) | 95.8% [93.6, 97.6] (314) | >= 50% |
| **Spread, times the ensemble's** | **2.02 [1.59, 2.65]** | **2.03 [1.67, 2.64]** | <= 1.5 |
| Correlation with the ensemble's error | **.365 [.199, .494]** | .165 [-.004, .302] | <= .30 |
| Control: shuffled labels, spread | 2.96 [2.48, 3.76] | 3.18 [2.59, 4.08] | source must be smaller |
| Control: whole-photo lookup, spread | 3.02 [2.50, 3.98] | 3.38 [2.68, 4.52] | source must be smaller |
| Spread in ln metres, source / ensemble | .388 / .192 | .391 / .192 | |
| Mean error of the source | -.19 | -.18 | |

### Verdict against each mark
| Mark | DINOv2 | SigLIP 2 |
|---|---|---|
| Spread <= 1.5 | **fails** | **fails** |
| Correlation <= .30 | **fails** | met |
| Coverage >= 50% | met | met |
| Better than both controls | met | met |
| **Verdict** | **KILL** | **KILL** |

For both trunks the whole interval of the spread lies above 1.5. X1.10 is closed in this form.

## Checks
- An independent reviewer checked the finished code, Amendment 1 included, before the run. Its sha1 was compared again just before scoring: `0a7d66d7f85e645c046e45a4d5918ade78a4ad69`. The self test was run again and passed.
- I recomputed all point values from the per-photo file with separate plain code. Largest difference from the score files: .00005 (rounding).
- No value lies within .00005 of a mark.

## Deviations
- None from the specification or from NOTES.md. K4 took two looks (two trunks), both listed above. K3 took one look with two trunks.
- The iLab login ran out from about 12:26 to 13:50. The job did not stop: it ended at 13:09 with exit 0. Scoring waited for the login.
- NOTES.md expected 8 GB of features. It is 14 GB.

## What this shows
- **K3 gives no answer.** The heads are too noisy on these ten families to say whether the shared error comes from DINO. On the training families' stop sites the control's mean absolute error is .176. On the dev half it is .252.
- The test can see sharing: the MoGe-2 head shares .71 of the ensemble's error.
- **SigLIP 2 is not support for X1.9.** Its lower correlation (.31 against .49) could be chance: the interval of the fall includes 0 against both controls. Under the amendment it counts as no support.
- **K4: patches carry some size, but far too little.** The vote beats shuffled labels and whole-photo lookup, yet it is twice as uncertain as the ensemble it should correct.

## What this does not show
- It does not show that the shared error lies in the photos, the labels or the training sets. Only a KILL of both trunks would have said that.
- It says nothing about trunks that are fine-tuned, or trained on more data. Here all trunks are frozen and the heads are small.
- K4's error includes the ensemble's focal-length error, because the specification measures a cell with the ensemble's own focal. How much that adds was not measured.
- K4 tested one memory (seven training families) and one voting rule. A memory with other content was not tested.
- The dev half is exposed data. Families count equally, and FIORD has 2 sites and HAMMER 4. Site draws lose spread in such small families, so the values lie near the upper end of their spread intervals.
- The builder's power table assumed an ensemble spread of .12. It is .163, so the table's chances do not apply exactly.

## Files
- `result.json` here: both score files, complete, with the numbers per family and per seed.
- On the cluster, `results/x1/K3/full/`: `per_image.jsonl` (330 rows), `k3.json`, `k4.json`, `*_pred.npz`, `*_look.npz`, `*_fit.json`, `k3_records.py` (the recomputation).
- Features (14 GB) are on ilab1's node disk, `x1/K3/full`. They can be deleted when no other test needs them.
