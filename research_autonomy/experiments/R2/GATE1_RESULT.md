# R2 Gate 1 result: PASS on three fresh families
Scored once, 2026-12-23. Protocol: raw metric depth, no intrinsics given, MoGe evaluation geometry. |e| = |ln(pred/truth)|, median per image, averaged per site, then over sites, then equally over families. Site bootstrap, 2,000 draws. No failed images. Panel, hashes and side analyses were fixed first (`PANEL.md`, `ebe7df5`).

| Family | Images / sites | MetricAnything | Ensemble | Gain, % |
|---|---|---:|---:|---:|
| ZEDD | 46 / 46 | .291 | .251 | 13.6 [-2.3, 27.3] |
| RELLIS-3D | 200 / 20 blocks, one campus | .171 | .136 | 20.5 [9.8, 32.6] |
| FIORD | 92 / 4, one campus | .127 | .105 | 17.7 [-13.5, 51.9] |
| **All** | 338 / 70 | **.196** | **.164** | **16.5 [5.2, 27.6]** |

**Rule:** gain of at least 8%, interval above 0, no family more than 5% worse. **PASS.**
**Not a camera swap:** MetricAnything rerun with UniK3D's focal is 19.4% worse [-32.4, -7.5].
**Deployable forms:** MetricAnything geometry times the ensemble's scalar, 20.0% [9.1, 30.8]; consensus focal and size, 14.7% [3.0, 26.3]. Raw AbsRel is in `gate1.json`.

**Side analyses (fixed in advance).** The gain stays between 14.8 and 19.3% in all seven. Without RELLIS-3D the interval touches zero: 14.8% [-0.7, 29.3].

## Limits
- The comparator was the best single model on *earlier* data. On these images UniK3D was better (.178), and the ensemble's gain over it is 8.1% [-8.2, 21.1], not established. No single model wins twice: UniDepthV2 is best on ZEDD, FoundationGeo on RELLIS-3D, MoGe-2 on FIORD. Choosing the best one per family in hindsight gives .154, better than the ensemble. *(Post hoc.)*
- Three families, two of them one campus each. "Not listed in training" is not "unseen".
- Errors are large. On ZEDD the ensemble is still off by about 25%.
- Averaging models is a known technique. This is a replication on fresh data, not a method.

## Unexpected: the true focal length makes the ensemble worse (post hoc)
| Family | view angle, true / predicted by the four members | ensemble signed error, no focal | with true focal | change in \|e\| |
|---|---|---:|---:|---:|
| ZEDD | 38 / 52 to 61 | -.16 | +.12 | 18% better [-14, 42] |
| RELLIS-3D | 38 / 33 to 57 | +.13 | +.34 | **152% worse [130, 181]** |
| FIORD | 70 / 68 to 70 | -.06 | -.06 | 23% better [8, 27] |
| All | | | | **28% worse [11, 49]** |

- On the two narrow-lens families most models guess too wide a view, which pulls depth nearer, and too large a size, which pushes it farther. The errors partly cancel. Correct only the focal and the size error is exposed.
- With true focal all five models are too far on both narrow-lens families (+.09 to +.48).
- Not a calibration slip as far as we can tell: lidar points land on trees at both image edges, and one model (UniDepthV2) predicts nearly the true angle.
- This contradicts what the exposed sets showed (true focal helps by 17 to 25%). It undercuts the one surviving round 3 idea, distillation from teachers that see the true focal (`../R3_explore/RESULTS.md`): on RELLIS-3D those teachers would be worse than the no-focal ones.
- **Hypothesis for a new registered test:** size predictions are too large under narrow lenses because training images are mostly wide. It needs narrow-lens data that is not these two sets, or controlled crops of wide images.

These three families are now **spent**: exposed for every later round.

## Corrected wording on true focal (appended 2026-12-23, after the driver's review)
The heading above overstates it. The 28% average loss comes from **RELLIS-3D alone**: one campus, one camera. ZEDD (+18%, interval crosses 0) and FIORD (+23%) go the other way. Supported wording: **true focal can hurt badly on some data; it does not reverse the exposed-set result.** With true focal given, depth error and size error are the same measurement, so "size too large" is a restatement and not a second finding. Models whose scale head never sees the focal are off most on RELLIS-3D (+.46 to +.48), the ray-conditioned ones less (+.17, +.23).
