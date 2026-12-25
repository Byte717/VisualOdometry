# X25, result: with fewer image tokens three verdicts (two of Table 5, one on whole photos) go to "not shown"; nothing turns round

2026-12-25, 00:44 EST. Rules `SPEC.md` (6c828ae, before any photo; note on the machines e136692). One run, controls first (`controls.out.txt`), judged once (`judge.out.txt`). [E] only: it can limit claims, not establish one. 2.79 GPU hours of 4, timing included.

## In one paragraph
Whole photos and cut photos each get the sentence **"the tokens change verdicts"**. Firm changes, from the most tokens a model allows to about 1,200: on whole photos MetricAnything over MoGe-2 plus the constant, without the camera (ahead, then not shown); on cut photos UniK3D-L over MoGe-2 without the camera (ahead, then not shown) and FoundationGeo-1.1 against MoGe-2 with the camera (behind, then not shown); without DIODE the list of changed words is another one, 5 on whole photos (4 with a shown change of the gain) and 4 on cut photos (3), named below. No verdict turns from ahead to behind or back, in any counting. What stays at both ends, on whole and on cut photos: MetricAnything ahead of plain MoGe-2 without the camera (at few tokens on whole photos not if DIODE, KITTI or DDAD is left out), the harm of the constant with the camera, and no model shown ahead of MoGe-2 when both get the camera. "Not shown" is not "equal".

## Controls: all hold, with DIODE
| | Asked | Found |
|---|---|---|
| T1, published errors come back on cut photos | middle at most .001, each set at most .005 | .0003 to .0006; largest set .0026 (DIODE, FoundationGeo-1.1) |
| T2, X22's lines come back on whole photos | the same | at most .0002; largest set .0003 |
| T3, the tokens are as asked, and matter | few against most moves the middle photo by more than .001 | .021 to .044 on whole photos; 1,200 and 1,800 for the MoGe-like models, 3,600 at the top (FoundationGeo-1.1 2,500), levels 0, 3 and 9 for the Uni models, in every line |
| T4, nothing lost | no line missing, at most 1% of a set lost | 90,975 lines, none missing, no photo lost |

T1 to T3 also hold for each of the ten halves alone, so on every machine (`controls_by_half.out.txt`).

## Verdicts, seven sets, places as in Table 5: gain in size error, %
| | Whole: most | few | change, points | Cut: most (published) | few | change, points |
|---|---|---|---|---|---|---|
| Constant, camera | −6.7 [−9.7, −4.0] | −6.8 [−9.8, −4.1] | −.1 [−1.0, .8] | −15.3 [−19.6, −11.7] | −15.5 [−20.0, −11.9] | −.3 [−1.4, .8] |
| MetricAnything | 14.9 [9.5, 20.2] | 7.5 [1.1, 13.5] | −7.5 [−10.7, −4.8] | 20.6 [14.6, 26.4] | 15.0 [8.4, 21.4] | −5.5 [−8.1, −3.4] |
| MetricAnything, over the constant | 7.7 [2.9, 12.4] | **2.0 [−3.9, 7.4]** | −5.7 [−8.6, −3.2] | 13.8 [8.4, 19.0] | 8.5 [2.4, 14.2] | −5.3 [−7.7, −3.1] |
| UniK3D-L | 9.5 [−.0, 18.1] | 8.9 [−.2, 16.9] | −.6 [−5.2, 3.9] | 11.9 [1.9, 20.8] | **7.7 [−1.6, 15.8]** | −4.2 [−8.5, −.1] |
| FoundationGeo-1.1 | 4.2 [−6.8, 13.7] | −1.3 [−13.1, 9.3] | −5.5 [−10.2, −1.1] | 11.3 [1.2, 20.1] | *6.6 [−4.1, 16.3]* | −4.7 [−8.4, −1.1] |
| UniDepthV2-L | −19.6 [−32.6, −8.1] | −24.2 [−38.4, −11.8] | −4.6 [−9.6, −.1] | −11.9 [−24.2, −.9] | −12.5 [−25.1, −1.2] | −.6 [−4.5, 3.1] |
| MetricAnything, camera | −12.1 [−18.6, −6.7] | −12.5 [−20.3, −5.8] | −.3 [−2.9, 1.6] | −12.0 [−19.7, −5.7] | −11.1 [−19.6, −4.0] | .9 [−1.5, 2.8] |
| UniK3D-L, camera | 8.2 [−5.2, 19.3] | 5.6 [−8.2, 16.5] | −2.7 [−6.3, .3] | −2.4 [−19.2, 11.0] | −1.7 [−18.2, 11.8] | .7 [−2.8, 4.0] |
| FoundationGeo-1.1, camera | −4.3 [−18.0, 6.9] | −.2 [−12.2, 9.9] | 4.1 [.7, 7.6] | −15.0 [−31.3, −2.4] | **−8.7 [−23.0, 2.8]** | 6.4 [2.3, 10.5] |
| UniDepthV2-L, camera | −28.1 [−45.7, −13.9] | −20.0 [−36.8, −6.1] | 8.1 [3.6, 12.7] | −33.9 [−54.1, −17.8] | −31.2 [−50.8, −15.2] | 2.7 [−2.2, 7.6] |

Bold: firm change. Italic: the word changes, not firm. Rows without a name for the rival are against MoGe-2 at the same end. The other verdicts over the constant (U+, K+) stand in `judge.out.txt`.

**The counts the rules ask for.**
- **Whole photos:** 3 of 17 words change, 2 of them with a shown change of the gain; with DIODE counted by its 6 scenes 4 and 3.
  - Not firm: UniK3D-L over the constant with the camera (14.0 [1.5, 24.4], then 11.6 [−.9, 21.6]; no change of the gain is shown), UniDepthV2-L over the constant with the camera (−20.1 [−37.1, −6.1], then −12.4 [−28.0, .7], change 7.7 [3.4, 12.1]; its start is on the border when DIODE is counted by scenes, as noted before the run), and, only with DIODE by scenes, UniDepthV2-L with the camera.
- **Cut photos:** 3 of 17 and 3; with DIODE by scenes 2 and 2. Not firm: FoundationGeo-1.1 over MoGe-2 without the camera, which with DIODE by scenes is "not shown" at both ends.
- **Six sets without DIODE** give another list.
  - Whole, 5 words: MetricAnything without the camera, over MoGe-2 (15.4 [9.0, 22.1], then 6.3 [−1.3, 13.9]) and over the constant, and with the camera over the constant (border); UniDepthV2-L without the camera (not shown, then behind) and with it (behind, then not shown).
  - Cut, 4 words: UniK3D-L without the camera (on the border already at most tokens), FoundationGeo-1.1 without and with the camera, UniDepthV2-L over the constant without the camera (not shown, then behind).

**With few tokens MetricAnything's lead over plain MoGe-2 on whole photos is thin.** It is no longer shown if DIODE is left out (6.3 [−1.3, 13.9]). Counted after the judging (`after_leave_one_out.out.txt`): the same holds for KITTI (4.5 [−2.2, 10.9]) and DDAD (5.5 [−2.0, 12.5]), not for the other four; at most tokens the lead stays with any one set left out. On cut photos it does not hang on DIODE (15.7 [7.9, 23.6] without it).

## What happens to the models themselves (description, no intervals)
| Mean size error, most, then few tokens | Whole, no camera | Whole, camera | Cut, no camera | Cut, camera |
|---|---|---|---|---|
| MoGe-2 | .132, .126 | .098, .100 | .141, .134 | .092, .093 |
| MetricAnything | .112, .116 | .110, .112 | .112, .114 | .103, .104 |
| UniK3D-L | .119, .114 | .090, .094 | .124, .124 | .094, .095 |
| FoundationGeo-1.1 | .127, .127 | .102, .100 | .125, .125 | .106, .101 |
| UniDepthV2-L | .158, .156 | .126, .119 | .158, .151 | .123, .122 |

- Without the camera MoGe-2's own size error is smaller with 1,200 tokens than with 3,600 on average over the sets; on whole photos this comes from KITTI, DIODE and HAMMER, on the other four it is larger (counted by the reviewer). So part of each shrinking lead is the rival getting better; MetricAnything itself gets a little worse. Nothing here says that few tokens are better in general: only size error is scored, not sharpness or shape.
- The constant without the camera still helps at few tokens: 5.6 [2.6, 8.8] on whole and 7.1 [4.3, 10.2] on cut photos (7.8 and 7.9 at most tokens).
- On DIODE the lens that its photos show moves the errors at few tokens by .002 to .010 and the gains by less than 2 points.

## Forecast against outcome
| Forecast before any run | Outcome |
|---|---|
| 3 of 17 words change on cut (1 to 6), 3 on whole photos (1 to 6) | 3 and 3 (2 and 4 with DIODE by scenes) |
| At least one shown change of the gain, 80% | yes |
| Constant with the camera stays behind: cut 90%, whole 75% | yes, both |
| MetricAnything stays ahead of plain MoGe-2 without the camera on both, 85% | yes, on seven sets; on six sets not on whole photos |
| None turns round, 85% | none |

## Checks
- **Blind recount** (`blind_recount/`): another agent's program, written from the SPEC alone before any result, with its own random numbers. `compare.py` sets the 102 verdict lines side by side: points differ by at most .05, interval ends by at most .67, the firm changes and both sentences are the same. One word differs, UniK3D-L without the camera on cut photos with six sets at most tokens (ahead in 7 of 20 seeds here, 6 of 20 there): named as a border case before the run.
- **Fresh reviewer:** recomputed the ten own size errors and two gains from the raw records, all as on this page; refuted no firm change; seven faults of wording and missing statements, all taken over.
- **Edge.** The change of UniK3D-L on cut photos, −4.2 [−8.5, −.1], is shown in all 20 seeds of the recount, but it ends close to 0.

## Limits
- Exposed photos; five of the 19 models of Table 5; both Depth Pro 2 were not run. The count of Table 5 was not redone.
- "Most" and "few" are the ends of what each model allows, not the same number for all; for the Uni models the level also sets the size of the picture they see. The constant was fitted at the most tokens on cut photos.
- With 34 verdicts a few words can change by chance; the marks "shown" and "steady" are there for this, and three firm changes are what is left.
- Places on DDAD are blocks of time as in Table 5. Its 50 scenes come from about 23 drives (X20, 0ad31a5, found after these rules), so its intervals may be too narrow. The reviewer counted with the 23 drives as places: all three firm changes stay shown. Draft 11 handles this for all tables together.
- The most tokens on whole photos are X22's records and on cut photos the published errors, not new runs; the control photos tie them to this run. DIODE has one frame, which stands for both; its errors at most tokens are the published ones in both.
- **Mixed machines.** The first halves of MoGe-2, MetricAnything and FoundationGeo-1.1 ran on ilab3 (RTX 4500 Ada), all else on idle lab desktops with an RTX 4060: frost (UniDepthV2-L, both halves), crayon (UniK3D-L, both), assembly (second halves of MoGe-2 and FoundationGeo-1.1), candle (second half of MetricAnything). T1 to T3 hold for each half (`controls_by_half.out.txt`); times in `RUN_LOG.md`.
