# X22, result: on whole photos the controls of Table 5 give the same answers on average, but two of them hang on HAMMER, and what changed is almost all KITTI

2026-12-24, 22:30 EST. Rules `SPEC.md` (03b762c, before any photo). One run, read once (`judge.out.txt`). [E] only: it can limit claims, not establish one. 1.84 GPU hours of 4. "Whole" = the photo as the benchmark stores it; NYUv2 and most of DDAD are stored as crops already. DIODE was not run: the loader changes nothing there, its published errors stand.

## Controls: all hold
C1: on 179 cut photos the published errors come back, middle difference .0002 to .0005 per model and camera. C2: X17's whole photos of KITTI repeated exactly. C3: a focal length 1.10 times too long moves the depth farther by .055 to .080. C4: no photo lost, none missing.

## Verdicts by the rules
| | Cut (published) | Whole | Six sets really run | Change, points | Verdict |
|---|---|---|---|---|---|
| 1. Constant, true camera | −15.3 [−19.6, −11.7] | −6.7 [−9.7, −4.0] | −6.4 [−9.9, −3.4] | 8.5 [6.7, 10.8] | harm holds |
| 2. MetricAnything over MoGe-2 | 20.6 [14.6, 26.4] | 14.9 [9.5, 20.2] | 15.4 [9.0, 22.1] | −5.6 [−6.9, −4.4] | ahead |
| MetricAnything over MoGe-2 + constant | 13.8 [8.4, 19.0] | 7.7 [2.9, 12.4] | 9.2 [3.3, 15.0] | −6.0 [−7.6, −4.5] | ahead |
| UniK3D-L over MoGe-2 | 11.9 [1.9, 20.8] | 9.5 [−.0, 18.1] | 8.6 [−2.7, 18.7] | −2.3 [−5.0, .2] | not shown, and no change shown |
| UniK3D-L over MoGe-2 + constant | 4.3 [−6.2, 13.6] | 1.9 [−8.6, 10.8] | 1.8 [−10.4, 12.0] | −2.4 [−5.6, .5] | not shown |
| FoundationGeo-1.1 over MoGe-2 | 11.3 [1.2, 20.1] | 4.2 [−6.8, 13.7] | 7.5 [−5.2, 18.1] | −7.1 [−9.6, −4.8] | not shown; the feeding changes it |
| FoundationGeo-1.1 over MoGe-2 + constant | 3.7 [−8.0, 13.5] | −3.9 [−16.6, 6.8] | .7 [−14.0, 12.5] | −7.6 [−10.4, −5.0] | not shown |
| UniDepthV2-L over MoGe-2 | −11.9 [−24.2, −.9] | −19.6 [−32.6, −8.1] | −10.6 [−23.6, 1.2] | −7.7 [−10.5, −4.9] | behind; rests on DIODE, not run again |
| UniDepthV2-L over MoGe-2 + constant | −21.5 [−34.8, −10.0] | −29.6 [−44.2, −17.4] | −18.7 [−32.9, −6.8] | −8.2 [−11.4, −5.0] | behind |
| 3. True camera, shown ahead of MoGe-2 | none | none | none | | none shown ahead |

Without DDAD and iBims-1 verdicts 1 and 3 stay the same. Single sets for verdict 1, whole photos: KITTI **helps** 38.1 [34.0, 42.4]; NYUv2 −10.8 [−19.6, −2.4], DDAD −20.0 [−27.8, −12.7], HAMMER −20.5 [−48.4, −12.5] hurt; ETH3D and iBims-1 open.

## What the averages hang on (counted after the verdicts, `after.out.txt`)
- **The harm hangs on HAMMER**, seven places: without it −1.9 [−5.4, 1.7], not shown (cut photos: −13.4 [−17.7, −9.3]).
- **The change is KITTI.** Without KITTI the harm is −13.9 cut and −13.3 whole, change .5 [−.3, 1.4]; FoundationGeo's change is .6 [−1.6, 3.0], MetricAnything's −1.3 [−2.8, .2].
- **Who moved: mostly MoGe-2.** On KITTI its own error falls from .199 to .143 without the camera and rises from .036 to .088 with it. MetricAnything's own error over seven sets is .112 both ways.
- **"None ahead with the true camera" hangs on HAMMER too:** without it UniK3D-L is ahead on whole photos, 17.7 [11.0, 23.8] (cut: .8 [−7.4, 8.3]).
- **MetricAnything over MoGe-2 plus the constant hangs on DDAD**, one of its training sets: without it 1.5 [−4.5, 7.0]; without KITTI 5.0 [−.1, 9.9]. Over plain MoGe-2 it stays ahead without any one set.
- **That the leads of FoundationGeo-1.1 and UniK3D-L are not shown without the camera hangs on ETH3D,** ten places: without it both are ahead on whole photos, 12.6 [3.2, 20.9] and 17.1 [7.2, 26.2]; UniK3D-L also without NYUv2, DDAD or HAMMER. MetricAnything is ahead without any one set. [Added after the last reader of draft 10; it stood in `after.out.txt` from the start and was missed here.]
- **UniK3D-L sits on the border:** the lower end is above 0 for 18 of 20 other seeds. The frozen verdict stands.
- **That the constant was fitted on cut photos is not the reason:** constants fitted on whole photos of the other sets, without the camera, are larger (.051 to .071; for KITTI the same, .041), do more harm with it (−17.6 [−22.7, −13.0]) and still help without it (5.3 [1.3, 9.5]). [Corrected after the readers of draft 10: this line said that the size of the constant is not the reason. It is part of it: the harm grows from −1.7 at .02 to −14.6 at .06, `shared_after.out.txt`.]
- **NYUv2 moves although 95% of the photo is left:** the loader turns it by about 1.6 degrees and enlarges it by about 1.05. All five models put the stored photo nearer, by .018 to .033 without the camera. That turns the constant's effect there from −8.2 to +11.4 [5.0, 17.2]; on DDAD it goes from −.7 to −10.8 [−13.9, −7.7]. The equal averages (7.9 and 7.8) hide this.
- For the 179 photos the whole photo misses the published errors by .018 to .040 (middle photo); the cut one is nearer in 96 to 99% of cases.

## Second reading: the shared error on whole photos (`SHARED_RULES.md` committed before counting, `shared.out.txt`)
With unknown camera the place part of the two lines is shown on whole photos on **the same five benchmarks** as on cut ones: NYUv2 .76 [.66, .84], KITTI .49 [.34, .71], iBims-1 .65 [.47, .73], DDAD .46 [.26, .61], HAMMER .78 [.19, .94] (all 7^7 draws: [.12, .94], as Table 4 counts it); ETH3D is open in both ways. On no set is a change of the place part shown. **c itself does change** (counted later, `shared_after.out.txt`; a reader's count agrees): on NYUv2 from .40 [.24, .52] to .20 [.03, .35], change −.19 [−.25, −.13]; with the true camera on KITTI from −.28 [−.56, .01] to .78 [.73, .83]. The cut column gives Table 4 back. Averages: the four models of Table 1 gain 11.2 [3.9, 17.5] over MetricAnything (cut 11.5 [4.7, 17.5]), all five run 13.4 [8.2, 18.2] (cut 12.4 [7.4, 16.9]). Forecast: at least four of five (70%): yes, five. The measured depth is the same in both ways, so a wrong truth would look the same here.

## Wording
"The cut" as the cause only for MoGe-2 on KITTI (X17). For all else "the feeding": pixel count and tokens per pixel change too, and for UniDepthV2-L on KITTI a smaller picture alone moves the error by .038. Not "less than half the harm": the ratio is .44, but it is KITTI. The count of Table 5 (five of 18, two, none) was not redone: 14 of the 18 runs were not run.

## Forecast against result
Harm holds (55%): yes. MetricAnything ahead (65%): yes. UniK3D-L ahead (40%) and FoundationGeo-1.1 ahead (30%): not shown. UniDepthV2-L behind (80%): yes. None ahead with the camera (75%): yes.

## Checks
Three fresh agents before the run (15 points, all taken over). After it a blind recount with its own program: all 58 values agree to rounding, the ends of intervals within .6 points. An attack on the conclusions: 18 points; one planned sentence broken (UniDepthV2-L "stays behind" without the note on DIODE), eleven limited, six survive; all taken over above. An independent audit by another session (X24) follows.

## Files
`results/x22/records.jsonl.gz` (one line per photo, frame, camera; checksums in `SHA256.txt`), `results/x22/log.txt`, `code/x22/`, `controls_1.out.txt`, `judge.out.txt`, `after.out.txt`, `shared.out.txt`, `shared_after.out.txt`.
