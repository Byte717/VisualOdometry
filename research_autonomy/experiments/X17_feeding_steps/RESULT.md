# X17: which step of the feeding makes MoGe-2 differ on KITTI (2026-12-24)

**Answer.** Mostly the cut, without and with the camera. The verdicts follow the rules in `SPEC.md`, committed before any photo was run (30a7da5). [E]: exposed photos, one model, one benchmark.

| Drives equal, 40 photos, 28 drives | Camera unknown | True camera |
|---|---:|---:|
| Mean signed error, old feeding (whole photo) | −.097 | −.079 |
| Mean signed error, published feeding (cut photo) | −.179 | +.005 |
| Difference to explain | −.082 [−.098, −.065] | +.083 [.072, .094] |
| Effect of cutting to the middle 2:1 part, same number of tokens | −.071 [−.082, −.060] | +.083 [.074, .093] |
| Its share of the difference | .87 [.75, 1.03] | 1.00 [.90, 1.11] |
| **Verdict 1** | **mostly the cut** | **mostly the cut** |
| Of the cut: which points are scored / what the model sees | +.003 / −.079 | +.002 / +.081 |

**Verdict 2: the cut turns the sign of the constant's gain with the true camera, through what the model sees.** Whole photo +38.4% [30.7, 45.1], scored in the window of the cut only +40.0% [32.1, 46.9], cut photo −50.2% [−88.1, −20.6].

**Gates.** All hold. Same photos: 40 of 40, pixel for pixel. Old runs given back to within .0000 (middle photo; largest .0001), published run to within .0005 without and .0003 with the camera (largest .0077 and .0009). So the published run with the camera was fed with the cut photos too. Control: a focal length 1.10 times too long moves depth farther by .074 on the whole and .089 on the cut photo (expected .07 to .08, allowed .04 to .11).

**The other steps** (chain from the old to the published feeding, camera unknown / true camera):

| Step | Unknown | True |
|---|---:|---:|
| Score rule | +.003 [−.005, .014] | +.003 [−.004, .012] |
| Size of the input | −.003 [−.005, −.001] | +.001 [.000, .002] |
| 3,600 instead of 1,800 tokens | −.028 [−.033, −.023] | −.012 [−.016, −.008] |
| Which points are scored | +.003 [.001, .005] | +.002 [−.000, .005] |
| What is seen, with more tokens per pixel | −.073 [−.086, −.060] | +.090 [.080, .101] |
| Turn | +.016 [.011, .021] | −.002 [−.005, .002] |

**Description only, no verdict.**
- The cut photo gets 1.66 times as many tokens per pixel at the same number of tokens. At equal tokens per pixel the cut moves the error by −.053 [−.066, −.040] and +.091 [.081, .102].
- Without the camera MoGe-2 takes the lens of the cut photo for wider than it is: middle photo 66.5 degrees assumed, 54.9 true, too wide on 39 of 40 (whole photo 84.4 and 81.4, 27 of 40).
- With the camera (`after.out.txt`, found by the skeptic after the result, counted again with a second program): MoGe-2 adds one fixed number of metres to every point of a photo, on average +.37 m on the whole and +2.09 m on the cut photo. So the cut moves near points most, on the same pixels +.179 [.162, .195] under 8 m and −.009 [−.022, .004] beyond 30 m. Without the camera near and far points move alike (−.074 to −.061).
- The constant's harm on the cut photo comes from points nearer than 12 m, about half of all (it helps 0 of 40 photos under 8 m, 36 of 40 beyond 30 m). Mean size of the error: .089 to .055 on the whole, .036 to .055 on the cut photo.
- MoGe-2 with the camera is not "right" on the cut photo: near points are too far (+.106 under 8 m), far ones too near (−.118 beyond 30 m).
- The strip S36 (as wide as the cut photo, only the middle 60% of the height) settles nothing. In the output its line against C36 is not on the same pixels. On the same pixels, W36 / C36 / S36: −.114 / −.189 / −.246 without, −.086 / −.031 / −.078 with the camera. With the camera its mean is near that of the whole photo (+.008 [−.005, .023] apart), without it it lies farthest from it (−.132 [−.152, −.110]). It also gets more tokens per pixel than either.

**What this does not show.** Whether the missing sides, the shape of the photo or its larger size inside the model does it. Whether other models or other benchmarks behave alike.

**Forecast, written before.** "Mostly the cut": 80% without, 90% with the camera; the sign turned: 80%; what is seen larger than what is scored: 75%. All four came true.

**Cost.** 25 s of a GPU for the test with a made-up picture, 162 s for the photos, by the clock of the queue (the log of the first program shows 21 s): 3.1 minutes. One run, no repeat. Nothing downloaded.

**Files.** `judge.out.txt`; `results/x17/records.jsonl` (960 lines), `log.txt`; points of every map on the cluster, `results/x17/points` (249 MB).

**Checks.** A fresh agent wrote its own program from `SPEC.md` and the raw points before it saw any number: 218 printed numbers compared, every value the same, only interval ends differ by the noise of the redraws. A second fresh agent tried to break the result: 40 of 40 photos and 28 of 28 drives move in the stated directions; leaving out one drive keeps the share at .82 to .89 and .98 to 1.04; a mean over points instead of the median gives −.069 and +.080. It found the first wording of the lead too strong in several places (the split did not add up as written; no limit by distance; percentages without the errors behind them); the paper uses its wording. 31 of the 40 photos are from one day; the intervals cover the choice of drives only.

**Slip found on the way.** `reports/weights.csv` listed storage names under "sha256"; corrected (`reports/FINAL_REPORT_CORRECTIONS.md`, point 5).
