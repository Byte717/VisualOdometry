# K23, plateau autopsy: why does C1 stop improving?
Scored once, 2026-12-23 14:38 EST. Rules: `AMENDMENT_1.md` and `RULING_2.md`. Marks unchanged.

| Part | Mark | Value | 95% interval | Verdict |
|---|---|---:|---|---|
| **A** Memory gap | R ≤ .80 | **R = .405** | .363 to .458 | **Mark reached:** too few places *or* repeated photos. Opens K24 only |
| **B** Run noise | gain ≥ 8% | **1.3%** | .9 to 1.8% | **Miss** |
| **C** Floor | gain minus half of B's gain ≥ 5%, interval above 0 | **-17.6%** | -30.0 to -6.8% | **Miss.** By the rules this says nothing about a floor |
| **D** Readout | ≥ 5%, interval above 0 | **.34%** | .08 to .60% | **Miss:** "not shown". X3.3 is not opened |

**In short:** C1 is far better on photos it was trained on than on new places. Averaging the three runs hardly helps. Parts C and D do not explain the plateau.

## Question
C1 (MoGe-2 with retrained size, configuration b) stops improving after about 500 steps. Is the cause a lack of places (A), chance differences between runs (B), a floor in what a photo can tell (C), or the last step from features to size (D)?

## Data and protocol
- Runs b0, b1, b2 at step 1,700 (`last.pt`). Setting U: no camera data. No alignment to the truth in A and B. In C each side loses its family constant. In D slope and constant are refitted on training photos.
- e = ln(predicted / true depth), median per photo. Errors are mean absolute e. Photos equal in a site, sites equal in a family, families equal.
- Training photos: 2,221 for A, one per place, drawn in all three runs; 13,309 for D.
- Stop photos: 673 in 147 sites, five families, without the known leaks (A, B, D). 402 in 93 sites, PanoInfinigen and MetricScenes without the four landmarks (C).
- Intervals: 10,000 redraws of sites within each family.
- No gate site was used. The script drops their index lines and asserts that none is left (275 sites dropped).

## Numbers per family (report only)
**A.** C1's error, MoGe-2's error, and their ratio.

| Family | Training: C1 / MoGe-2 | Ratio | Stop: C1 / MoGe-2 | Ratio | R | Interval |
|---|---|---:|---|---:|---:|---|
| ARKitScenes | .027 / .079 | .34 | .072 / .075 | .96 | .36 | .29 to .45 |
| Argoverse 2 | .022 / .080 | .28 | .030 / .076 | .40 | .70 | .47 to 1.13 |
| Hypersim | .017 / .041 | .41 | .072 / .056 | **1.28** | .32 | .27 to .38 |
| MetricScenes | .072 / .296 | .24 | .183 / .305 | .60 | .41 | .33 to .51 |
| PanoInfinigen | .048 / .265 | .18 | .149 / .275 | .54 | .33 | .28 to .40 |
| Mean | .037 / .152 | | .101 / .157 | | .405 (geometric) | .363 to .458 |

**B, C, D.** Mean absolute e on stop photos.

| Family | B: single run | B: average of three | C: C1 | C: half ensemble | D: C1 refitted | D: with ridge |
|---|---:|---:|---:|---:|---:|---:|
| ARKitScenes | .0719 | .0706 | - | - | .0718 | .0717 |
| Argoverse 2 | .0304 | .0300 | - | - | .0304 | .0306 |
| Hypersim | .0719 | .0710 | - | - | .0719 | .0716 |
| MetricScenes | .1833 | .1814 | .1883 | .1995 | .1831 | .1824 |
| PanoInfinigen | .1490 | .1468 | .1485 | .1945 | .1488 | .1481 |
| **Mean** | **.1013** | **.1000** | **.1684** | **.1970** | **.1012** | **.1009** |

- C's two gains one by one: mixing with the ensemble -17.0% (-29.3 to -6.4%); B's gain on the same photos 1.1% (.7 to 1.7%).
- D's refit: slopes 1.0007, 1.0007, 1.0015; constants .001, -.001, -.005. Penalties 316, 316 and 100, close to "no correction". On left-out *training* places the ridge gained only .1 to 1.0%.
- The reviewer's question on D: the ridge (.1009) is .4% below raw C1 (.1013). D misses under the mark and under the reviewer's stricter reading.

## What it shows
- **A large gap between seen photos and new places.** Against MoGe-2 on the same photos, C1 keeps 28% of the error on training photos and 69% on stop photos (geometric means). Four of the five families have a clear gap. Argoverse 2 is open: only 10 clean stop sites, and its interval includes 1.
- **On clean Hypersim stop rooms C1 is worse than MoGe-2** (.072 against .056, 13 rooms), and on ARKitScenes it is hardly better (.072 against .075). No interval was planned for these single ratios.
- **The three runs make almost the same mistakes.** Averaging them cannot give much. All three start from the same MoGe-2 weights, so this says nothing about models from other starts.
- **An equal mix with the ensemble hurts C1 here,** mostly on PanoInfinigen (-31%), also on MetricScenes (-6%).

## What it does not show
- **A does not say that more places will help.** It cannot separate "too few places" from "the same photos too often": each training photo was drawn 9 to 27 times (MetricScenes video 1.6). K24 has to answer that.
- **C is no evidence for a floor.** The mix is judged at equal weights, and the ensemble is weaker than C1 on these photos: its mean error without constants must be at least .24 (PanoInfinigen) and .21 (MetricScenes), which follows from the table above. A weaker partner can hide a real signal.
- **D does not clear the frozen head.** The ridge learns from C1's errors on training places. These are about a third of the stop errors (.037 against .101), because C1 has already learned these photos. The amendment named this limit, and A shows it is strong here.
- Nothing about benchmarks. These are held-out places of the training families, and only photos that passed the MoGe-2 filter. All 13 Hypersim stop rooms share a scene volume with training rooms.
- The error on all stop sites was known before (`log.jsonl`, `WINNER.md`), leaks included. The four statistics were not.

## Checks before the score
- Self test repeated on the final file: must pass 20, 20, 19 of 20 and 10 of 10; must not pass 0 in all four.
- Predictions repeat the logged stop errors of step 1,700 within .0003. Frozen ln S repeats the training values within .002.
- Frozen MoGe-2 repeats the stored error on all 402 crops. All four ensemble members cover 100% of the known pixels, no failures.
- After the score I recomputed the four statistics from the family values: same numbers.

## Deviations and choices
- No deviation from the marks. One look. The script is the reviewed and committed one, md5 9cda56749562cf12fcd4296d008f5aac.
- `RULING_2.md` (before the score): the photo match is only printed. It was needed: one correct crop has r = .9886 and would have stopped the job.
- **The reviewer's extra condition for D was not added,** because marks are fixed and there was no ruling. How D would be read was written in `NOTES.md` at 14:18, before the score. As D misses, it changes nothing.
- Open points of the text and the readings chosen are in `NOTES.md`, all written before the score.
- GPU time: 29 minutes (19 + 9), plus two short pilots. The plan said 24.

## Files
- Here: `NOTES.md`, `result.json`, `k23_photos.json`.
- Cluster, `results/x3/K23`: `score.json`, `preds.jsonl` (ln S per photo of MoGe-2 and the three runs), `tokens_b0..b2.npy`, `ens/` (ensemble per photo), `run/` (logs of self test, check, coverage, score). Job logs: `slurm/x3_k23_2101697.log`, `slurm/x3_k23_2101699.log`.

## The lead's check (14:42 EST, after the score)
Counted again from `preds.jsonl`, `tokens_b*.npy` and `ens/` with separate code (`results/x3/K23/recount.py`, `recount.txt`): R .405; B 1.3%; C -17.6% (mix -17.0%, B on the same photos 1.1%); D .36% with other folds (.34% in the score). No training place among the 147 stop sites. Same verdicts.

**Later note (D79):** UniDepthV2 returns a map one pixel wide for some photo sizes. In part C this hits 2 of 402 photos (`ms_104/000016`, `ms_104/000036`, 765 x 1024). Without them the statistic is -17.5% instead of -17.6%. Parts A, B and D do not use UniDepthV2.
