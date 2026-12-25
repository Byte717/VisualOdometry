# PA1, result: KILL. Only 31 of 43 kills (72%) could see the effect they were built to detect, under the 80% mark

2026-12-24, about 21:20 EST. Rules: `RULES.md`, committed as 938f499 before any test was classified. Approved by the team lead, delegated by the owner (D146).
- **Inputs:** CPU reading of the archive only. No model, GPU or download.
- **Agents:** five (four extraction batches, one blind recount), about 12.5 minutes of wall time in parallel.
- **Classes:** assigned by `classify.py` from the extracted numbers, not by hand.

## Verdict

**KILL (registered mark: informative kills under 80%).** Of the 43 tests the archive calls killed or failed, 31 have a 95% interval wholly on the failing side of their own bar. That is 72.1%.

The verdict does not hang on the judgement calls:
- without the four gate stops (R4 Block B and K44): 28 of 39, 71.8%;
- counting R2.D as unreadable, as the blind recount did: 30 of 43, 69.8%.

The intervals were taken as printed, and the archive itself says several R3 intervals are too narrow (capacity/RESULT.md:52; same-camera/RESULT.md:44). So 72% is if anything too high.

**So the paper may not present its kills as 43 negative results.** 12 of them show only that the effect was not seen, not that it is absent.

## Counts

| Class | All 43 | Without gate stops (39) |
|---|---|---|
| Informative | 31 | 28 |
| of which proxy-limited (the archive says the proxy was weaker than the idea) | 17 | 17 |
| Informative and not proxy-limited | 14 (32.6%) | 11 (28.2%) |
| Borderline (the interval contains the bar) | 8 | 7 |
| of which proxy-limited | 3 | 3 |
| Unreadable (no interval) | 4 | 4 |
| Inconsistent | 0 | 0 |

**Not kills, outside the denominator** (the lead's condition 1, plus one column of my own):
- stopped, not finished (D92): K11, K18;
- NOT READ or not valid: K3, K22, K1;
- explanation only: K53, K1b (Q2, Q3, X1.7);
- closed on paper or never scored: K10a, K10c, K10d, K11b, K13c, K16, K26, K38, K39, K43, K46.

Passes, "between", "not shown", OPEN, described and "number only" were left out, as were R2's Gate 2 ("not passed as a general claim") and E76 (undecided, D141).

## Checks

- **Positive control:** three made-up tests planted among one batch's units, built to be informative, borderline and unreadable. All three came out right (3 of 3).
  - Blindness was partial. The planted files sat in a scratch folder outside the archive, so a careful agent could have noticed their paths. The agent was not told.
- **Blind recount:** a fresh agent re-extracted all 43 from the rules and the unit list alone, without seeing the table. It agrees on 42 of 43 classes.
- **The one difference, R2.D:**
  - Block D's rules set a comparison, "any later method must beat this", but no number. The main extraction read "beat MoGe-2" as a bar of 0, which makes it informative, at −40.1% [−58.1, −22.6]. The recount left the bar empty, which makes it unreadable.
  - I settled it as informative, because "beat" means a gain above 0 and the whole interval is far below it. The verdict is a KILL either way.

## Reopen list: the 12 kills that cannot see their own bar

This is input for the lead to rank, not a plan. Retests and costs are quoted from the archive where it gave them.

| Test | Idea | Why its kill cannot see its bar | Cheapest fair retest; cost |
|---|---|---|---|
| R4.C1 | C1, a MAGE-style scale branch retrained on 7 families | Over MoGe-2 plus the constant: 3.8% [−1.3, 8.4] and 3.3% [−2.0, 8.1]; the bar is "interval above 0". Proxy flags: batch 96 instead of 192 and 1,200 tokens instead of 3,150 to 3,600 (R4_final/PROTOCOL.md:51); "training had not clearly finished" (C1/WINNER.md:11). | Score the three trained seeds on more independent sites. The 7 sets took 1.00 GPU h; more sites scale that up. A recipe-fair retrain is about 23 GPU h a run (FINAL_REPORT.md:669). |
| K44 | Did C1 learn to undo the lens part? (the gate for X5.2) | b_lens .40 [−.16, .73]; GO needed the interval above 0. | Run X5.2 seed 0 to the first look at the home places: about 2.2 GPU h, 4.2 at most (X5/K44/AMENDMENT_1.md:40). |
| R3.cam1A | camera-1, test A: average the focal over photos of the same camera (oracle) | 4.8% [−0.6, 9.6] against a 5% bar. The archive says the intervals are too narrow; ETH3D has 2 + 2 judge scenes. | Largely answered since by K53: the pooled lens, really run, gives 7.0% [2.3, 11.5] (X10/K53). For A itself: CPU arithmetic, or an arm like K53's at about .2 GPU h. |
| R3.d11 | driver-11: regularised focal solve (MetricAnything) | −0.1% [−7.8, 5.0] against 5%. Flags: "a stand-in consensus focal" (observability/RESULT.md:35); "Not a dead mechanism ... the consensus focal is the weak part" (CHECK.md:17). | Inference only, one 24 GB GPU, on more scenes including KITTI, then the checker's offline re-solve with the prior weight frozen first (R3_ideas_driver.md:104). |
| R3.d15 | driver-15: shift the log depth slightly nearer (AbsRel-optimal) | 0.5% [−1.9, 3.4] against 1.5%. Flags: sparse truth samples on low-resolution maps; "leave one set out" over only 4 families (per-pixel-size/RESULT.md:42, PLAN.md:16). | Factor-1 readout on full-resolution maps of the seven benchmarks: member inference, one 24 GB GPU. |
| R3.sweep.4 | driver-12: weight members by their own stability | Rank correlation .13 [.02, .22] against .20, and gain −18% [−43.4, 10.2] against 4%. Both intervals contain their bars. | Score the fixed rule on new independent scenes; inference only. The whole six-idea sweep used 3.09 GPU h. |
| K7 | X1.15: lens blur gives scale (with aperture and focal known) | Spread .252 [.149, .328] against a .20 limit. | The unchanged script on the other 23 ZEDD scenes: about 2 CPU minutes, plus about 23 public photos (about 33 MB). This opens ZEDD's closed judge half, which needs your ruling and a download yes. |
| K13 | A stop sign of regulated size as a size label | Spread .136 [.09, .18] against .12. A retest can only move it to inconclusive, because the PASS mark is missed either way (K13/RESULT.md:21). | The frozen script on the back-only signs not drawn (about doubling 71 signs): about .1 GPU h and about 300 MB, stop at 500 MB (K13/AMENDMENT_1.md:38). |
| R3.ws3 | weak-supervision-3: near-range calibration curve | The rule that fired (onset ratio above 2) has no interval, and "the onset distance is not identified" (deshrink/CHECK.md:13). The checker's added score, −5.8% [−20.8, 5.1], has no registered bar. | Freeze one shared onset and a transfer bar, then score once on a near-range family not used before. Inference on one 24 GB GPU (ideas_agents.json:219). |
| R3.tt1 | test-time-1: read the focal from the shift crossing | Focal error .049 and .047 against a .04 limit, no interval. Flags: the prior on ln f was not implemented; dev half only (shift-crossing/RESULT.md:54, CHECK.md:36). | Put a scene-bootstrap interval on dev, then score the frozen method once on the 24 unused judge scenes. A small CPU script on stored maps. |
| X11.speed | Multilevel training by coupled weight groups: speed | The target was not reached within the budget, so there is no interval. Flags: one small net and one level of leaders (X11/RESULT.md:40); groups held at batch 512 while rivals tuned theirs (SPEC.md:307). | The archive's next step is a stop-or-go test of real levels, about 0.5 GPU h (X11/RESULT.md:45, LATER.md). |
| TB1 | Bound the truth's error by the steadiest stored run | Only a one-sided upper end exists. On NYUv2 the bar lies between the point (.051) and the upper end (.062); on DDAD the point is above the bar, but there is no lower end. | A second, independent truth: direction 5, the owner's capture, or X20 for DDAD. No GPU. |

## Informative kills that rule out only a weaker version (17; flags quoted from the archive)

| Test | Interval against its bar | The archive's own words |
|---|---|---|
| R2.D | −40.1% [−58.1, −22.6] against 0 | "Two camera types only ... does not contradict MAGE" (R2/PROTOCOL.md:57) |
| R4.A.lens | .075 [.06, .09] against .10 | "Crops do not isolate the lens" (R3_directive) |
| K4 | 2.02 [1.59, 2.65] against 1.5 | all trunks frozen (X1/K3/RESULT.md:88) |
| K6 | .9% [−.9, 3.2] against 5% | "our stored frames stop at 1,024 px ... a kill holds for this range only" (X1_ideas.md) |
| K23.C | −17.6% [−30, −6.8] against 5% | "a weaker partner" at equal weights (K23/RESULT.md:59) |
| K23.D | .34 [.08, .60] against 5 | the ridge learns from errors on training places (K23/RESULT.md:60) |
| X12.E12 | −.0025 [−.0049, −.0001] against .02 | "a calculation from two stored points, not a model run" (X12/SPEC.md:54) |
| R3.d5 | −1.4% [−2.5, −.3] against 0 | an oracle test, "not deployable" (focal-gain/PLAN.md:16) |
| R3.em4 | −1.9% [−4.3, .7] against 4% | per-image stand-ins for pixelwise quantities (local-weights/RESULT.md:30) |
| R3.em3 | −8% [−17.2, .8] against 10% | focal term for only 3 of 9 families (intervals/RESULT.md:45) |
| R3.ph1 | −17.5% [−47.8, −.1] against 0 | step 1, the learned witness, not reached (shape-only/RESULT.md:33) |
| R3.ph2 | −10.4% [−15.7, −7] against 4% | 4,000 sparse samples, patchy planes (right-angle/RESULT.md:38) |
| R3.of4 | −.1% [−2, 1.7] against 5% | "Hand-made descriptors, not DINOv2 ... This kills the cheap version" (levelling/RESULT.md:45) |
| R3.sweep.2 | −8.7% [−18.6, .1] against 5% | 4 zooms instead of 7 (R3_explore/README.md:39) |
| R3.sweep.3 | .7% [−.7, 2.1] against 3% | "Masking is not varied ... untested" (README.md:44) |
| R3.sweep.6 | −.12 [−.40, .17] against .32 | some images stored sideways (gpu-sweep/CHECK_B.md:44) |
| R3.normal-head | −12.3% [−19.6, −5.4] against 5% | "The oracle is an identity. It cannot detect a wrong axis" (normal-head/CHECK.md:20) |

## For paper section 5.6 (at most two sentences, for the main lead)

> Of the 43 tests we count as killed, 31 have a 95% interval wholly on the failing side of their own bar, but 17 of these, by our own records, tested a weaker stand-in than the idea (frozen features, a 1,024-pixel cap, an oracle or a small network). For the other 12 the interval contains the bar or there is none, so they show only that the effect was not seen; one of them is C1, at 3.8% [−1.3, 8.4] over MoGe-2 plus the constant.

## Limits

- The numbers were extracted by agents. Every class rests on their copies of the bars and intervals, which are checked by the blind recount (42 of 43 agree) and by the planted rows, but not by me against every source.
- A proxy flag is set only where the archive says the proxy was weaker. A unit without a flag is not thereby shown to be a strong test.
- "Closed on paper" is my column, and so is including the four gate stops; both are shown with and without.
- A borderline or unreadable kill is not evidence that the idea works. It is only a kill that could not see its own bar.

## Files

- `RULES.md`, at commit 938f499;
- `units.json`, the unit list from the committed procedure;
- `extraction.json` and `recount.json`, the agents' tables, with path:line citations;
- `classify.py`, with its output in `classify_out.txt`;
- `units.csv`, one row per failed condition.

Run: `~/.venvs/orin/bin/python -I reasonedIdeas/other_directions_checks/power_audit/classify.py`. It takes under a second of CPU.
