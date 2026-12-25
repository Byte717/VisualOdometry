# E28: third draw, from the new list in two halves
Written 2026-12-24 by an agent who wrote none of the list. Checked: `E28_LIST_P.csv` (1,185 rows, sha256 8ee4f66e7f13...) and `E28_LIST_Q.csv` (1,362 rows, e5fe6ab087ee...); same header, 2,547 ids, none twice. Reading only: no new score, no depth map. U / K = camera unknown / given. Paths start at the top of the repository.

## Verdict: NOT PASSED
At most one wrong or missing row is allowed. I found **3 wrong rows of 20** (2 plain, 1 by the letter of the marks) and **at least 2 missing rows**. `E28_LIST.csv` was not made. The quoted numbers are right in all 20 rows; the faults are in sets, marks, conclusions and coverage.

**Draw** (`random.Random(20261224).sample`, P then Q): P471 Q333 Q708 Q1364 Q781 P1146 P126 Q065 Q788 P702 P016 Q973 P001 P851 P339 P960 Q049 Q1223 Q740 P845.

## Wrong
1. **Q049, plain.** The sets cell says 76 / 300 / 300 / 250 / 300 photos. The training check takes at most 24 per set (`depthModelMax/v5/train.py:198`), as row P159 says. "None found" is false: `reports/v5_recovery/FINDINGS.md:29` uses .4666 and .2375. The sets cell has the same fault in Q047, Q048, Q050, Q076, Q077 and Q1310.
2. **Q788, plain.** "None found" is false: .1012 carries "the true focal lowers the error by 17%" (`research_reset/FAILURE_MODE_ANALYSIS.md:27`, `FINAL_RECOMMENDATION.md:18`). Row Q574 names both lines for the same numbers. This conclusion hangs directly on the focal.
3. **P126, by the letter.** A mean of two sets, both T numbers, so mark C is missing. Q1272 and Q1274 carry "C; T" for the same bytes. The 21 "reserved" rows of P on this file all lack C.

## Missing (folder 1, half P: `research_autonomy/experiments/R3_explore`)
4. `ideas_agents.json:228`: UniDepthV2's camera part in MoGe-2 gives .120 against .146 on seven sets, "a better camera is available from RGB" (F, D, C). The same line has more without a row: .107 / .117 / .128 for a simulated focal error, own error .129, .135 to .156 for a refitted correction, .097 against .095 for a partial one.
5. `ideas_agents.json:397`: "DIODE indoor is negative for six of seven models without focal and roughly zero to +.08 with it, so that part is a camera error" (F, D). A conclusion on DIODE alone that hangs on the focal.

Folder 2 (half Q: `DepthModelMax_Research/benchmarks` with `paper`): no missing row found. By script, every filled DIODE score in `accuracy.csv` and every filled pair in `paired_comparisons.csv` has a row.

## Remarks, not counted
- **The same bytes are listed twice.** P has 87 rows on `reports/v5_recovery/paired_comparisons.csv`, Q has 24 on its exact copy in `paper/figure_data`, with partly different marks and conclusions. Training scores also stand in both (P159, Q049). Joining needs one source per number.
- P851 and 16 more rows give 2,142 photos / 910 sites for the dev half; `same-camera/RESULT.md:4` gives 2,142 / 908 for the judge half. Not settled; DIODE's weight is not touched.
- P960: 4.97 to 5.08 belongs to the 6.4% only. P1146: models "L or B" is vague (it is ViT-B). Q1223 names Hypersim, but none of its lines is on it. Q107 leaves out line 9, where KITTI -32.7% stands. The other drawn rows agree in every cell I could test.

## If the focal is 886.81 px: the later K runs (1321 px) used a wrong camera
1. "The true focal lowers the error by 16 to 17%": `research_reset/FAILURE_MODE_ANALYSIS.md:27`, `FINAL_RECOMMENDATION.md:18`, `architecture_v1/s9/FINAL_REPORT.md:17`. Two of five sets are DIODE; new value not known.
2. "DIODE's under-estimation is a focal problem" turns round: the guess would be too long by .21 / .29 in ln, not too short. `DepthModelMax_Research/campaigns/v5_macos_20261216/INVESTIGATION_REPORT.md:18, 350, 637, 656, 687`; `CURRENT_STATE.md:15`.
3. "Most of MoGe-2's bias is camera", as far as DIODE: `R3_explore/ideas_agents.json:59, 228, 397, 423` (under `research_autonomy/experiments`, as in lines 4 to 6).
4. Focal gains on seven sets, +11.8% and +12.3%, need a new count: `R3_explore/focal-gain/RESULT.md:59, 63`, `R3_explore/privileged-focal/CHECK.md:17`.
5. The average of five beats MoGe-2 with the camera, 10.0% [.8, 17.4]: `R1/R1_0_RESULT.md:22`; paper (f84f606) `PAPER_DRAFT.md:449`. Without DIODE 5.9% [-5.8, 14.7], not shown (`X12_reasoned_ideas/RESULTS.md:133`).
6. Stage A: N3 for MoGe-2 ViT-L goes from UNCLEAR to DISAGREE (`X12_reasoned_ideas/RESULTS.md:100`). No fix passes under either focal (line 9).
7. Paper, constant with the camera: "on all ten exposed sets" probably fails on DIODE, and +15.3% changes: `PAPER_DRAFT.md:25, 293`. DIODE as a refuted set with the camera is open again: line 162.
8. Paper, quoted from [1]: 7.8%, 6.4% and 82% of shared failures on DIODE: `PAPER_DRAFT.md:37, 59`. "None of 18 with the camera" (291, 326) needs a new count; it holds without DIODE.

## If the focal is 1321.38 px: archive K scores and V2 to V5 training used a wrong camera
1. The conclusions of the first list stay. Stage A: N3 for ViT-L becomes "no disagreement shown" (`X12_reasoned_ideas/RESULTS.md:100`).
2. "DIODE outdoor best with Metric3D, .220" falls: its depth grows with the focal, so 1321 adds about 49% to a bias near 0. `research_reset/FOUNDATION_MODEL_COMPARISON.md:58`; `accuracy.csv:858, 859, 868, 869`.
3. Every archive five-set mean with the camera, and the order of the models in it: `V5_RECONNAISSANCE.md:435`.
4. "Known-camera collapse" of V5 arms B, D, E: the DIODE values 35.08 and 3.84 were made with a wrong camera; whether they collapse with the right one is not known. `V5_RECONNAISSANCE.md:355, 356, 554, 614`; `INVESTIGATION_REPORT.md:648`.
5. "The two outdoor sources disagree by 1.66x, the most likely cause of the DIODE outdoor error": it would be 1.12x (660 against 738 px). `depthModelMax/v2/README_EXPERIMENTS.md:25`; `v3/README.md:37`.
6. V4-A1 and the V5 arms learned from a wrong DIODE camera (training focal: from the code only). `reports/v5_recovery/FINDINGS.md:5, 7, 27, 35` stand for those models, not as a verdict on the method.

Under both: camera-unknown errors do not hang on the focal. Axis or ray (mark D) is a separate open question.
**Not checked:** `campaign_job_status.csv`, `inference.csv`, `benchmark_coverage_matrix.csv` and `qualitative/provenance.csv` beyond their columns. **My slips:** two old summary files I printed hold ETH3D means that include the three closed scenes; no single closed photo was shown and no such value is used. Some text searches ran over all tracked files, with hits in X6_claim1 and X11_multilevel filtered out of the output; I opened no file there.
