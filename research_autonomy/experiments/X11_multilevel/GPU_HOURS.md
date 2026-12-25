# X11: GPU hours used (cap 40; the owner hears from the lead after Stage 1)
Every job on a GPU counts, also failed ones and trials while building.

| Date, time (EST) | Job | What | GPUs x hours | Sum |
|---|---|---|---:|---:|
| 12-23, 18:04 | 2104221 x11_parts | building: milliseconds per part, five short runs, made-up images | 1 x 0.033 | 0.033 |
| 12-23, 18:06 | 2104222 x11_profile | building: where the grouping time goes, made-up coupling | 1 x 0.003 | 0.036 |
| 12-23, 18:07 | 2104223 x11_profile2 | building: cheaper grouping, made-up coupling | 1 x 0.006 | 0.041 |
| 12-23, 18:12 | 2104224 x11_wide | building: coupling against exact values at the real width, made-up images; failed, fault in the trial script | 1 x 0.004 | 0.045 |
| 12-23, 18:13 | 2104225 x11_wide | the same; failed, fault in the trial script | 1 x 0.005 | 0.050 |
| 12-23, 18:14 | 2104227 x11_wide | the same; finished | 1 x 0.007 | 0.058 |
| 12-23, 18:15 | 2104228 x11_time | building: trial of check 8 on made-up images, five ordinary runs of 10,000 u | 1 x 0.065 | 0.122 |
| 12-23, 18:20 | 2104230 x11_parts2 | building: final code, milliseconds per part and five runs of 4,000 u, made-up images | 1 x 0.050 | 0.172 |
| 12-23, 18:44 | 2104245 x11_stage1trial | building Stage 1: its parts at the real width on made-up images, for the times; ended with an error of the trial script after the last part had refused | 1 x 0.113 | 0.285 |
| 12-23, 18:55 | 2104258 x11_stage1trial2 | building Stage 1: seconds of the runs of `gain` at 5,000 u and the whole part `shuffled`, made-up images | 1 x 0.066 | 0.351 |
| 12-23, 20:26 | 2104338 x11_mech | repair: seconds of Stage 1b at the real width with the new arm RI, made-up images | 1 x 0.042 | 0.393 |
| 12-23, 20:49 | 2104352 x11_lastreview | second look: shuffled, planted, measure, two starts of mechanism and 9 runs of gain with the delivered code at the real width, made-up images | 1 x 0.144 | 0.537 |
| 12-23, 21:16 | 2104366 x11_time | Stage 0, check 8: five timed ordinary runs of 10,000 u on the real images, prints seconds only; mean 44.2 s a run (limit 150 s): PASS | 1 x 0.064 | 0.601 |
| 12-23, 21:34 | 2104376 x11_referee1 | adviser on the five open rulings: the rule of Stage 1c and the planted check at the real width with 1, 4 and 12 times the draws, planted and ordinary nets, made-up images | 1 x 0.047 | 0.648 |
| 12-23, 21:38 | 2104380 x11_theory1 | adviser on the five open rulings (theory): the run-away of the cut step, single rounds at the real width with two cures against the formula as written and exact steps, H 8, 32, 128, two made-up image families; milliseconds per step | 1 x 0.077 | 0.725 |
| 12-23, 21:43 | 2104390 x11_referee2 | adviser on the five open rulings: 42 whole runs of 1,500 u at the real width (one broke down), cut step as written against a floor at zero, random, coupling and matched random groups, ordinary and planted nets, made-up images | 1 x 0.132 | 0.857 |
| 12-23, 21:51 | 2104401 x11_theory2 | adviser on the five open rulings (theory): 30 whole short runs at the real width with the cut step as written and with two cures, coupling and random groups, an ordinary and a planted made-up problem; ended by its own time limits (state FAILED is that), all rows kept | 1 x 0.098 | 0.955 |
| 12-23, 21:57 | 2104410 x11_referee3 | adviser on the five open rulings: milliseconds of a cut step and of a round with and without the floor, made-up images | 1 x 0.021 | 0.976 |
| 12-23, 22:03 | 2104412 x11_theory3 | adviser on the five open rulings (theory): 22 more short whole runs at the real width (H 8 and 128 with the cures, exact steps for comparison, arm RI) and milliseconds per step of the cures, made-up images; ended by its own time limit (state FAILED is that), all rows kept | 1 x 0.076 | 1.052 |
| 12-23, 22:05 | 2104418 x11_referee4 | adviser on the five open rulings: the same timing with a second form of the floor, made-up images | 1 x 0.008 | 1.060 |
| 12-23, 22:05 | 2104416 x11_stat1 | adviser on the five open rulings (statistics): the rule of Stage 1c against the true quality of the groups at the real width, three nets, 1, 4 and 16 times the draws, made-up images | 1 x 0.039 | 1.099 |
| 12-23, 22:40 | 2104455 x11_amend | Amendment 1: the changed code at the real width: milliseconds of a cut step, five whole runs at H 128 and rate 3e-3, quadratic, shuffled, planted, measure and the start of mechanism, made-up images | 1 x 0.130 | 1.229 |
| 12-23, 23:04 | 2104496 x11_amreview | review of Amendment 1: milliseconds of a round with the old and the new code; one round from the same start at the real width with the floor, the third adviser's cure and exact steps, two kinds of made-up images; ended by its own time limit (TIMEOUT is that), all finished rows kept | 1 x 0.136 | 1.365 |
| 12-23, 23:14 | 2104502 x11_amreview2 | the same review: milliseconds per part of a round, old and new code, made-up images | 1 x 0.026 | 1.391 |
| 12-23, 23:16 | 2104506 x11_amreview3 | the same review: milliseconds of whole rounds at H 8, 32, 128, old and new code, made-up images | 1 x 0.036 | 1.427 |
| 12-23, 23:19 | 2104509 x11_amreview4 | the same review: ended at once by a mistake in my script | 1 x 0.006 | 1.433 |
| 12-23, 23:22 | 2104510 x11_amreview5 | the same review: 13 more seeds of the rounds at the real width, H 32, floor against exact steps, made-up images | 1 x 0.053 | 1.486 |
| 12-23, 23:41 | 2104532 x11_shuffled | Stage 1a on the real images: shuffled coupling, V2 and V3: PASS, code 487ba6d78afb20ad | 1 x 0.028 | 1.514 |
| 12-23, 23:44 | 2104534 x11_planted | Stage 1a on the real images: planted net, both coupling measures put 97.3 to 99.7% of the live units right at 4 times the draws (96.4 to 99.5% at the plain size): PASS; target .8899, budget 5,000 u | 1 x 0.036 | 1.550 |
| 12-24, 00:23 | 2104564 x11_gain | Stage 1a on the real images: planted net, coupling against random groups, 84 runs: most saved 18.2% (V2, H 128), 16.1% (V1, H 32), -3.7% (V1, H 128), none at the other three; at the lower target, because no group run reached the first one | 1 x 0.637 | 2.187 |
| 12-24, 00:26 | 2105229 x11_measure | Stage 1c on the real images: at 4 times the draws both coupling measures are measured well enough at 200, 1,000 and 2,500 steps, not at 5,000; all three versions go on, measurements from 5,000 u on are left out; Amendment A5 is not needed | 1 x 0.036 | 2.223 |
| 12-24, 00:50 | 2105304 x11_mechanism | Stage 1b on the real images: 5 seeds x 4 save points x 3 H, all three versions "not resolved", because ordinary training shows no loss drop to divide by | 1 x 0.376 | 2.599 |
| 12-24, 00:53 | 2105422 x11_yard | why that is so: the loss of ordinary training followed step by step from the same save points (`stage1_yardstick.py`; no arm judged) | 1 x 0.030 | 2.629 |
| 12-24, 01:20 | 2105428 x11_s2time | building Stage 2: seconds of its runs at the real width, made-up images | 1 x 0.090 | 2.719 |
| 12-24, 04:03 | 2105759 x11_s2_ordinary | Stage 2 on the real images: ordinary training, 46 runs, and the fixing of target and budget, 4 more runs; results in `stage2_results/`, not told to the owner before the answer about the reserve (D124) | 1 x 0.253 | 2.972 |
| 12-24, 04:58 | 2105760 x11_s2_tune | Stage 2 on the real images: tuning, 118 of 180 runs, stopped by its own time limit; results as above | 1 x 0.908 | 3.880 |
| 12-24, 05:37 | 2105761 x11_s2_tune2, 2105762 x11_s2_tune3 | the other 62 runs, none broke down; the third job found nothing left to do | 1 x 0.646 | 4.526 |
| 12-24, 09:14 | 2106330 x11_s2_edges, 2106331 to 2106333, 2106364 x11_s2_words | Stage 2 on the real images: the next values at the edges, 15 runs, 19 of the 72 runs of the reserve used in all. **The test ends here by SPEC 9.6:** coupling groups miss the target in every version and no lower target is reached by both kinds of groups. The other jobs only said so; the last one printed the words | 1 x 0.158 | 4.684 |
