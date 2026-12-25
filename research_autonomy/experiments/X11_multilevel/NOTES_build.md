# X11: notes of the builder (engine, Stage 0 checks 1 to 7)

**The newest part is the last one, "Repair after the two code reviews"; where it differs from the text above it, it counts.**

2026-12-23. Rules: `SPEC.md` (frozen, D96). Only **made-up random images** were used. No Fashion-MNIST file was opened by this code yet, no arm was compared on it, and the two t10k files were not touched.

## What is where (`code/x11/`)

| File | What |
|---|---|
| `data.py` | Loader with MD5 check (refuses t10k unless `final_scoring=True`), fixed split, first random map, image order, made-up images. `python data.py split` writes and prints the split once (**not run yet**; it reads the training labels) |
| `net.py` | Weights as one flat vector, forward, signal, gradients of any share of the units, Adam |
| `cost.py` | Counted work and bytes, all in one place |
| `team.py` | The four GPUs: `InTurn` (one process plays all) or `Processes` (torch.distributed), same calls, same counts |
| `local.py` | Exact step, cut step (repaired output formula), cheap layer groups, local training of one group |
| `leaders.py` | Leader statistics, pooling, renaming average, solution |
| `coupling.py` | Draws, block and move coupling with two halves, repair step (`times(4)`), exact values for a few units |
| `grouping.py` | Random, coupling, worst-case groups; agreement of the halves (Stage 1c rule) |
| `engine.py` | `Setting`, `Trainer` (all arms, V1 to V3, averages, scoring, `state`/`load` for save points), `work_to_target` |
| `checks.py` | Checks 1 to 7; extra `heads` (what only the planted net of Stage 1a needs: four classifiers, links held at zero) and `books` (loader on made-up files, split, image order, averages, work to target); `time` (check 8), `parts`, `learn` |
| `reference.py` | Whole runs and the coupling computed a second time, by the code reviewer (added in the repair) |
| `faults.py` | Puts 15 known faults (59 after the repair) into copies of the code and asks whether the checks notice |

One run: `Trainer(Setting('CP', seed=1, rate=1e-3, budget=4000, H=32, version='V2'), features(images, seed, 1568)).run()` gives a dict (curve, events, work and bytes by part); `trainer.best[tau]` holds the best averaged weights.
A group is always one contiguous piece of every layer: units are reordered when groups change (`Trainer.unit` remembers who is who).

## How to run
On the cluster, in `/common/users/$USER/vo/code/x11`, environment active, `OMP_NUM_THREADS=2`:
- `python data.py split` (seconds; reads the training labels, writes `results/x11/split_seed0.npz`)
- `python checks.py all` (CPU, about 1.5 minutes), `python faults.py` (CPU, about 4 minutes)
- on a GPU: `python checks.py time real` for check 8 (five ordinary runs of 10,000 u, prints seconds only)

## Readings (the SPEC leaves these open; the same for all arms unless said)
1. **Averaged weights** begin as a plain copy of the first merged weights at or after 32 u, in every arm; from then on the formula of section 3. Before that the present weights are scored.
2. **Output biases** train during the first 2% of the budget in every arm, also OR, DP and LS (section 3 stands under "the same for every arm").
3. **Learning-rate rise** counts updates from the first step of the run, so the start phase is part of it. Start phase and every arm end with a whole round. A round begins only while work is below W; a target reached after W is a miss; only scorings within W can give the saved model.
4. **Local SGD:** Adam's averages stay on each GPU (weights are averaged, as in DiLoCo). Outer momentum is Nesterov, as in DiLoCo.
5. **Start weights:** variance 2/1568, also for the output weights; no bias in the first map; one mean and one spread over all pixels of the 50,000 training images.
6. **Image order:** one stream of shuffled epochs per seed, walked along by every arm; the GPUs take consecutive pieces; leader images come from it too. Coupling draws its pool from its own random numbers, so CP and R1 train on the same images.
7. **Pool passes:** each of the 4 passes has a new order. With H = 2 a batch spans two passes.
8. **Work is charged as the table of section 4 says**, also where a little could be saved: the pool pass computes the full signal, although the signal of the lowest layer is not needed (0.07 u per 512 images less would do). Same for CP and random.
9. **Exact step of layer groups:** the signal goes down only to the group's own layer; charged as done (0.73, 0.64, 0.55, 0.45 u). In LY's favour.
10. **Draws and pairs** (1,024 and 8,192; 4,096) are totals: each half makes half of them. Pairs are drawn with replacement among all pairs of draws with different images.
11. **Grouping:** diagonal of q set to zero; eigenvectors multiplied by their eigenvalue, rows scaled to length 1; k-means from 8 starts with equal numbers in every turn, the start with most coupling inside wins; block Krylov search (8 products with 32 vectors) in place of all eigenvectors.
12. **Swaps:** for two groups, the units of all layers are lined up by gain and the first k pairs (one layer each) change places, with the k whose exact total gain is largest, so the total never falls. A sweep that adds less than 0.01% of the coupling is the last; a move that adds less than 0.0001% is rounding noise.
13. **Names of groups:** new groups are numbered so that as few units as possible change their GPU, for every arm.
14. **V3, last move** = what the group trained in the last round (D), before the leader factor; at 2% the change of the averaged weights in the last round of the start phase. E = first max(1, H/4) steps.
15. **Pooling of leader statistics:** old sums times 1 - n/8192 (n = new images of all GPUs), then divided by the summed weights. The renaming average is taken whenever a unit changed its group (R2: every round).
16. **Not charged and off the clock,** like scoring: groups made from each half and all numbers that only the report needs. Set `report=False` in timed runs if they are not wanted.
17. **Two measuring points passed in one round** are measured once. If CP leaves out late measurements (Stage 1c), R1 with the same setting does not redraw there either.
18. **Bytes** are the mean per GPU. Section 4 does not list the bytes of the coupling step; they are counted: about 55 MB (block) and 94 MB (move) per measurement and GPU (calc), 171 and 325 MB after the repair step. On four GPUs each one passes its share of the pool, computes 9 of the 36 blocks, and GPU 0 makes the groups.
19. **Idle units:** a unit without signal in the draws gets its place at random in k-means; the swaps may move it later, as any unit.

## Results of building
- Checks 1 to 7, `heads` and `books`: all pass (cluster, CPU; numbers in `results/x11/checks_all.txt` and `faults.txt` there; code digest = MD5 of `md5sum *.py`: f3449462081591791cafcd41d14a4efa). All 15 planted faults are noticed. For that, check 4 also got a limit on the relative error (0.055 and 0.03): the rank correlation of the SPEC alone does not see a missing draw weight on a tiny net.
- **Counted work:** exact step 0.727, cut step 0.199, pool 0.637, leaders 1.82 and 3.27 u; per update of every weight at H = 32: 3.14 u exact, 1.66 u cut. One coupling measurement with grouping: **17.5 u (block), 15.5 u (move)** against "about 19" and "about 16"; after the repair step 67.3 and 59.2 u against "about 70 for either". The counter agrees with the products torch really does within 0.6%.
- **Time on one A4500, made-up images:** ordinary step 3.2 ms; five ordinary runs of 10,000 u (the largest budget allowed): **45.5 s each** (34 s training, the rest scoring); limit of check 8: 150 s. Runs of 4,000 u with the four GPUs in turn: 25 s (CP V1, H 8), 33 s (CP V2, H 8), 33 s (R2 V2, H 8), 38 s (LS, H 8), 21 s (CP V3, H 128). GPU hours used for building: 0.17. Check 8 itself, on the real images, is not run.
- **A fault found on the way:** two groups that change places completely gain exactly nothing; rounding then decided, and four processes made other groups than one process. Cured by the limit in reading 12.
- 32 against 64 bits, one round of H = 8 at the real width on the GPU: merged change within 1e-5 (limit of Stage 3: 1e-4 after one round).

## Seen on made-up images; for the lead and for Stage 1
1. **The swaps collect the idle units in one group.** Raising the total q inside groups (SPEC 5.3) rewards putting strong units together. With 850 to 1,900 units without signal in the draws, nearly all of them ended up in one or two groups, once a whole group had none left with a signal. No training is lost (every unit is still trained by its group), but the **extra share is then above 0 without any clumps**. `events` therefore also holds `beyond_strength`, the extra share without that part (report only, no mark). Stage 1c wants "16 live units from each found group": such a group may have fewer.
2. On the real width with made-up images (two save points, both measures) the halves agreed in 1 of 4 cases at the plain size and in 3 of 4 after the repair step; rank correlation of single pairs with the exact values on other images 0.56 to 0.79. This says nothing about Fashion-MNIST, but the repair step may well be needed.
3. On noisy made-up images the leader factors of the cut versions sank to 0 to 0.2 late in the run, for coupling and random groups alike: the moves of one round then overshoot. The clip at 0 and 1.25 is reached often early in a run. Look at `alpha` in `events` before judging a version.
4. **Seconds:** one measurement takes about 55 ms of coupling (one GPU doing the work of four) plus 60 to 75 ms of grouping on GPU 0. If the target is reached within a few seconds on four GPUs, this is much more than its share of the counted work. The grouping took 230 ms at first; more can be saved if Stage 3 shows that it matters.

## Not tested
- The loader on the real files (only on made-up files of the same form), the split on the real labels.
- `Processes` on real GPUs (NCCL); only four CPU processes with gloo, 64-bit, tiny net.
- The clock rule of section 10 (warm-up of 100 steps, reset); the race is not built. Stage 1 is not built here.

---

# Stage 1 (second builder, 2026-12-23)

Built on the engine above. Only **made-up images**; no real image was read, no accuracy or work ratio on Fashion-MNIST was seen. Nothing of Stage 1 has been run for real except the two exact checks on the quadratic loss, which need no images.

## Faults found in the engine, repaired
1. **Start weights of the planted net were too small.** `start_weights` used variance 2/1,568 for every weight, but in the planted net a unit has only 392 inputs, so each layer began at half the He size (measured: variance x inputs 0.50 in place of 2). Now only existing links count (`net.py`, `engine.py`). The ordinary net is unchanged. New number in check `heads`.
2. **A share of a total that is not above zero** (possible for the move measure, where the chance level is subtracted) could come out negative and pass as "below 0.1, measured and flat". Now it is "not a number" and never counts as agreeing (`grouping.extra_share`). New number in check 6.

Both have a planted fault in `faults.py`; both are noticed.

## New files (`code/x11/`)
| File | What |
|---|---|
| `stage1.py` | The six commands, all verdicts and fixed sentences |
| `planted.py` | Quadratic problem, planted net, runs that count how many units are put right, shuffled coupling with the accounts of every round |
| `rounds.py` | Save points, one round from a save point (1b), coupling against exact values (1c) |
| `records.py` | JSONL rows, resume, one summary per part, refusals, at most two repairs of a failed code check |
| `stage1_test.py` | Self test: every verdict and refusal on made-up numbers, rounds against autograd, planted net against four small nets, the whole chain with interruptions |

Results go to `results/x11/stage1/` on the cluster: `PART.1.jsonl` (one row per item) and `PART.1.json` (summary); after a failed code check and a repair `PART.2.*`, then `PART.3.*`. Trials with made-up images go to `stage1_random/` or `stage1_tiny/`.

**Order:** `quadratic`, `shuffled`, `planted`, `gain` (all 1a), `measure` (1c), `mechanism` (1b). Every part refuses if an earlier one is missing or failed, if it is finished already, if unfinished rows come from other code, or if a row is there twice. Exit code 0 finished, 1 a check failed or no coupling measurable, 3 time is up (same command again), 4 refused.

## Readings of Stage 1 (the SPEC leaves these open)
S1. **One word per version** in 1b, because the final uses one version: V1 = exact steps, block coupling, one leader direction; V2 = cut, block, one; V3 = cut, move, two. Every arm uses the same steps and the same number of directions within one comparison. Block coupling is also trained with exact and cut steps, move coupling too; the pair "move, exact" belongs to no version and is only in the rows.
S2. **Two worst-case arms (AN)**, one per measure, so about 1,200 rounds and not 1,100.
S3. **Limits in 1b:** one-sided 95% with t, n = 5, as in section 11. The best H for R1 is taken from the same five seeds. AN < R1 < CP is asked of the means at that H. If ordinary training gains nothing over the four points, the word is "not resolved".
S4. **Ordinary training in 1b:** H steps on the exact round's images of one GPU; the mean over the four GPUs. Adam's averages go on from the save point; rate 1e-3 for all arms.
S5. **Same images:** all arms of a round get the same rows; the pool of the cut step is the first quarter of the images of the exact step; leader images are the same. The leader step uses only this round's images (there are no earlier rounds to pool).
S6. **The 8,192 images of the loss** are drawn once per seed and kept out of every round, leader step and coupling pool. The ordinary training before the save point has seen them, like all training images.
S7. **Last move at a save point** (move coupling): the change of the weights in the last H ordinary steps, with the H of the round. Stage 1c, which has one judgement for all H, uses H = 32.
S8. **Rule of 1c per save point, on the means over seeds 1 to 3** (as section 12 does for the final). A failure at any point repeats the measure at all four points and three seeds with 4 times more.
S9. **64 live units:** at random among the units with a signal in both halves, up to 16 from each found group. If a group has fewer, it gives what it has, no other group fills up, and the words say so.
S10. **Extra share of 64 units:** measured against the share random groups of these sizes get (15/63 for 4 x 16). The formula as written (4 x share - 1) gives -0.05, not 0, for random groups of 64. For all 6,272 units both are the same. Both numbers are kept, and the words say so if the verdict would differ.
S11. **Late failure:** measurements are left out from the first failing point on, also if a later point passes. In 1b the groups of the last measured point are kept there.
S12. **A dropped measure is left out of 1b** ("Version ... was not tested, ...").
S13. **Clumpiness** = 1 + extra share on the other half, values before max(0, .), as in 1c. "Left at the next save point" = share of the next point's coupling inside the old groups. "Overlap with layers" = the same number for layer groups. "Agreement of q with D_g H D_g'": rank correlation, over the six pairs of groups of CP, AN and the five random draws, of the mean q between two groups and the squared, scaled exact cross term on the 8,192 images; mean over all rounds.
S14. **Planted net:** the pairing of the four images in a row is fixed per seed. Work is counted as for a full net, links at zero included, alike for both arms. **Live** = the unit has a signal in the draws. Naming of groups: the best one-to-one.
S15. **Planted code check:** one extra CP run (V2, H = 32, rate 1e-3, seed 201) before the 84 runs of `gain`, so 92 runs. Measured at the plain size at 2% and at the end; that decides. The 4-times size is measured beside it, for information.
S16. **OR on the planted net:** rate and averaging time by the highest accuracy on seed 201; target, median work and all comparisons from seeds 202 to 205 only. A missed run counts with its budget.
S17. **Gain:** rate and averaging time per arm, version and H by least work on seed 201 (ties: accuracy). At the lower target the same rate and averaging time stay. The question to the owner uses the counted work with the measuring cost; the saving without that cost stands beside it.
S18. **Shuffled coupling:** two runs with V2 and two with V3 at 4,000 u (the smallest budget of Stage 2), H = 32, seed 1. Work and bytes of every round and of the start phase must be equal to R1's to the last digit; accuracies are neither printed nor saved.

## Results of building Stage 1
- **Exact checks of 1a, run for the record** (`results/x11/stage1/quadratic.1.json`, CPU): right groups condition 1.762 and 4 cycles (SPEC: 1.76 and 4); clusters split evenly 37.00 and 86 (37 and 86); 25 random splits 87 to 97 cycles (reviewer: 88 to 97); our grouping puts 100% of the weights right. Even coupling: 29 groupings, spectra equal to 4e-15.
- **Self test** (`stage1_test.py all`): made-up numbers for every verdict and refusal; single rounds against autograd with torch's own Adam within 1e-8 (exact steps, groups alone, all changes added, leader step, cross terms, layer groups); images of the loss and of the exact values never in a pool or a round; planted net equal to four small nets trained alone; the six commands in a row, each interrupted up to three times, give the same numbers as without interruption.
- `faults.py` now holds 32 faults (15 of the engine, 2 for the repairs above, 15 of Stage 1).
- **Seconds on one A4500, made-up images, real width:** ordinary run of 2,500 u 13.5 s; runs of 5,000 u: V1 30 s (H 8), 18.5 s (H 128); V2 36, 28, 25 s (H 8, 32, 128); save points of one seed 17.5 s; one judged measurement 0.5 s; all rounds from one save point 44 s. Most memory 5.3 GB.

| Part | GPU hours, estimate from these times | Jobs |
|---|---:|---:|
| shuffled | 0.03 | 1 |
| planted | 0.04 | 1 |
| gain | 0.35 (budget 2,500 u) to 0.65 (5,000 u) | 1 |
| measure | 0.02 to 0.04 | 1 |
| mechanism | 0.3 | 1 |
| **Sum** | **about 0.75 to 1.05** (plan: 3.5) | 5 |

## For the lead before the first real run
1. **The planted code check sits on its limit at 2%.** On made-up images at the real width the block measure put 94.96%, 95.5%, 94.9% and 96.4% of the live units right at 2% (three seeds, two noise levels; limit 95%), and 97 to 98.5% with 4 times more draws or later in the run. The found groups hold a little *more* of the measured coupling than the right ones, so neither the search nor the code is at fault: units that rarely fire are measured with noise. As written, such a miss counts as a failed code check, with two repairs and then UNCLEAR. The mark follows the SPEC (plain size); the 4-times number is printed beside it. If the lead wants another rule (for instance: enough draws, as in Stage 0 check 4), it needs a dated amendment before the run.
2. **Stage 1c may well end the test.** On made-up images with strong noise, real width, both measures failed at the plain size, and at 4 times the size at 1,000 steps and later, which means STOP. Groups found on one half did show on the other (extra share 0.7 to 1.6), but own was larger still (0.8 to 2.3), because groups made from a half also fit its noise. The limits are the SPEC's judgement (weak point 8). This says nothing about Fashion-MNIST.
3. The exact-block rule compares with q on the very draws the groups were made from, which leans the same way (drawn 0.8 to 2.2, exact 0.5 to 1.2 after the repair step).
4. In `gain` with H = 128 and exact steps one round costs about 380 u, so a run has 7 to 13 rounds and its work to the target is coarse.

## Not tested in Stage 1
- Anything on the real images, also the loader on the real files.
- The whole of `gain` and `mechanism` at the real width (5 runs and 7 of 65 items were timed); their verdicts ran only on the tiny net and on made-up numbers.
- Two jobs of the same part at once: there is no lock. Rows written twice are found at the next start and refused. (Repaired, see below.)
- On the GPU only 32-bit numbers; the checks against autograd are 64-bit on the CPU.
- **The last self test did not end under my eyes.** (Closed in the repair: its log ends with PASS.) On the final code (digest `60a90a636c7853ca`, MD5 of the `md5sum *.py` list a764ea62f607abd95993524d4fcc9d29) `checks.py all` passes, all 32 faults are noticed, and `stage1_test.py` passed up to and including `measure`; then the cluster login ran out. The whole chain passed on the code before, which differs in one line of a docstring, with an older form of the last step of the test. The new form of that step (both measures in 1b, late measurements left out) was run alone in a small size on the Mac and does what the test wants. Look at `results/x11/build/stage1_test.txt`, or run it again.
- Files of my trials on the cluster: `results/x11/build/` (may be deleted).

## Running Stage 1 (lead, after review and commit)
On ilab2, environment active, `OMP_NUM_THREADS=2`, first `keep-job 1` (once two of my background programs were ended, probably because no login was open): `python stage1_test.py all` (about 5 minutes) and, if wanted, `python faults.py` (about 8 minutes).
Then from ilab1 in `code/ra`, one at a time, only when no job of the main test is there: `sbatch -J x11_PART -t 01:00:00 gpu.sbatch python ../x11/stage1.py PART real` for PART = `shuffled`, `planted`, `gain`, `measure`, `mechanism`. Read the words of each before the next one. `quadratic` is done.
`python data.py split` and check 8 of Stage 0 come before that.

---

# Repair after the two code reviews (2026-12-23, 20:00 to 20:40 EST)

Reviews: `REVIEW_code_formulas.md` (ready, four minor points) and `REVIEW_code_fairness.md` (one blocking point B1, eight minor ones). Only **made-up images** again; no Fashion-MNIST file opened, no accuracy or work ratio on it seen. SPEC.md and PLAN.md unchanged. No formula of the method was changed, and no mark, limit or fixed sentence of the SPEC.

## What was done with every point
| Point | Done | The check that would have caught it |
|---|---|---|
| **B1** Coupling groups collect the idle units; random groups cannot | New arm **RI** in Stage 1b (`grouping.same_idle`, `rounds.MATCHED_DRAWS` = 2 draws per measure): random partners, idle units exactly where the coupling groups have them. Beside the word stand RI - R1 (what the place of the idle units gives; not coupling) and CP - RI (what the partners give beyond it), both with limits. **No mark:** the word is made from AN, R1 and CP as before. Idle units are now counted per group | `stage1_test.py idle`: idle units stay in place, equal sizes, every live unit equally likely everywhere, all other arms the same with and without RI. `words`: RI cannot change the word. 3 planted faults |
| Formulas 1: solution of the leader system not tested | The reviewer's two lines are in check 3 (5 factors free, 3 on a limit). `rounds` does one leader step without the upper limit too, since all four sit on it there | 5 planted faults (ridge, its target, scale of b, limit) |
| Formulas 2: 12 of 16 planted faults passed | The reviewer's reference is now `reference.py`: 18 whole runs and the coupling from per-image gradients, with limits. The swaps got a brute-force check of their own (`checks.py swap`), which the reviewer had not tried | All 12 are in `faults.py`, the swap fault included |
| Formulas 3: groups do a little more work than needed (4.5% in the cut step, about 9% in the exact step, calculated by the reviewer) | **Left, as the reviewer advises.** It follows the table of section 4 and is alike for CP, R1, R2, AN. It costs the groups real seconds in the race: **name it in the report**. The exact step was missing in reading 8 | none needed |
| Formulas 4: many leader factors on a limit | Their share stands beside `alpha` in every round (`clipped`), in the runs of `gain` and beside the word of 1b | `words`, check 3 |
| Fairness 1: two rulings | Not mine to make; both rules are still the SPEC's. For the planted check the reviewer's advice is built in but **switched off**: `MORE_DRAWS_DECIDE = False` in `stage1.py` | `words` tries both settings, and that it is off |
| Fairness 2: later part accepts an earlier one made with other code | `gain` refuses a target (`planted`), `mechanism` a judgement (`measure`) from other code | `records`, 2 planted faults |
| Fairness 3: two jobs of one part at once | A job looks at the file before it computes and before it writes; if another job has written, it stops (exit 4) and writes nothing. If two jobs write in the very same moment, the next start still refuses the file | `records`, 1 planted fault |
| Fairness 4: GPU type | In every row (`machine`) and in the summary; if there are several, the words say so | `records`, 1 planted fault |
| Fairness 5: `beyond_strength` not printed | Printed beside the clumpiness, with one change: the saved number was counted on the draws the groups were made from, the clumpiness on the other half. Now both are counted on the other half (`other_beyond_strength`) | `idle`: even coupling with a quarter idle units shows 0.32, without the strength 0.01; 1 planted fault |
| Fairness 6: no lasting test that the arms are treated alike | `checks.py alike`: start phase the same to the last bit for 7 arms x 3 versions; CP with R1's own groups trains exactly like R1 and pays only for coupling and grouping | 3 planted faults |
| Fairness 7: "perfect groups save" | "the groups found save"; the question to the owner is worded in the same way | `words` |
| Fairness 8: does B1 touch the final word? | For the lead, see below | |

**A slip of mine, found by the self test:** the limits of a gap crashed when a value was not a number. Now they are not a number either.

## Readings added
R1. **RI holds only the units without any signal.** Units with a weak signal are collected by the swaps to some degree too, and RI does not copy that. So CP - RI can still hold a little of the same effect; the clumpiness without strength shows how much of the coupling it is.
R2. RI is made anew from CP's groups at every measurement, from random numbers of its own. If a late measurement is left out, it is kept like the groups of CP and AN.
R3. RI stands in the rows and the summary for every H, step and measure; the words give the H of the word only.
R4. If the code changes after `planted` or `measure` has passed, that part has to be run again: the lead moves its files aside, writes down why, and gives the command again. `quadratic` and `shuffled` may come from older code (`quadratic` does); their numbers are not used later. The self test runs `quadratic` on the final code and gets the numbers on record.

## Drafts for the lead (a dated amendment is needed before the data concerned is seen)
1. **Before `mechanism`:** "Stage 1b gets a fifth arm, RI: random partners, with the units without signal placed as in the coupling groups (2 draws per measure). Reported beside the word: e(RI) - e(R1) and e(CP) - e(RI), with limits. No mark, limit or word changes." Without it, 1b would run an arm the SPEC does not list.
2. **Before `planted`, only if wanted** (advice of the fairness reviewer; the SPEC asks in Stage 0 check 4 for "so many draws that their noise is small"): "Planted code check: a measure that misses 95% at the plain size is judged at 4 times the size." Then set `MORE_DRAWS_DECIDE = True`; nothing else changes. It makes a stop by noise less likely; it is a softer rule and must be named in the report.
3. **Before `measure`:** the reviewer advises to leave the rule of 1c as it is. It can end the test, with the word UNCLEAR.
4. **Before the first freeze:** the final word "grouping WORKS" compares with R1, R1b and R2, none of which can collect idle units. Decide whether a random arm with matched idle units is reported there too. Not built.

## Found while timing: the cut step can run away in long rounds (for the lead, before the real runs)
On hard made-up images at the real width a **random or coupling group trained alone with the cut step** raised the loss enormously in long rounds: at the save point of 200 steps by up to 97 (H = 32) and 10,000 (H = 128), at 1,000 steps by up to 350 and 1.4 million; at H = 8 by up to 0.06 and 5. Layer groups in the cut versions did not (their layers above stay exact), and exact steps did not. (Job 2104338, one seed.)

**The code is right; it is the formula of SPEC 5.4.** `reference.py` (autograd of the loss as written) agrees with it. The correction term < r_l, a_g,l - a0_g,l > is linear, so it has no lower bound: the group can make it smaller for ever by pushing its activations along it. Test on made-up images (`results/x11/build/runaway.txt`; width 512, 200 steps, one random group, same images and order for both; loss on held-out images 0.213 before):

| H | loss after the cut step | its linear term at the end | loss after exact gradients on the same batches |
|---:|---:|---:|---:|
| 8 | 0.46 | -0.18 | 0.21 |
| 32 | 12.95 | -0.97 | 0.20 |
| 128 | 1,374 | -59.5 | 0.20 |

On easy made-up images (noise 1.5, loss already 0) nothing of this happened. **How Fashion-MNIST behaves is unknown.**

What it means:
- The formula is the same for CP, R1, R2 and AN; how far it runs depends on the groups. LY, OR and LS do not have it, so it can cost V2 and V3 the speed question.
- The leader step hides part of it: factors near 0 keep the loss finite, and the round is then nearly wasted. Even after the leader step the loss rose at H = 128 in every such arm (by 0.1 to 110 at 200 steps, by 16 to 1,100 at 1,000), at H = 32 in some (by up to 1.2), at H = 8 in none.
- In 1b one such round can rule the sum over the four save points. The word uses the H that is best for R1, which will then hardly be a long one.
- I changed nothing: the formula is the approved SPEC, and tuning may choose H = 8, a lower rate or V1. A cure (for instance a bound on the change of the activations, or fewer steps) would be a new method and needs a dated amendment before any real data is seen.

## Results of the repair
Final code: digest `0107de0ab1de166e`, MD5 of the `md5sum *.py` list d9a2da9d9676a6baa508776c498c2a51, same in the repository and on the cluster (list: `results/x11/repair_md5.txt`). All on the cluster, CPU, made-up images; outputs `results/x11/repair_*.txt`.
- `checks.py all`: 1 to 7, `heads`, `books`, `swap`, `alike` pass (about 1 minute). `reference.py all`: 18 runs and the coupling pass, largest relative gap below 1e-12 (about 1 minute).
- `stage1_test.py all` passes, with the whole chain of six commands, each interrupted (about 5 minutes). The earlier open point is closed too: the log of the second builder's last self test ends with PASS.
- `faults.py`: all 59 planted faults are noticed (32 old, 27 new).
- The numbers of all earlier arms in the chain are the same as before the repair (31 lines of the old log compared, none differs).
- One GPU trial of `mechanism` with made-up images, A4500: 21.6 s for the save points and groups of one seed, 61 s for the rounds from one save point. So the part needs **about 22 minutes** (0.37 GPU hours) in place of 17. GPU hours of X11 so far: 0.393.
- Idle units at the real width, made-up images, plain size: 630 to 2,970 of 6,272, in one to three groups. B1 is not a rare case there.

## Not tested in the repair
- Anything on the real images; NCCL on four GPUs; `gain`, `measure`, `planted` and `shuffled` on a GPU with the final code (they ran on the CPU with the tiny net; `mechanism` ran on the GPU for 7 of 65 items).
- Whether RI explains anything on Fashion-MNIST.
- Two jobs that write in the same moment on two machines (only tried in one process).

## Running it (lead, after commit)
Give `keep-job 1` in the same call that starts a background program. An earlier `keep-job 3` was gone after my logins had closed, and two fault runs were ended half way without a message (24 of 59 done; `repair_faults_*_ended.txt`); they were run again from the start.

As in "Running Stage 1", with these changes: `python reference.py all` after every later change of the engine; `mechanism` takes about 22 minutes and waits for amendment 1; rule on amendment 2 before `planted`.

# After Amendment 1 (2026-12-23, evening)
`AMENDMENT_1.md` rules on the five open points; here is what it changed in the code. Made-up images only; no Fashion-MNIST file was opened. Nothing was committed, and `code/x11` on the cluster was not touched: the changed code is in `code/x11_amend` there and in the repository.

## What was changed
| Ruling | Code | Check | Planted faults |
|---|---|---|---:|
| A1 sentence after PRESENT | `stage1.mechanism_verdict`, `NOT_SHOWN`; `partners_shown` in the summary. The arm RI itself was built before | `stage1_test.py words` | 2 |
| A2 planted check at 4 times the draws only | `stage1.MORE_DRAWS_DECIDE = True`, `planted_verdict` (before: a miss at the plain size got a second try) | `words` | 2 |
| A3 floor at zero | `local.Cut.gradients`; charge in `cost.cut_step`; share of stopped images in `engine`, `rounds`, `stage1` | `checks.py 2` (every image written out alone, also after far moves), `heads`, `5b`, `reference.py` (autograd of the written loss, new case `floor` with 3.4% of the images stopped) | 10 |
| A3 a run that breaks down | `net.BrokenDown`, raised in `coupling.py` and `leaders.py`, caught in `engine.Trainer.run` | `checks.py broken`: 7 destroyed nets, all group arms | 3 |
| A4 arm RI in whole runs | `engine.py` (`GROUP_ARMS`, `regroup`, own random numbers `partners`) | `checks.py alike` (idle units stay, partners change, same bill as CP), `reference.py RI2` | 2 |
| A5 a measure goes on without its rule | `stage1.ladder`, `shows_again`, `measure_verdict` | `words` | 4 |
| Repair, no ruling: eigenvectors in 64 bits | `grouping.leading`, both calls | `checks.py swap` | 2 |

The last row: 32-bit `torch.linalg.eigh` gave nan for a sound matrix in an adviser's run; 64 bits did not. In 300 matrices of the size used at the real width it was not seen.

## Readings added
M1. "Below 0" is strict: an image whose loss is exactly 0 still counts.
M2. An image that is stopped stays in the mean (divided by 512, not by the number left).
M3. The share of stopped images is printed, but no rule uses it.
M4. A breakdown is noticed at two places: no image with a finite gradient when coupling is measured, and a leader system without a finite solution. A net that is only bad, but finite, trains on.
M5. "Shows up again" needs all four save points at **one** size. The plain size comes first.
M6. RI in whole runs is made from CP's grouping rule on RI's own net, measured and charged as in CP. Its partners come from random numbers of its own.

## Results
Code digest `23a39b7a60d1a620`; MD5 of the `md5sum *.py` list 0326052e6324e254194382aac2a75885, same in the repository and on the cluster. Outputs: `results/x11/amend/`.
- `checks.py all` (13 checks), `reference.py all` (20 runs and the coupling pass), `stage1_test.py all` (with the whole chain, interrupted): all pass. About 2, 2 and 6 minutes on ilab2.
- `faults.py`: all 82 planted faults are noticed (38 + 32 + 12, `faults_a`, `_b`, `_c`): 57 of the 59 old ones unchanged, 2 replaced, 23 new. These runs and the final checks are on the final code.
- Three checks failed at first. `words` found a slip in the new rule A5: a share that is not a number counted as "holds"; repaired. In `heads` and `broken` the new check itself was wrong (in one no image reached the floor, in the other its own expectations were wrong); no engine code was changed for them. The control in `heads` now asks that at least 5% of the images of one group are stopped, not of every group.
- GPU, A4500, job 2104455, made-up images, real width (0.130 h, sum 1.229):
  - A cut step with Adam: 1.31 ms, before 1.14 (+15%). A round at H 32 is about 4.5% longer (adviser's job 2104410). At H 128 it must be more; not timed.
  - Five runs of 2,500 u at the hardest setting (H 128, rate 3e-3), CP, R1 and RI, planted and ordinary: none broke down. The floor stopped 48 to 52% of the images, but only 17% in the planted net with coupling groups. So at this setting half of the images give no gradient any more, on the ordinary net in all arms alike.
  - `planted`: 96.5 to 99.4% at 4 times the draws, PASS; 94.4% at the plain size for one of four, so ruling A2 is needed in practice.
  - `measure`: both measures failed the old rule (own up to 2.6, other 0.3 to 1.6) and would have ended the test. Under A5 both go on at the plain size and the question to the owner is printed. **So on images like these A5 is what happens.** Whether Fashion-MNIST is like that is unknown.
  - `mechanism`: started, stopped by its time limit after 3 items as planned (exit 3). Not finished here.
- **Is the floor neutral?** CPU, `results/x11/amend/study/` (`neutral.py`, `look2.py`, `table.txt`): one round from save points 200 and 1,000, width 256, seeds 1 to 12 (fixed before), three kinds of made-up images (`data.made_up` with noise 3 and 5; `many`: 30 pictures per class, one label in 20 wrong), same images for all. In % of the progress of random groups (R1, 3 draws) with exact steps; 95% limits over seeds, not corrected for the number of comparisons:

| H, images | R1 keeps: floor / as written | CP - R1: floor | as written | exact | stopped CP / R1 |
|---|---:|---:|---:|---:|---:|
| 8, blob3 | 87 / 89 | +4.6 (-6.3 to +15.5) | +1.1 | +1.3 | 22 / 23% |
| 8, blob5 | 89 / 88 | +1.9 (-1.9 to +5.8) | -0.2 | -1.8 | 10 / 12% |
| 8, many | 68 / 66 | +5.5 (+1.8 to +9.1) | +5.0 | +3.2 | 2 / 3% |
| 32, blob3 | 95 / 95 | -0.2 (-2.4 to +2.1) | -5.7 | -0.3 | 36 / 40% |
| 32, blob5 | 84 / 47 | +0.3 (-0.9 to +1.5) | -246 | -3.1 | 27 / 30% |
| 32, many | 77 / -73 | +2.6 (+1.5 to +3.8) | +99 | -1.6 | 11 / 11% |

  Floor less as written at H 8, mean of the three kinds: +2.0 (+0.9 to +3.1) in favour of CP. At H 32 the floor less exact steps: +0.1, +3.4 (+1.6 to +5.2), +4.2 (+2.7 to +5.7). At H 128, in % of R1 with the floor: CP behind by 6.6 (1.2 to 12.0), 1.4 and 0.3; with the formula as written the loss of R1 rises by 50 to 520 times what a round with the floor gains. So the cut step is not strictly neutral between the arms; the floor adds about 2 points at H 8, and most of the gap at H 32 is there against exact steps. Single rounds, small nets, made-up images: how much of this is left in the work to the target is not known.

## Not built, not tested
- (Settled, see the next part.) A net that breaks down **inside a single round** of Stage 1b had no rule of its own and would have stopped the program.
- Stages 2 to 5 do not exist yet as programs. The sentences of A4 and A5 for the final word have to be built with them, and so has the start of RI after a win.
- `gain` and a finished `mechanism` on a GPU with this code; NCCL on four GPUs; anything on the real images.

## Order of work for the lead
1. Accept or change `AMENDMENT_1.md`. 2. Someone who did not write it reads the change in `local.py`. 3. Commit, copy into `code/x11`, compare the digest. 4. `shuffled`, `planted`, `gain`, `measure`, `mechanism`; results made with the old code are refused by the later parts. 5. Report to the owner after Stage 1; ask him before Stage 2 if the program prints the question.

# After the review of Amendment 1 (lead, 2026-12-23, night)
`REVIEW_amendment_1.md` had two blocking points; both are taken over, with the smaller ones. `AMENDMENT_1.md` is accepted in this form.
- **A5 can never end in FAILS.** `stage1.measure` hands `proven` on to `mechanism`; a measure that did not pass its rule and gets ABSENT carries the sentence "We could not measure the coupling well enough." The reviewer's cure took a missing mark for "passed"; it is now read strictly, so a lost mark stops the program. The cure had not been run through the chain test, whose handmade summary lacks the mark; the test now has it and checks that 1b knows which measure passed.
- **A breakdown inside a single round** gives no number for that arm and H (`rounds.one_round`); an H without a number for random groups cannot decide; without one for coupling groups the word is "not resolved".
- New tests in `stage1_test.py` (`words`, `rounds`, `chain`) and five new planted faults, 87 in all; two old ones follow the changed lines.
- Read by the lead line by line: `local.py`, `engine.py`, `rounds.py`, `stage1.py`, `cost.py`, `grouping.py`, `leaders.py`, `coupling.py`. No fault found.
- For Stages 2 to 5 (not built): "went on under A5" must reach the final word there too.
- **Checks on the final code** (digest `487ba6d78afb20ad`, ilab2, `results/x11/a1/`): `checks.py all`, `reference.py all`, `stage1_test.py all` pass; `faults.py`: 87 of 87 noticed (1 + 10 + 31 + 24 + 21). In the first round one new fault was not noticed (an H without random groups may decide): the new test was too weak, it now also breaks the first H of the list; no engine code was changed for it.

# Stage 2 and 4 programs (2026-12-24, 00:00 to 01:45 EST)
`code/x11/stage2.py` (SPEC section 9 steps 1 to 7; training and scoring of section 11; Amendment 1 A4) and `code/x11/stage2_test.py`. The statistics, words and sentences are in `marks.py`, by another builder; the format between the two stands at the top of `stage2.py`. No file of the code digest `487ba6d78afb20ad` was changed. **Nothing ran on the real images, and no t10k file was opened.** The race (Stages 3 and 5, step 8) is not built.

## How to run
On the cluster, from `code/ra`, one part after the other: `sbatch -J x11_PART -t 01:00:00 gpu.sbatch python ../x11/stage2.py PART real`. Exit 3 means time is up: the same command goes on. Exit 4 means refused, with the reason. Every part prints what comes next. Only one job at a time can work on a part.

| Part | What | Runs |
|---|---|---:|
| `ordinary` | step 1, 3,900 u each | 46 to 49 |
| `target` | edge of ordinary training's grid, then T_A, T_B, W | 0 to 8 |
| `tune` | step 3: CP, R1, LY, LS | 180 |
| `edges` | step 5 for these arms, then step 6 | with `target` and `more` at most 28 |
| `more` | step 4: R2, CP0, R0, and their edges | 45 |
| `freeze` | `freeze.1.json`, no GPU. **Commit it before `final`** | 0 |
| `final` | seeds 101 up; prints no result | 160 to 280 |
| `more_final` | RI, only if CP meets the work part of WORKS | 0 or 20 |
| `models` | list with hashes. **Commit it before `score`.** Stops here if the race has to come first | 0 |
| `score` | test images, once | 0 |
| `words` | marks and sentences, may be repeated | 0 |

If step 6 finds no lower target, the test ends in `edges` (exit 1), and `words` gives the words without any final run. Needs `results/x11/stage1/measure.1.json` beside it (it is there on the cluster, not on the owner's Mac). Read there without running anything: it has the fields the program reads; both measures at 4 times the size, left out from 5,000 u on, `proven`, code `487ba6d78afb20ad`.

**Digest.** A part refuses rows and earlier parts of other code. The digest is that of the engine plus that of `stage2.py`, so **after `ordinary` has begun, `stage2.py` must not be changed by one letter**. `marks.py` is fixed at `freeze`: a later change is refused by `final` and everything after it.

## Choices where the SPEC leaves something open
S1. **`edges` runs before `more`.** Step 4 needs the chosen version and the H of CP and R1, and step 5 can change both.
S2. Ordinary training's edges are run before T and W are fixed, because T and W rest on its best setting. They are ranked at the T known until then.
S3. Next values: rate 1e-4 and 1e-2 (group arms, LS), 6.25e-5 and 1.6e-2 (OR); batch 32 and 32,768; H 2 and 512 (from the SPEC). The fixed factors of CP0 and R0 and the three forms of LS are not grids and get no next value.
S4. A next value runs with the rest of the best setting, on seed 1, and goes on to seeds 2 to 4 only by the rule of its arm (best 2 of its version; OR and LS best 6). "Best" is the best setting with four seeds.
S5. Edges are tried for CP in the chosen version only; for R1 in the chosen version **and** in R1's own best version (R1b). So R1 can get more than CP, never less by this rule.
S6. **Reserve:** 12 of the 40 stay back for step 8, 28 are for edges, whether or not a race is still possible. Order: rate of R1, R1b, LS, CP; then H of the same; then LY; then in `more` R2 (rate, H), R0, CP0. CP always leaves 4 runs for R2's rate. All rates of the arms that count fit (8 for OR + 5 x 4 = 28), H only if something is left. A value that does not fit is not run and is named "NOT ADDED" in every summary up to the freeze.
S7. Step 6 is judged after the edges, on CP's best setting of every version. "The halves agreed" is taken from the means over the four seeds at each measuring point, with the rule of Stage 1c; a point without a measurement does not agree; one left out is counted apart.
S8. A lower target is tested with the settings, version and averaging time that are best **at that target**. No new runs are made there. T_B falls by the same 0.5 or 1.0 points.
S9. T_B is made from the setting and averaging time that are most accurate on dev-A; its number is the mean over the seeds of the best dev-B accuracy.
S10. In step 2 a miss of ordinary training counts 3,900 u (its budget there), afterwards W. Its runs are not repeated at W; a run that would have reached T between 3,900 u and W counts as a miss.
S11. If all runs of an arm miss T on seed 1, the tie rule decides, so accuracy chooses the settings that go on. This follows from the SPEC and is likely on the real images, if Stage 1 is a guide.
S12. The point from which measurements are left out holds for every arm of a version: R1, R0 and RI then keep their groups too, as CP does.
S13. **dev-B:** development rows do not contain dev-B numbers. The one exception is `best_devB` in the rows of ordinary training, read by `target` alone.
S14. The number of final seeds comes from `marks.seeds_needed`, given all settings with four seeds at the target in force; between 20 and 40, more than 20 only for CP, R1, R1b, R2, OR.
S15. RI is for the report only: no model is kept, no test score.
S16. The kept model is the averaged net with the best dev-A accuracy within W, at the averaging time of the arm. `models` computes its dev-A accuracy again and refuses a difference above 0.1 points.
S17. If `score` is cut off after the test images were opened, a second try is refused and the lead has to decide. The scaling is compared before a test file is read.
S18. The race stop: if CP meets the work part at the full target, `models` refuses until `race_settings.1.json` exists with `"models": {name: {seed, file, sha256, devA}}` (empty if no 4 GPUs came free in 14 days). The name must read `ARM seed S`.

## Seconds per run and hours
Job 2105428, A4500, made-up images, real width, 1,500 u, 4 times the draws, with scoring every 0.5% of the budget; `took` includes scoring and start. The training part of the code has not changed since (`stage2.py` was `d786b5a1bf5d2ada` then).

| Run | seconds in all / training | Run | seconds in all / training |
|---|---:|---|---:|
| OR batch 128 | 11.7 / 9.1 | CP V3 H 8 | 13.7 / 8.1 |
| OR batch 512 | 7.7 / 5.0 | CP V3 H 32 | 9.1 / 6.7 |
| OR batch 2,048 | 6.9 / 4.0 | CP V3 H 128 | 9.1 / 7.5 |
| OR batch 8,192 | 6.7 / 3.8 | LS H 8, batch 128 | 20.6 / 10.3 |
| CP V1 H 8 | 9.5 / 5.8 | LS H 32, batch 128 | 12.1 / 9.4 |
| CP V1 H 32 | 7.1 / 5.3 | LS H 32, batch 512 | 6.0 / 5.1 |
| CP V1 H 128 | 7.2 / 6.0 | R1 V2 H 8 | 14.7 / 8.2 |
| CP V2 H 8 | 13.8 / 7.8 | R2 V2 H 8 | 15.1 / 8.7 |
| CP V2 H 32 | 9.3 / 6.8 | LY V1 H 32 | 6.5 / 4.9 |
| CP V2 H 128 | 8.9 / 7.4 | LY V2 H 8 | 10.8 / 5.5 |

Next values, which the edges may ask for: CP V2 H 2 20.4 / 10.6; CP H 512 6.1 to 8.6 / 5.4 to 7.7, 7.7 GB (all others at most 3.6 GB); OR batch 32 27.8 / 25.1; batch 32,768 5.4 / 3.8. One run at 5,000 u (CP V2 H 32): 29.1 / 23.0. The sum rule used below gives 28.3 for it.

**New estimate, calculated from these seconds** (training grows with W; at most 200 scorings a run; the final arms taken at the slow end, H 8 and batch 128):

| GPU hours at W = | 4,000 | 5,000 | 7,000 | 10,000 |
|---|---:|---:|---:|---:|
| `ordinary` and `target` | 0.4 | 0.4 | 0.4 | 0.4 |
| `tune`, `edges`, `more` | 1.7 | 2.0 | 2.8 | 3.8 |
| `final`, 9 arms x 20 seeds | 1.7 | 2.0 | 2.5 | 3.4 |
| **Sum** | **3.8** | **4.5** | **5.7** | **7.6** |
| extra, if 40 seeds are needed | 0.9 | 1.0 | 1.4 | 1.8 |
| extra, RI after a win | 0.2 | 0.2 | 0.3 | 0.4 |

The SPEC has 13.1 + 7.5 = 20.6 for the same, and 4.2 for the extra seeds. Not in the table: more edge runs at H 2 or batch 32 than the average, waiting, repeats, `models` and `score` (not timed on a GPU). The freeze prints the hours again, from the real runs.
Job 2105428 used 0.090 GPU hours (5 min 24 s); it is in `GPU_HOURS.md` now.
**Disk** (calculated, 39.4 MB a model): 7.1 GB for 180 models, 11.0 GB for 280. The quota had 65 of 100 GB in use on 2026-12-24.

## Checks (Mac, CPU, made-up images)
- On the delivered `stage2.py` (sha256 `4312b335c4b1665a...`) and `marks.py` (`95e47abe7c71d7b6...`): `stage2_test.py rules`, `whole`, `refusals`, `files` pass (8 s together); `chain` passes (4.5 minutes); `faults`: 41 of 41 planted faults noticed (about 3.5 minutes).
- `rules`: ranking, target, step 6, on curves written by hand. `whole`: all parts at the real grid with a trainer that only pretends, so every choice and every count of runs is known beforehand. `refusals`: every refusal in `stage2.py` is provoked at least once (the one of the race stop in `whole` and `chain`). `chain`: real training of a tiny net through all parts; a copy interrupted in every part gives the same numbers; a copy whose dev-B images are noise makes the same choices up to the freeze, so tuning does not use dev-B; a net destroyed on purpose gives a row by the rule of A3. `files`: every call for a t10k file outside the scoring raises.
- The numbers that `chain` prints come from tiny nets, a changed target (5 points below the best) and a forced win, and say nothing about coupling.
- Two things went wrong on the way and are worth knowing. (1) The first form of the reserve could give R1 two values and leave CP none; replaced by S6. (2) One run of `chain` stopped at `final` in the interrupted copy. `marks.py` was saved by its builder while the check ran, and `final` refuses that; the check did not print the refusal then, so this is concluded from the times. The next run, with `marks.py` at rest, passed. The check now prints the reason.

## Not tested
- Any part of `stage2.py` as a whole on a GPU: only single runs were, for the seconds. The chain ran on the CPU with a net of width 32.
- `test_images` on the true files: only on made-up files of the same form. It cannot be tried before the one scoring.
- The race stop with real race models; the hours of `models` and `score`.
- Whether the settings in `edges` are the ones that will be needed: on made-up images the best values lay at the edge for almost every arm and 7 next values did not fit into the reserve.

## For the lead
1. May the 12 runs kept for step 8 go to the edges if step 6 has ended the race? The program does not do it.
2. If the reserve is used up before CP's next H: accept it, or raise the reserve for all arms before `tune`? Now it is only named.
3. Leaving out measurements from 5,000 u on matters only if W is close to 10,000, because the last one is due at half of W (made at the next start of a round). Then a loss of coupling groups can end as UNCLEAR in place of FAILS: in step 6 for all CP runs, in the final runs only if the target is reached after that point. It can never help towards WORKS.
4. S1, S2 and S10 change the order or the counting in the open parts of the SPEC; please accept them before `ordinary`.

## Repair after the two reviews (stage2.py and marks.py, 2026-12-24)
One line per finding is in `REPAIR_stage2.md`. The frozen files are unchanged. **These readings replace the ones above:**
- **S5, S6 (reserve).** First the next rate of R1, R1b, LS and CP; with OR (8 runs) and R2 these always fit into the 28. Then the next H for all of R1, R1b, LS, CP **and** R2 that ask for it, or for none of them. LY comes last, then R0 and CP0 in `more`. If nobody else asked for an H and R2 does not fit, R2 alone goes without; that is named too. Best settings at the edge whose next value was never run stand in the plan (`untried`) and beside the final word.
- **S4 (ordinary training).** A next value also goes on to seeds 2 to 4 if it is the most accurate one, because the target rests on it.
- **S7 (halves in step 6).** The rule is now `marks.measured_well`, the same as for the final runs: judged is every point with a number; two points passed in one long round are one measurement; nothing measured, or no run that got to the last point, means "do not agree"; if only some runs broke down, the others decide.
- **`more` at a lower target.** What goes on is chosen at the full target, as in `tune`. The lower target only ranks the finished runs.
- **S16 (models).** The file name holds the first 12 digits of its hash. If two jobs train the same run, an extra file can be left over; nothing reads it.
- **S17 (one scoring).** The mark file is created before the images are read and can be created only once.
- **S18 (race models).** The name must read `ARM race seed S`, with the seed of the model. `ARM seed S` is refused.
- **`words`** refuses a changed `marks.py` and a changed freeze file. If the test ended in `edges`, `marks.py` is fixed from there on.
- **A5** holds for the speed word after a race too: UNCLEAR with the reason, never FAILS.
- **Printed now:** broken-down development runs beside a speed FAILS of step 9.6; the share of images stopped by the floor per arm (CP0 and R0 have none: the engine does not store it for them); hours of unfinished parts in the sum.
- **The 40-hour cap is not checked by a program.** `freeze` prints its projection; add it to `GPU_HOURS.md` by hand before `final`.

`stage2_test.py faults` (81, about 4.5 minutes) and `marks_test.py faults` (30, about 1 minute) put known faults into copies, two at a time. All are noticed. Hashes, all results and the questions for the lead are in `REPAIR_stage2.md`.
