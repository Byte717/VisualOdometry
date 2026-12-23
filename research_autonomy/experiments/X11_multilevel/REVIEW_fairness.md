# Review of the X11 plan: fairness, statistics, implementation

Date 2026-12-23. Independent reviewer; I did not write the plan. Read: the owner's message, `PLAN.md`, `SPEC.md`, `PRIOR_WORK.md`, `design_mechanism.md`, `design_speed.md`.
**Nothing was trained, timed or downloaded.** I only did arithmetic and small random-number simulations of the marking rules on the Mac, with plain Python. I searched no papers, so I say nothing about novelty.

**Verdict: not ready yet.** The design is careful and mostly fair. Seven points must be fixed first. All seven are changes to the text of the plan; none needs a new design, and the hours still fit under the 40-hour cap, though tightly.

## 1. What I recomputed, and it holds

| Item | Result |
|---|---|
| Size and unit cost | 9.86 M weights, 39.4 MB, 13.9 billion multiply-adds per u: right |
| Step costs | exact 0.727 u, cut 0.199 u, pool 0.159 u, leaders 1.8 and 3.3 u; cut groups 1.49 to 1.84 u in total, exact groups 2.97 to 3.32 u; at most 1.375 times one GPU: right |
| Updates that must be saved against local SGD | 33 to 46%: right |
| Bytes | 59.1 MB and 29.6 MB per GPU, 12.6 KB per moved unit: right |
| Planted quadratic | condition numbers 1.76 and 37, 4 and 86 cycles: right. In 25 random partitions I got 88 to 97 cycles, so random is no better than "split evenly" here. `design_mechanism.md` 1b says the true gap is smaller; for this example it is not |
| Runs and hours | 46 + 180 + 45 = 271 tuning runs; 12.5 h, 6.7 h, sum 28.7 h; worst case 32.8 h: right. The 2.5 minutes per run is a guess, and the plan says so |
| Power table of section 11 | reproduced within 2 points |
| WORKS and FAILS at the same time? | Not possible inside question 1 or inside question 2. The gaps are elsewhere (point 7) |

**A worry that did not hold.** I feared that lucky tuning alone could give WORKS (coupling gets a good setting, random a bad one). I simulated the two-step tuning with an idea that does nothing (made-up tuning landscapes). False WORKS came in 0.5 to 2.6% of cases. That is acceptable. The same simulation shows that tuning luck costs power: at a true factor of 1.20, WORKS comes in about 80 to 93% of cases, not 86 to 99%, and FAILS in 1 to 7%, not 0%.

## 2. Blocking

**B1. One "code check" fails by chance, and it cannot be computed when it is due.** Section 8, Stage 1a: the real net with a shuffled coupling matrix must give a work ratio to R1 within 0.95 to 1.05.
- With the plan's own spread (0.15 to 0.25) and 5 seeds, correct code passes only 54% or 35% of the time (calc). It fails three times in a row in 10% or 28% of cases. Then everything stops as "our implementation did not pass its own checks", although nothing is wrong. It also invites "repairs" of correct code.
- "Work to target" needs the target T, which is fixed only in Stage 2. The number of seeds is not given, and the runs are not in the hours. The planted network has the same gap: no target, no learning rate, no budget.
- **Change:** make the shuffled-matrix item an exact check (same sizes, same cost, same bytes, share of the *true* coupling inside groups equal to random). If a work ratio is wanted, report it without a stop. For the planted network, fix now: its own target rule, 3 learning rates per arm and H, the seeds, the hours.

**B2. The coupling measure may be mostly noise later in training, and FAILS would then blame the network.** V1 and V2 use 8,192 random image pairs, with labels drawn from the model.
- Late in training most images give almost no gradient. If a share f of the images carries it, only about 8,192 x f^2 pairs count. For f = 0.06 (my assumption) that is about 30 pairs. Unrelated units then show a chance coupling of about 0.18, and the leading eigenvectors follow those 30 pairs unless the real gap between inside and outside is above about 0.14 (my estimate).
- Check 4 of Stage 0 uses tiny nets at an unstated point of training. The planted nets do not test late training either. Stage 1b looks at the real net, but nothing is repaired from it.
- Low clumpiness on held-out images can mean "no groups there" or "too noisy to see them". The fixed sentence "The coupling found here was too even for any grouping to matter" claims the first. That could be false.
- **Change:** (a) before Stage 2, on the real net at all four save points, compare q from two halves of the images, and compare q with exact blocks for 64 units; (b) fix a ladder now: if the two halves disagree, use better pairs (drawn in proportion to the size of the output error and reweighted, or all 10 classes instead of one drawn label), then up to 4 times more pairs, charged; (c) allow the "too even" sentence only if the two halves agree; otherwise write "we could not measure the coupling well enough" and mark grouping UNCLEAR.

**B3. The version is picked for coupling, and random's best version can be left out.** Section 6 adds random's better version only if it beats coupling's best. Example: coupling is best in V2, random is best in V3 and only 5% behind it, random in V2 is 12% behind. The final test then compares with V2 random and can say WORKS, although the gap to the best random groups is 5%.
- **Change:** R1 in its own best version always joins the final when that version differs from the chosen one, must be beaten too, and gets the same number of seeds (including the extra ones above 20). Cost 0.8 h, or 1.7 h with 40 seeds.

**B4. "Best setting" is not defined, and that can weaken the rivals.** Section 9 ranks ordinary training before T exists, and does not say by what. If it is ranked by accuracy, faster settings with a slightly lower peak drop out after one seed. Then W_OR, the one-GPU rival and data-parallel are all too slow, and a speed WORKS would be false. "Best" is also open for local SGD and the groups.
- **Change:** one rule for all arms. T comes from the setting with the highest mean dev-A accuracy. Every ranking on seed 1 and every final choice is by **lowest work to target** (on seed 1 with a provisional target: best seed-1 accuracy of ordinary training minus 0.3). W_OR is the work of the setting with the least work. For ordinary training keep the fastest setting of each batch size, because data-parallel needs the large batches.

**B5. The race is not even, and its clock is not defined.**
- Section 10 picks the settings of ordinary, data-parallel and local SGD by fewest **seconds**. Coupling keeps the setting with the least counted **work**. That handicaps the owner's idea.
- With the plan's own assumed speeds, reaching the target takes about 1 to 4 seconds on 4 GPUs (calc, if W_OR is 500 to 2,000 u). A 10% margin is then 0.1 to 0.4 seconds. Warm-up of the GPU, the scoring breaks, or an eigenvector and swap step on the CPU could decide the race alone. The plan does not say whether scoring, start-up or first-step delays are on the clock.
- **Change:** choose race settings for every arm (coupling and random too) by seconds to T_A with the same rule. Write the clock rule now: the same untimed warm-up steps for all; the clock stops during scoring for all; coupling, grouping, moving Adam's averages, leaders and merging are on the clock. Run the grouping on the GPU, time it in Stage 3 and report it as its own line, so a FAILS caused only by slow grouping code is visible. Use 20 seeds in the race; they fit in the 4 hours if one run with its start-up takes at most 36 seconds (calc). With 10 seeds and no true gap, 40 to 66% of races end UNCLEAR (calc).

**B6. "The test images are used once, at the end" does not fit the race.** The test images are scored after Stage 4, because the grouping mark needs them. The race comes later, partly with other settings, and its mark also needs "test accuracy not worse than OR".
- **Change:** fix all final and race settings before the scoring, and train every model that needs a test score before the single scoring (race settings that differ from the Stage 4 settings are trained in turn on one GPU on the same seeds; the gap to OR uses OR's race setting). In the race itself use dev-B only. If that is not wanted, tell the owner plainly that the test images are used twice.

**B7. Not every outcome gets exactly one word.** Cases with no word, two words or a conflict:
1. `PLAN.md` says speed FAILS if "accuracy is not equal". `SPEC.md` says FAILS only if accuracy is shown to be worse, otherwise UNCLEAR. The same result gets two words.
2. Coupling misses T in tuning (9.6, speed FAILS), then the 40-hour cap is reached: FAILS and UNCLEAR both apply. A stopped test would be called FAILS, which the owner forbade.
3. In 9.6, grouping WORKS at the lower target: is the race run or not?
4. Stage 3 shows that real and simulated weights do not agree: no rule.
5. Four free GPUs never appear, or the owner says stop after the planted net or the time projection: no word.
6. V1 is chosen: speed is "excluded" on paper. Is it raced, or marked by calculation?
7. "2 in 20" is not defined for 21 to 40 seeds.
- **Change:** put this order in the plan, first match wins.
  - *Grouping:* stopped before the end -> "stopped, not finished" (counts as UNCLEAR); a check still fails, or the parallel run disagrees with the simulated one after two repairs -> UNCLEAR; WORKS rule; FAILS rule; else UNCLEAR. Misses allowed: 10% of the seeds, rounded down.
  - *Speed:* 9.6 -> FAILS, "did not reach the target within the budget", no race; grouping not WORKS -> "not tested"; stopped, no 4 GPUs, disagreement or drift twice -> UNCLEAR; WORKS rule; FAILS rule; else UNCLEAR. A mark is never given by calculation, so V1 is raced as well or speed is "not tested".
  - *One word:* a stop at the cap or by the owner comes first ("stopped, not finished"); then FAILS if either is FAILS; then UNCLEAR if either is UNCLEAR; else WORKS. **Always print both words beside it**, so that "grouping WORKS, speed FAILS" is never hidden behind one FAILS.
  - Make the sentence in `PLAN.md` the same: accuracy *shown to be worse* by more than 0.3 is FAILS, *not shown to be equal* is UNCLEAR.

## 3. Minor

1. **V1, the owner's own wording, will probably drop out by cost.** It costs about 1.8 times as much per update as V2 (calc), and the choice is by work. Say so in `PLAN.md`. Report random / coupling on the development seeds for all three versions. If another version showed a gap, the FAILS message must say it.
2. **Same setting on both sides.** Also report coupling against random at coupling's own rate and H. The four development seeds give this for free where both were run.
3. **Weight averaging is uneven.** With a time constant of 100 u, the newest entry gets 85% of the weight for groups at H = 128, 41% at H = 32, and 27% for ordinary training. Long rounds get almost no averaging. Keep three averages (30, 100, 300 u) in every run and choose one per arm on development seeds; this needs no extra training.
4. **Dead units.** A ReLU unit that never fires has K_i = 0, so q is 0/0. Define q = 0, count dead units per group, and apply the 95% check to live units only.
5. **Edges.** The rule for adding a value at the edge of the grid covers the rate only. Do the same for H (8 and 128). Group arms cannot choose their batch size while rivals can; list this as a known handicap of the groups.
6. **Stage 3 blocks Stage 4 without need.** The grouping answer needs no 4 GPUs. If no node has 4 free GPUs, let Stage 4 go first.
7. **Say that most groups are simulated.** `PLAN.md` should state that in tuning and in the final seeds the four groups run one after another on one GPU (same mathematics), and that real parallel training happens only in the clock check and the race.
8. **Say that the power is a guess.** "A true 20% saving would very likely be seen" depends on an assumed spread between seeds. With tuning luck it is about 80 to 93% (my simulation, made-up landscapes). The table's 1.20 is "random needs 20% more", which is a saving of 17%.
9. **Layer groups.** If layer groups beat coupling, the WORKS sentence must say so. The owner asked for all three.
10. **Charge the work that is really done.** The 14 to 15 u for block coupling counts only half of a symmetric product. A normal GPU product does all of it, about 25 u.
11. **Adam's arithmetic is not "all small and alike" on the clock.** In local SGD every GPU updates all 9.86 M weights each step, in groups only a quarter. By my estimate that is about 0.5 ms against 0.1 ms, a point in favour of the groups. The clock will catch it; correct the sentence in section 4.
12. **Fallback targets** (T - 0.5, T - 1.0) are reached early, where the shared start and the averaging lag push every ratio towards 1. If they are used, report the ratio without the start phase beside the marked one.
13. **Runs that miss the target** count with W, which makes the measured spread look smaller. When fixing the number of seeds, leave such settings out of the spread.
14. The shared Python environment named in the project rules (`/Users/Shared/Code/Globals/globalEnv`) is missing on this Mac. I used the system Python without installing anything. It matters for any later plotting or scoring on the Mac.

## 4. My two questions, answered

- **Could WORKS come out although the idea does nothing?** For grouping: hardly by chance (0 to 3%), but yes through B3. For speed: yes through B4. Coupling cost is charged, random gets the same tuning effort, and both random arms must be beaten; these parts are fair. Leaders doing all the work would show in the runs without leaders, and random groups get the same leader step.
- **Could FAILS come out although the idea is right?** Yes, mainly through B2 (noisy coupling) and B5 (coupling's race setting and slow grouping code). B1 could end the work for no reason. The positive control is there and is good, but it is tested on an easier case than late training on the real net.

**Hours after these changes** (calc from the plan's 2.5 minutes per run; I assume 1.5 h more for the planted network and up to four arms whose race setting differs): about 31 to 34 h expected, about 38 h in the worst case. The 40-hour cap can stay, but it is tight. If the five timed runs of Stage 0 are slower than 2.5 minutes, ask the owner before Stage 2.
