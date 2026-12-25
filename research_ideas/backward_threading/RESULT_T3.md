# RESULT T3: pointer chasing (positive control for loops), extrapolation, a small CNN

Group T3, 2026-12-24. SPEC.md section T3. **Repaired after review round 1** (section 9; review:
`verify/T3_r1/REVIEW.md`), with the round-2 corrections in section 10 (`verify/T3_r2/REVIEW.md`). Every result number below is printed by `code/t3_analyze.py` (rerun:
`cd code && OMP_NUM_THREADS=1 ~/.venvs/orin/bin/python t3_analyze.py --figs`; saved output:
`logs/t3_analyze.log`). Exceptions, taken from the logs named where they appear: exit codes, the built-in check
tolerances of sections 2.2 and 2.4, the timings in deviation 1, and the CNN layer sizes in deviation 7. The
RESULT before the repair is kept as `logs/RESULT_T3_before_r1.md`, its analysis output as
`logs/t3_analyze_before_r1.log`, and the old analysis script as `code/superseded_t3_r0/t3_analyze.py`.
CPU only, Apple M5, on a machine shared with the other groups.

## Summary
- **HT8 (primary).** Loop minus a plain net with about the same parameters, width 64, seeds 0-9. The repaired
  run follows the SPEC: stage 1 at Adam 0.001 / 20,000 steps.
  - K = 3: **WORKS**, +0.65 [+0.46, +0.86], 10/10. The picked loop (`mlp_12_T4`) is at 100.00% test on every
    seed. Fresh seeds 10-19: +0.80, WORKS.
  - K = 4: **FAILS** as recorded, -2.26 [-2.64, -1.89], 0/10, but **not determined by the protocol** (review
    round 2, section 10). Stage 1 picked `lin_23_T2`. It scores 89.87%; the 6-layer plain net with about the
    same parameters (+0.3%) scores 92.13%. Fresh seeds: -2.66, FAILS. The pick is a near-tie that float rounding
    decides: an equally faithful unstacked run of the same protocol picks `mlp_34_T2`, and then HT8 at K = 4
    WORKS on seeds 0-9 (+1.01 [+0.60, +1.44], 10/10) and is UNCLEAR on fresh seeds (+0.67).
  - K = 2: **FAILS**, +0.06 [-0.01, +0.16]. Every arm's mean is 99.94-100.00% (single seeds down to 99.60%). This
    was the prediction.
- **Before the repair** (stage 1 cut to 5,000 steps; pick `mlp_12_T2` at every K): K = 3 WORKS (+0.63),
  K = 4 UNCLEAR (+0.60), K = 2 FAILS. So the repair changes one primary mark: K = 4 goes from UNCLEAR to FAILS.
- **The K = 4 mark rests on a near-tie in stage 1.** The top three stage-1 configurations at K = 4 are within 85 of
  15,000 val answers. An exploratory check (decided after seeing the primary result) ran HT8 for each:
  `lin_23_T2` FAILS (-2.26), `mlp_12_T2` UNCLEAR (+0.60), `mlp_12_T5` UNCLEAR (+0.94 [-3.52, +5.62]). The
  reviewer ran the same stage 1 with 6 instead of 9 nets per stack and got `mlp_12_T5` as the pick. The round-2
  reviewer ran three more near-tied configurations: two of them WORK on seeds 0-9 (`mlp_23_T2` +1.26,
  `mlp_34_T2` +1.34), none on fresh seeds 10-19. Of the six near-tied configurations, `lin_23_T2` is the only
  FAILS. Fair summary: at K = 4 some looped nets beat the parameter-matched plain net by about +1 point on seeds
  0-9, none is confirmed on fresh seeds, and the recorded pick is worse than the plain net. K = 3 is robust: the
  top three configurations give WORKS on seeds 0-9 (rank 2, `lin_14_T3`, is UNCLEAR on seeds 10-19, +0.42).
- **Against the 5-layer plain net** (`sc-plain-same`, fewer parameters than the loop): K = 3 +0.41 [+0.32, +0.51]
  (UNCLEAR; fresh seeds +0.53, WORKS); K = 4 -2.67 (FAILS). At K = 4 every plain net beats the recorded pick
  `lin_23_T2` (this does not hold for the near-tied `mlp` configurations; section 10).
- **`mlp_12_T5` at K = 4 is bimodal** (exploratory): exactly 100.00% test on 4 of 10 seeds (0-9) and 5 of 10
  (10-19); the other seeds score 84.34-88.94%. The best width-64 plain net at K = 4 in the T3 records (140 runs)
  scores 93.88%. (At width 128 plain nets reach 98.65-99.01% on average, best single run 99.40%; 180 plain
  K = 4 runs in all.)
- **Extrapolation (exploratory, unchanged).** Train on K = 1-3; the loop runs T = K passes; test on unseen
  K = 4, 5, 6. Loop: 88.7%, 83.0%, 78.3%. Plain nets: 10.8-47.1%. Majority class: about 17%.
- **CNN (exploratory, unchanged).** Every zero-shot loop HURTS (30 of 30 cells). Fine-tuning with a loop vs plain
  fine-tuning FAILS (-0.11); both arms are essentially the untouched base net. Loop from scratch vs a CNN with equal
  parameters is UNCLEAR (-0.22, 5 seeds).

## 0. Symbols
- Pointer task: n = 6 nodes; pi is a random map from nodes to nodes with no self-loops; s is a start node;
  K is the number of hops; the label is pi^K(s) (6 classes). Input: one-hot rows of pi (36 numbers) and
  one-hot s (6), so d_in = 42 (50 with the one-hot K used in the extrapolation part).
- w = hidden width. Every base net has L = 5 hidden layers: `common.MLP(d_in, [w]*5, 6, seed=s)`.
- Thread (i, j), i < j: the output of hidden layer j goes back into the input of hidden layer i, and layers
  i..j run again. T = number of passes (T = 1 is the plain net). Variants: `rep` (layer i gets z), `add`
  (u + alpha z), `lin` (u + F z), `mlp` (u + G2 relu(G1 z + c1) + c2). Here u = the input of layer i in
  pass 1 and z = the output of layer j in the previous pass. p = number of path layers (rep/add 0, lin 1,
  mlp 2).
- A configuration name like `mlp_12_T4` means variant mlp, i = 1, j = 2, T = 4. `plain_dN` = plain MLP with
  N hidden layers of width w.
- Arms: `sc-loop` (looped net trained from scratch); `sc-plain-same` (5 hidden layers); `sc-plain-param`
  (5 + round(path parameters / (w^2 + w)) hidden layers); `sc-plain-flop` (for i >= 2: 5 + (T - 1)(j - i + 1 + p)
  hidden layers, which matches the loop's MACs exactly; for i = 1: the depth whose MACs are closest to the loop's).
- Protocols. **s1-20k** (repaired primary): stage 1 at Adam 0.001 / 20,000 steps, as the SPEC says.
  **s1-5k** (first run): stage 1 at Adam 0.001 / 5,000 steps (a deviation, now repaired).
- "x of 15,000": correct val answers summed over the 3 tuning seeds (5,000 val examples each). Picks use these
  exact counts.
- c: extra passes in the extrapolation part, T = K + c.
- d: per-seed paired difference in test accuracy, in points: d = 100 x (accuracy of the first arm minus
  accuracy of the second arm). Pairs share the seed, so they share the data, the init seed and the training
  stream.
- CI: 95% percentile bootstrap over seeds (10,000 resamples, `common.paired_ci`). wins/n = number of seeds with
  d > 0 out of n.
- Marks (SPEC section 0): WORKS if mean d >= +0.5 and the CI lower end > 0; FAILS if the CI upper end < +0.5;
  UNCLEAR otherwise; HURTS (zero-shot) if the mean drop >= 0.5 points and the CI of the drop excludes 0.
- MACs: multiply-accumulates of all linear maps (convolutions included) per example. Training MACs =
  3 x MACs x batch x steps. Parameters: all stored numbers.
- Majority-class rate: share of the most frequent label in a test set, i.e. the accuracy of always guessing
  that label.
- Run vs row: a stage-2 run writes two rows (its 5,000-step and its 20,000-step state). Divergences are given
  as runs, with rows where they differ.

## 1. Commands, code identities, exit statuses
All Python runs used `cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ...`.

First run:
| step | command | log | exit |
|---|---|---|---|
| frozen tests | `test_tcommon.py` | (terminal) | 0, ALL PASS |
| stacked-training checks | `t3_test.py` | `logs/t3_test.log` | 0, ALL PASS |
| stage 1, first attempt | `t3_pointer.py stage1 --width 64 --steps 20000 --shard {0,1} --nshards 2` | `logs/t3_s1_w64_shard{0,1}.log` | 143 (stopped by me after 4 configs) |
| stage 1 at 5,000 steps | `t3_pointer.py stage1 --width 64 --steps 5000 --shard {0,1} --nshards 2` | `logs/t3_s1_w64_5k_shard{0,1}.log` | 0, 0 |
| stage 2 + final, width 64 | `t3_pointer.py stage2/final --width 64 --Ks {3,2,4} --s1steps 5000` (via `t3_pipeline.sh A/B`) | `logs/t3_s2_w64_K*.log`, `logs/t3_final_w64_K*.log` | 0 (all 6) |
| stage 2 + final, width 128 | `t3_pointer.py stage2/final --width 128 --Ks 3,4,2 --s1steps 5000 --pick-width 64` | `logs/t3_s2_w128.log`, `logs/t3_final_w128.log` | 0, 0 |
| exploratory alt arm | `t3_pointer_alt.py --Ks 3,4,2` | `logs/t3_pointer_alt.log` | 0 |
| fresh seeds 10-19 | `t3_pointer_fresh.py --Ks 3,4` | `logs/t3_pointer_fresh.log` | 0 |
| extrapolation | `t3_extrap.py all` | `logs/t3_extrap.log` | 0 |
| CNN | `t3_cnn.py all` (runs `check` first) | `logs/t3_cnn.log` | 0 |
| smoke tests | tiny grids into `results/t3_smoke_*.jsonl` (not analysed) | `logs/t3_smoke_*.log` | pointer 0, extrap 0, CNN 1 then 0 (see 2.4) |
| CNN float64 diagnostic | `t3_cnn_float64_diag.py` | `logs/t3_cnn_float64_diag.log` | 0 |

Repair round 1 (section 9):
| step | command | log | exit |
|---|---|---|---|
| SPEC stage 1 (B1) | `t3_r1_stage1.py --shard {0,1} --nshards 2` | `logs/t3_r1_s1_shard{0,1}.log` | 0, 0 |
| picks | `t3_r1.py pick --Ks 2,3,4` | `logs/t3_r1_pick.log` | 0 |
| stage 2, seeds 0-9, seeds 10-19 (B1); depth-8 plain-flop for the first-run pick (B2) | `bash t3_r1_pipeline.sh A` and `B` (runs `t3_r1.py stage2/final/fresh --Ks K` and `t3_r1.py d8 --Ks 3,4,2`) | `logs/t3_r1_{s2,final,fresh}_K*.log`, `logs/t3_r1_d8.log`, `logs/t3_r1_pipeline_{A,B}.log` | 0 (all 9 steps) |
| exploratory rank check | `t3_r1.py rank --Ks 3` and `--Ks 4` | `logs/t3_r1_rank_K{3,4}.log` | 0, 0 |
| B2, width 128 and extrapolation | `t3_r1_extra.py w128` and `t3_r1_extra.py extrap` | `logs/t3_r1_extra_{w128,extrap}.log` | 0, 0 |
| analysis | `t3_analyze.py --figs` | `logs/t3_analyze.log` | 0 |

Code identities (`common.code_identity` of the files each script lists, stored in every row):
- First run: t3_pointer `b1a0e92895258834` (all 2,148 rows), t3_pointer_alt `4480d474569d619b`, t3_pointer_fresh
  `81e769f638b56b51`, t3_extrap `ec012e7841265835`, t3_cnn `55ce823831551de4`.
- Repair: t3_r1_stage1 `6bbdd9c5fd45a528` (2,304 rows); t3_r1 `90f6cacffc2df209` (700 rows, protocols s1-20k
  and s1-5k) and `9c54e93188f38d00` (200 rows, protocol s1-20k-rank; the same file after the `rank` mode was
  added, nothing else changed); t3_r1_extra `0a709f21bbc2bd7a` (120 + 40 rows).
- No row in any file has an `error` field. No git command that changes anything was run.

Files:
- Code: `code/t3_stack.py` (stacked training), `code/t3_pointer.py`, `code/t3_pointer_alt.py`,
  `code/t3_pointer_fresh.py`, `code/t3_extrap.py`, `code/t3_cnn.py`, `code/t3_test.py`, `code/t3_pipeline.sh`;
  repair: `code/t3_r1_stage1.py`, `code/t3_r1.py`, `code/t3_r1_extra.py`, `code/t3_r1_pipeline.sh`; analysis
  `code/t3_analyze.py`.
- Results: `results/t3_{pointer,pointer_alt,pointer_fresh,extrap,cnn}.jsonl` (first run, all kept and still
  used); `results/t3_pointer_r1_s1.jsonl`, `results/t3_pointer_r1.jsonl`, `results/t3_pointer_r1_w128.jsonl`,
  `results/t3_extrap_r1.jsonl` (repair); CNN base nets `results/t3_cnn_nets/*.pt`.
- Figures: `figures/t3_r1_pointer_final.png` (repaired primary; data `t3_r1_pointer_final.csv` and
  `t3_r1_pointer_final_seeds.csv`), `figures/t3_pointer_final.png` (first run), `figures/t3_extrap.png`, each
  with its data in a `.csv` beside it.

## 2. Built-in checks
2.1 How training was done. To fit the grid on a shared CPU, several nets of the same architecture train at once
(`t3_stack.py`). Every net is built with the frozen constructors (`common.MLP`, `tcommon.Looped`), so its init is
theirs. Its parameters are copied into stacked tensors and trained with batched matmuls. The loss is the sum of
each net's own mean loss, so each net gets exactly its own gradient. The optimiser is element-wise, so each net
gets its own Adam or SGD-momentum update. After training the weights are copied back, and accuracy is always
computed with the frozen forward (`common.evaluate` on the `tcommon.Looped` / `common.MLP` module). No
learning-rate schedule is used, so the 5,000-step point of a 20,000-step run is the same state as a 5,000-step
run (these rows have `from_checkpoint: true`). A stack of a different size gives the same nets with slightly
different float rounding (2.6).

2.2 `t3_test.py` (ALL PASS):
- stacked forward = frozen forward, 6 structures (plain; rep, add, lin, mlp, including i = 1), max difference
  < 1e-5;
- 60 training steps, stacked with mixed optimisers vs each net alone with `torch.optim`, max parameter
  difference <= 4.2e-7;
- per-example pass counts (used for T = K + c) vs running each K group through `tcommon.Looped` with its own T:
  max difference <= 4.8e-6.

2.3 In every recorded run: after training, the stacked forward is compared with the frozen module on 256 val
inputs (`check_maxdiff`). Pointer, alt, fresh, extrapolation and all repair files: max |difference| = 0 in every
row where it could be computed. It cannot be computed for a stack in which some net has non-finite outputs.
Skipped rows (all stage-2 tuning rows): pointer 60, alt 90, extrap 105, r1 135, r1 width 128 30, r1 extrap 15.
Every final and fresh row has the check, and it is 0. CNN (unfold convolution vs `nn.Conv2d`): max 7.0e-3 in
from-scratch stage 1 (lr 0.1, up to 4 passes, large weights), <= 2.0e-3 in all other stages. Skipped CNN rows:
fine-tuning stage 1 12 and from-scratch stage 1 39 (stacks holding a diverged net). Every CNN final row has the
check (max 9.0e-4). These are float32 differences in logits. Accuracies are always computed with the reference
module.

2.4 CNN checks (`t3_cnn.py check`, run at the start of every CNN run): T = 1 equals the base for every pair,
variant and init (18 cases); the zero-init lin loop and the add loop with alpha = 0 equal the base at T = 3
(6 cases); a random lin path changes the function; stacked forward = `nn.Conv2d` reference (5 structures,
< 1e-4); one-step gradients agree with autograd of the reference within 1.3e-6 relative; 10 SGD steps agree with
`torch.optim.SGD` within the final tolerance 2e-4. The tolerance was relaxed twice:
- The first version compared 30 steps and failed (1.4e-3; `logs/t3_smoke_cnn.log`, exit 1).
- The second version compared 10 steps with a tighter tolerance and failed once for a LoopCNN at 7.2e-5
  (`logs/t3_cnn_check.log`, "SOME FAILED"; the other 10-step cases gave 1.2e-5 and 4.2e-5). I then set the
  tolerance to 2e-4.
- Why this is rounding and not a formula error: the float64 diagnostic `code/t3_cnn_float64_diag.py`
  (`logs/t3_cnn_float64_diag.log`, exit 0) shows a weight gap growing slowly from 6e-11 to 2e-9 over 28 steps,
  then jumping to 4e-6 in one step (step 29, lr 0.05), which is a ReLU kink flipping. The slow growth comes from
  `MultiOpt` storing lr in float32. The reviewer's float64 check with an exact lr found gaps of at most 2e-16
  over 30 steps (`verify/T3_r1/cnn_f64.py`; not rerun by me). The one-step gradient check is the precise one.

2.5 Parameter and MAC matching (width 64, d_in = 42).
- Repaired picks (protocol s1-20k):
  - K = 3, `mlp_12_T4`: path 6,890 parameters, so 2 extra layers (`plain_d7`): 28,102 vs 26,672 parameters
    (+5.4%, just outside the SPEC's "within 5%"). MACs: loop 60,160; i = 1, so plain-flop is the MAC-closest
    depth, 15 layers (60,416, +0.4%). The formula would give 17 layers (68,608, +14.0%).
  - K = 4, `lin_23_T2`: path 4,096 parameters, so 1 extra layer (`plain_d6`): 23,942 vs 23,878 (+0.3%).
    plain-flop `plain_d8`: 31,744 MACs, exactly the loop's (i = 2).
  - K = 2, `rep_45_T2`: no path parameters, so plain-param = plain-same (`plain_d5`, 19,782 parameters, equal).
    plain-flop `plain_d7`: 27,648 MACs, exactly the loop's.
- First-run pick `mlp_12_T2` (protocol s1-5k): plain-param `plain_d7` (as above). Loop MACs 33,024. The first run
  used 9 layers for plain-flop (35,840 MACs, +8.5%) and called it the closest depth; that was wrong. 8 layers
  (31,744, -3.9%) is closer. The repair reran plain-flop with 8 layers (section 4.1).
- Width 128, `mlp_12_T2`: plain-param 1 extra layer, 88,838 vs 94,256 parameters (-5.7%). Loop 115,200 MACs; the
  MAC-closest plain-flop is 8 layers (120,832, +4.9%), not 9 (137,216, +19.1%). Rerun with 8 layers (4.1).
- Extrapolation, `mlp_12`, d_in = 50: the loop at T = 3 has 49,152 MACs; the MAC-closest plain-flop is 12 layers
  (48,640, -1.0%), not 13 (52,736, +7.3%). Rerun with 12 layers (4.4).

2.6 Repair reproduction checks (all printed by `t3_analyze.py`).
- The repaired stage-1 rows at their 5,000-step checkpoint equal the first run's 5,000-step stage 1 bit for bit:
  1,152 of 1,152 rows (val and val loss). The 4 configurations that the first run finished at 20,000 steps were
  run again: 36 of 36 rows equal.
- plain-same and plain-param do not depend on the loop except through their depth. Rerun with the same stacks,
  their rows equal the first run's: stage 2 150 of 150, seeds 0-9 40 of 40, seeds 10-19 30 of 30.
- `mlp_12_T5` at K = 4 (exploratory rank check) equals the reviewer's run of the same net in all 20 test
  accuracies (read-only comparison with `verify/T3_r1/extra_final_K4.jsonl`).
- The reviewer ran the same stage 1 with 6 nets per stack (K = 3, 4 only) instead of 9. Compared read-only with
  `verify/T3_r1/s1_20k_shard*.jsonl`: at K = 3, 347 of 384 val rows are bit-equal and the pick is the same; at
  K = 4, 233 of 384 are bit-equal, the totals differ by a median of 34.5 (max 180) of 15,000, and the pick differs
  (section 3).

## 3. Primary hypothesis HT8: `sc-loop` - `sc-plain-param`, width 64, test accuracy points
### 3.1 Repaired run (protocol s1-20k; this is the primary table)
Stage 1: Adam 0.001, 20,000 steps, 128 configurations x tuning seeds 100-102, K = 2, 3, 4, val only. Picks
(correct val answers of 15,000):
- K = 3: `mlp_12_T4` 14,992. Next: `lin_14_T3` 14,987, `mlp_12_T3` 14,980. The first run's pick `mlp_12_T2`
  ranks 27th (14,893).
- K = 4: `lin_23_T2` 13,637. Next: `mlp_12_T2` 13,581, `mlp_12_T5` 13,552.
- K = 2: 57 configurations are tied at 15,000 (every val answer right). The tie goes to fewer MACs: `rep_45_T2`
  and `add_23_T2` both have 27,648; the builder's code orders equal entries by name and took `rep_45_T2`.
- The first run's float-mean rule picks the same three configurations on these rows.

Final runs: seeds 0-9, each arm at its own stage-2 pick. Test is read once per (arm, seed).

| K | loop | loop test % | plain-param test % | majority-class rate % (range) | d mean [95% CI] wins/n | mark | prediction |
|---|---|---|---|---|---|---|---|
| 3 | `mlp_12_T4` | 100.00 +- 0.00 | 99.35 +- 0.33 (`plain_d7`) | 17.29 (16.96-17.90) | +0.65 [+0.46, +0.86] 10/10 | **WORKS** | WORKS |
| 4 | `lin_23_T2` | 89.87 +- 0.82 | 92.13 +- 0.62 (`plain_d6`) | 17.36 (16.94-17.50) | -2.26 [-2.64, -1.89] 0/10 | **FAILS** | WORKS |
| 2 | `rep_45_T2` | 100.00 +- 0.01 | 99.94 +- 0.14 (`plain_d5`) | 17.36 (16.84-17.62) | +0.06 [-0.01, +0.16] 2/10 | **FAILS** | UNCLEAR or FAILS |

(+- is the standard deviation over the 10 seeds.) Picked recipes: K = 3 loop SGD 0.01 / 20,000, plain-param
SGD 0.03 / 20,000; K = 4 loop Adam 0.001 / 20,000, plain-param Adam 0.003 / 20,000; K = 2 loop and plain-param
SGD 0.1 / 5,000. No picked recipe had a diverged tuning run.

Caveat on the K = 4 row (review round 2, section 10): the K = 4 stage-1 pick is a near-tie that float rounding
decides. An equally faithful unstacked run of the same protocol picks `mlp_34_T2`, and then HT8 at K = 4 WORKS on
seeds 0-9 (+1.01 [+0.60, +1.44], 10/10). The recorded mark is kept, but HT8 at K = 4 is not determined by the
protocol.

### 3.2 First run (protocol s1-5k; superseded as the primary table, kept)
Stage 1 at Adam 0.001 / 5,000 steps picked `mlp_12_T2` at every K: K = 2 14,996 of 15,000 (the next three
have 14,995, so it was not a tie as the first RESULT said), K = 3 89.09% mean val, K = 4 76.55%.

| K | loop test % | plain-param test % | d mean [95% CI] wins/n | mark |
|---|---|---|---|---|
| 3 | 99.97 +- 0.08 | 99.35 +- 0.33 | +0.63 [+0.42, +0.85] 10/10 | WORKS |
| 4 | 91.43 +- 1.01 | 90.83 +- 0.85 | +0.60 [-0.02, +1.22] 7/10 | UNCLEAR (the CI includes 0) |
| 2 | 100.00 +- 0.00 | 100.00 +- 0.00 | +0.00 [+0.00, +0.00] 0/10 | FAILS |

Recipes: K = 3 loop SGD 0.01 / 20,000, plain-param SGD 0.03 / 20,000; K = 4 both Adam 0.003 / 20,000; K = 2 loop
SGD 0.03 / 5,000, plain-param SGD 0.01 / 20,000.

## 4. Secondary and exploratory items (labelled)
### 4.1 Secondary: the other controls (seeds 0-9)
Repaired run (protocol s1-20k):
| K | loop - plain-same | loop - plain-flop | plain-flop - plain-param |
|---|---|---|---|
| 2 | +0.06 [-0.01, +0.16] 2/10 FAILS | -0.00 [-0.01, +0.00] 0/10 FAILS (`plain_d7`) | +0.06 [+0.00, +0.16] |
| 3 | +0.41 [+0.32, +0.51] 10/10 UNCLEAR | +2.23 [+1.54, +2.97] 10/10 WORKS (`plain_d15`) | -1.58 [-2.43, -0.79] |
| 4 | -2.67 [-3.20, -2.28] 0/10 FAILS | -0.80 [-1.16, -0.45] 1/10 FAILS (`plain_d8`) | -1.46 [-1.89, -1.06] |

- Test %, K = 4: plain-same 92.54, plain-param 92.13, plain-flop 90.66, loop 89.87. K = 3: loop 100.00,
  plain-same 99.59, plain-param 99.35, plain-flop 97.77.
- At K = 3 the loop is about 0.4 points ahead of the 5-layer net. The mark is UNCLEAR: the CI upper end is
  just above 0.5.
- As in the first run, the plain nets get worse with depth at this budget (5 > 6-7 > 8 > 15 layers) at K = 3
  and 4; not at K = 2 (7 layers 100.00 > 5 layers 99.94).

First run (protocol s1-5k, loop `mlp_12_T2`), with the corrected plain-flop:
| K | loop - plain-same | loop - plain-flop, 8 layers (MAC-closest; repair) | loop - plain-flop, 9 layers (first RESULT) |
|---|---|---|---|
| 2 | +0.06 [+0.00, +0.16] 2/10 FAILS | +0.02 [+0.00, +0.05] 2/10 FAILS | +0.00 [+0.00, +0.01] 1/10 FAILS |
| 3 | +0.38 [+0.28, +0.49] 10/10 FAILS | +0.67 [+0.55, +0.80] 10/10 WORKS | +0.82 [+0.47, +1.24] 10/10 WORKS |
| 4 | -1.11 [-1.62, -0.62] 1/10 FAILS | +0.77 [+0.10, +1.43] 9/10 WORKS | +1.64 [+0.81, +2.39] 8/10 WORKS |
- The K = 3 loop - plain-same FAILS sits on the FAILS / UNCLEAR boundary (CI upper end +0.49).
- The 8-layer net scores 99.30 (K = 3) and 90.66 (K = 4); the 9-layer net 99.15 and 89.79.

Width 128 (first-run pick `mlp_12_T2`, not a pick of its own; section 7):
- Loop - plain-param: K = 4 -0.19 [-0.52, +0.17] FAILS; K = 3 +0.00 [+0.00, +0.01] FAILS; K = 2 +0.00 FAILS.
- Loop - plain-same: K = 4 -0.50 [-0.68, -0.33] FAILS.
- Loop - plain-flop with the MAC-closest 8 layers (repair): K = 4 -0.14 [-0.47, +0.18] FAILS; K = 3
  +0.00 [+0.00, +0.01] FAILS; K = 2 +0.04 [+0.00, +0.08] FAILS. With 9 layers (first RESULT): -0.20, +0.02, +0.00,
  all FAILS.
- Every arm is at 99.96-100.00% (K = 2), >= 99.98% (K = 3), and 98.51-99.01% (K = 4).
- Hypothesis (not tested): at n = 6, a plain MLP of width 64-128 with tuned training can learn 3-4 hops directly.
  THEORY section 4 expected width 64 to be too small for K = 4; the 5-layer net reaches 92.5%.

### 4.2 Confirmation on fresh seeds 10-19 (same picked recipes, nothing re-selected)
SPEC asks for this check when something WORKS on a standard task. Pointer chasing is not one of those, but the
HT8 effects are small, so I ran it.

Repaired run (protocol s1-20k):
| K | loop - plain-param | loop - plain-same | loop - plain-flop |
|---|---|---|---|
| 3 | +0.80 [+0.55, +1.05] 10/10 WORKS | +0.53 [+0.37, +0.72] 10/10 WORKS | +1.74 [+1.27, +2.19] 10/10 WORKS |
| 4 | -2.66 [-3.33, -1.94] 0/10 FAILS | -2.94 [-3.63, -2.25] 0/10 FAILS | -1.38 [-2.21, -0.55] 2/10 FAILS |
Test %: K = 3 loop 100.00, plain-param 99.20, plain-same 99.47, plain-flop 98.26; K = 4 loop 89.26, plain-param
91.92, plain-same 92.20, plain-flop 90.64. Both primary directions repeat.

First run (protocol s1-5k, loop `mlp_12_T2`):
| K | loop - plain-param | loop - plain-same | loop - plain-flop, 8 layers (repair) | loop - plain-flop, 9 layers |
|---|---|---|---|---|
| 3 | +0.72 [+0.47, +0.99] 10/10 WORKS | +0.45 [+0.25, +0.68] 9/10 UNCLEAR | +0.79 [+0.38, +1.23] 9/10 WORKS | +0.87 [+0.60, +1.12] 10/10 WORKS |
| 4 | -0.63 [-1.17, -0.10] 3/10 FAILS | -1.50 [-2.13, -0.87] 1/10 FAILS | +0.05 [-0.79, +0.86] 5/10 UNCLEAR | +0.66 [-0.03, +1.43] 7/10 UNCLEAR |

### 4.3 Exploratory: how much does the K = 4 result depend on the stage-1 pick? (not pre-registered)
I decided on this check after seeing the repaired primary result. It runs HT8 for the configurations ranked 2 and
3 in the 20,000-step stage 1, with the same stage-2 grid and seeds. Each loop is paired with its own
plain-param net. Rank 1 is the primary pick. `mlp_12_T2` is the first run's net (identical runs). The
plain-param control is `plain_d7` except for `lin_14_T3` (`plain_d6`, run here) and `lin_23_T2` (`plain_d6`).

| K | rank | config (val of 15,000) | loop test %, seeds 0-9 | HT8, seeds 0-9 | HT8, seeds 10-19 |
|---|---|---|---|---|---|
| 3 | 1 | `mlp_12_T4` (14,992) | 100.00 +- 0.00 | +0.65 [+0.46, +0.86] 10/10 WORKS | +0.80 [+0.55, +1.05] 10/10 WORKS |
| 3 | 2 | `lin_14_T3` (14,987) | 100.00 +- 0.00 | +0.58 [+0.33, +0.87] 10/10 WORKS | +0.42 [+0.25, +0.61] 10/10 UNCLEAR |
| 3 | 3 | `mlp_12_T3` (14,980) | 100.00 +- 0.00 | +0.65 [+0.46, +0.86] 10/10 WORKS | +0.80 [+0.55, +1.05] 10/10 WORKS |
| 4 | 1 | `lin_23_T2` (13,637) | 89.87 +- 0.82 | -2.26 [-2.64, -1.89] 0/10 FAILS | -2.66 [-3.33, -1.94] 0/10 FAILS |
| 4 | 2 | `mlp_12_T2` (13,581) | 91.43 +- 1.01 | +0.60 [-0.02, +1.22] 7/10 UNCLEAR | -0.63 [-1.17, -0.10] 3/10 FAILS |
| 4 | 3 | `mlp_12_T5` (13,552) | 91.76 +- 7.24 | +0.94 [-3.52, +5.62] 4/10 UNCLEAR | +1.93 [-2.35, +6.18] 5/10 UNCLEAR |

- At K = 3 the top three span 12 of 15,000 val answers. Each of them reaches 100.00% on every seed, and HT8 WORKS
  on seeds 0-9 for all three. (`mlp_12_T3` and `mlp_12_T4` give the same d because both are at 100.00% on every
  seed and share the 7-layer control.)
- At K = 4 the three configurations are within 85 of 15,000 val answers (0.57 points), yet their HT8 results go
  from FAILS to UNCLEAR. The stage-1 ranking at K = 4 is also not stable under float rounding: with 6 nets per
  stack, the reviewer's run ranked `mlp_12_T5` first (2.6).
- `mlp_12_T5` is bimodal: exactly 100.00% test on 4 of 10 seeds (0-9) and 5 of 10 (10-19); the other seeds score
  84.34-88.94% (0-9) and 84.92-88.12% (10-19). The best width-64 plain net at K = 4 in the T3 records (140 runs)
  scores 93.88% (at width 128 the best single run is 99.40%; 180 plain K = 4 runs in all); the first-run loop `mlp_12_T2` never exceeds 92.88% (seeds 0-19).
- Hypothesis (not tested): with T = 5 passes of a 2-layer block, a net can learn one hop per pass and then solve
  K = 4 exactly, but training finds that solution only on some seeds.
- The repaired loop vs the first-run loop (same seeds): K = 3 `mlp_12_T4` - `mlp_12_T2` +0.03 [+0.00, +0.08];
  K = 4 `lin_23_T2` - `mlp_12_T2` -1.57 [-2.18, -0.96].

The first run's alt arm (`sc-loop-alt`, kept; its conclusion is withdrawn). The stopped 20,000-step stage 1 had
finished 4 configurations (the 4 with the most MACs, so not a random sample). The best of them per K was run
through stage 2 and seeds 0-9:
| K | config | test % | alt - plain-param | alt - first-run sc-loop |
|---|---|---|---|---|
| 3 | `mlp_14_T5` | 99.09 +- 0.63 | -0.26 [-0.63, +0.11] 5/10 FAILS | -0.88 [-1.28, -0.53] 0/10 FAILS |
| 4 | `mlp_14_T5` | 90.65 +- 1.92 | -0.18 [-1.40, +0.90] 7/10 UNCLEAR | -0.78 [-1.81, +0.21] 4/10 FAILS |
| 2 | `mlp_25_T5` | 99.93 +- 0.19 | -0.07 [-0.19, +0.00] 0/10 FAILS | -0.07 [-0.19, +0.00] 0/10 FAILS |
- The first RESULT concluded from this that "the 5,000-step stage 1 did not cost the loop accuracy". The full
  20,000-step stage 1 shows that this check was too narrow: the cut changed the pick at every K (3.1).
- Its stage 2 had 16 diverged runs of 45 (26 of 90 rows; K = 2: 3, K = 3: 8, K = 4: 5), all with SGD.

### 4.4 Exploratory: extrapolation to more hops (width 64, seeds 0-9)
Training draws K uniformly from {1, 2, 3} per example. Stage 1 (Adam 0.001 / 5,000 steps, 32 (variant, pair)
x c in {0, 1}) picked `mlp_12` with c = 0 (val 100.00 at K <= 3, tied with 4 others; the tie went to the
cheapest). So the loop runs T = K passes. Test %, mean +- sd over 10 seeds. K = 4-6 never appear in training.
| arm | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 |
|---|---|---|---|---|---|---|
| ex-loop (T = K) | 100.00 | 99.99 | 99.98 | **88.65 +- 4.53** | **82.96 +- 7.07** | **78.26 +- 6.44** |
| ex-loop-fixT (trained and tested at T = 3) | 99.99 | 99.98 | 99.91 | 40.79 +- 4.35 | 32.11 +- 2.66 | 52.22 +- 7.43 |
| ex-loop nets scored at T = 3 (same nets as row 1) | 36.14 | 0.00 | 99.98 | 1.56 | 48.53 | 29.03 |
| ex-plain-same (5 layers) | 99.98 | 99.82 | 98.45 | 15.11 +- 3.59 | 45.08 +- 2.87 | 30.18 +- 4.29 |
| ex-plain-param (7 layers) | 99.99 | 99.88 | 98.91 | 13.05 +- 2.82 | 45.10 +- 3.57 | 27.81 +- 3.78 |
| ex-plain-flop, 12 layers (MAC-closest to T = 3; repair) | 100.00 | 99.81 | 98.01 | 11.55 +- 3.06 | 46.48 +- 2.17 | 25.70 +- 2.74 |
| ex-plain-flop, 13 layers (first RESULT) | 99.78 | 99.79 | 98.02 | 10.80 +- 2.98 | 47.07 +- 0.58 | 24.66 +- 2.39 |
| majority-class rate | 17.39 | 17.30 | 17.36 | 17.54 | 17.31 | 17.30 |
- Paired, ex-loop minus each other arm, at K = 4 / 5 / 6, all 10/10 seeds:
  - vs plain-param: +75.60 [+72.78, +78.46] / +37.86 [+32.57, +42.67] / +50.46 [+47.13, +53.78];
  - vs plain-same: +73.55 / +37.88 / +48.08;
  - vs plain-flop, 12 layers: +77.10 [+73.07, +80.67] / +36.48 [+33.15, +39.42] / +52.57 [+48.20, +56.04]
    (with 13 layers: +77.86 / +35.88 / +53.60);
  - vs ex-loop-fixT: +47.86 [+44.18, +52.08] / +50.85 [+45.25, +55.33] / +26.04 [+19.90, +32.66].
- At K = 3 the loop is also slightly better (vs plain-param +1.07 [+0.84, +1.35] 10/10).
- MACs of the loop grow with K: 19,968 at K = 1, then 34,560, 49,152, 63,744, 78,336, and 92,928 at K = 6.
  At K = 4-6 it uses more compute than any plain arm. That extra compute is the point of the test.
- Input encoding (a limitation, not a finding). K enters as a one-hot input. The bits for K >= 4 are never on in
  training, so their first-layer weights stay at init in every plain net. (In the loop with i = 1 the feedback is
  added to layer 1's input, so those columns get gradient; the round-2 reviewer measured moves up to 0.10, mean
  0.027, seed 0.) The plain nets therefore have no trained route
  to "more hops"; their failure at K >= 4 is partly by construction. Those bits also reach the loop. The reviewer
  found that zeroing them raises one rerun loop's K = 4/5/6 accuracy (`verify/T3_r1/REVIEW.md` section 5,
  item 5; I did not rerun this).
- Hypotheses from the first RESULT: (a) the shared block learned one hop per pass, which would explain why the
  same nets fail with the wrong pass count (0.00% at K = 2 with T = 3); (b) the plain nets' ~45% at K = 5 comes
  from inputs where pi^5(s) equals pi^3(s). I did not test them. The reviewer did, on rerun nets, and reports
  support for both (`verify/T3_r1/REVIEW.md` section 5, item 6, `verify/T3_r1/extrap_cycles.py`).

### 4.5 Exploratory: small CNN on digits10 (seeds 0-4)
- Base: 4 conv layers (3 x 3, 16 channels), global average pooling, linear. The recipe lr 0.1 / 2,000 steps was
  picked on val (97.68). Test 96.89 +- 1.38. 7,290 parameters, 451,744 MACs.
- Zero-shot (no training; rep and add with alpha = 1 at T in {2, 3, 4, 8}; lin with a random frozen 1 x 1 path
  at T in {2, 3}; pairs (2,3), (2,4), (3,4)): **30 of 30 cells HURT** (rep 12/12, add 12/12, lin 6/6).
  - Drops are 70.8 to 88.4 points; looped test accuracy is 8.5-26.1% (chance 10%).
  - Spearman(T, drop): rep +0.58, add +0.82 (12 cells each).
  - Spearman(fixed-point ratio, drop): rep +0.24, add +0.35.
  - Fixed-point ratios |z_2 - z_1| / |z_1| are 3.0 to 21.3.
- Fine-tuning with the loop vs plain fine-tuning:
  - Stage 1 (lr 0.01 / 2,000 steps) picked `add_23_T2`. Its val (97.68) equals the untouched base's: the
    function-preserving start barely moved, and the tie went to the cheapest.
  - Both arms picked lr 0.003 / 1,000 steps. All six ft-loop recipes have the same mean val, 97.68.
  - Test: ft-loop 96.78 +- 1.31, ft-noloop 96.89 +- 1.38.
  - ft-loop - ft-noloop: **-0.11 [-0.33, +0.00] 0/5, FAILS**.
  - Both arms are essentially the base net: ft-noloop's test accuracy equals the untouched base in 5 of 5 seeds,
    ft-loop's in 4 of 5.
- From scratch vs a CNN with the same parameters:
  - Stage 1 ran at the base recipe (lr 0.1 / 2,000 steps) and picked `rep_23_T2` (val 93.50). The next best had
    66.57, and 21 of the 81 stage-1 runs diverged at this lr.
  - The control for a rep loop is the base CNN (same parameters).
  - Stage 2: loop lr 0.03 / 2,000 steps (val 97.31); control lr 0.1 / 2,000 (val 97.68).
  - Test: sc-loop 96.67 +- 1.13, sc-plain-param 96.89 +- 1.38.
  - sc-loop - sc-plain-param: **-0.22 [-1.11, +0.83] 1/5, UNCLEAR** (5 seeds, wide CI).
  - The control picked the base recipe and uses the same init and stream as the base nets, so its numbers equal
    the base's.

### 4.6 What the pointer test measures
n = 6 gives 5^6 x 6 = 93,750 distinct inputs. A 20,000-step run draws 2,560,000 uniform training examples, so
the expected share of inputs never drawn is 1.38e-12 (1.08e-3 at 5,000 steps). Val and test inputs were
therefore almost surely seen in training. Test accuracy measures how well a net fits the whole input
distribution, not generalisation to unseen inputs. This applies to every arm alike.

## 5. Costs (parameters; inference MACs per example; training MACs of the final runs)
| part | arm | parameters | MACs / example | training MACs (final) |
|---|---|---|---|---|
| pointer w64, s1-20k | sc-loop K = 3 `mlp_12_T4` | 26,672 | 60,160 | 4.620e11 |
| pointer w64, s1-20k | sc-loop K = 4 `lin_23_T2` | 23,878 | 31,744 | 2.438e11 |
| pointer w64, s1-20k | sc-loop K = 2 `rep_45_T2` | 19,782 | 27,648 | 5.308e10 |
| pointer w64, s1-20k | plain-flop K = 3 (15 layers) | 61,382 | 60,416 | 4.640e11 |
| pointer w64, s1-20k | plain-param K = 4 (6) | 23,942 | 23,552 | 1.809e11 |
| pointer w64, s1-20k and s1-5k | plain-flop K = 4 / first-run plain-flop (8) | 32,262 | 31,744 | 2.438e11 (K = 3, 4); 6.095e10 (K = 2, s1-5k) |
| pointer w64, s1-20k | plain-flop K = 2 (7) | 28,102 | 27,648 | 2.123e11 |
| pointer w64, rank check | `lin_14_T3` / `mlp_12_T3` / `mlp_12_T5` | 22,470 / 26,672 / 26,672 | 54,784 / 46,592 / 73,728 | 4.207e11 / 3.578e11 / 5.662e11 |
| pointer w64, s1-5k | sc-loop `mlp_12_T2` | 26,672 | 33,024 | 2.536e11 (K = 3, 4); 6.341e10 (K = 2) |
| pointer w64 | sc-plain-same (5) | 19,782 | 19,456 | 1.494e11 (K = 3, 4); 3.736e10 (K = 2) |
| pointer w64 | sc-plain-param (7) | 28,102 | 27,648 | 2.123e11 |
| pointer w64, s1-5k | first-RESULT plain-flop (9) | 36,422 | 35,840 | 2.753e11 (K = 3, 4); 6.881e10 (K = 2) |
| pointer w64 | sc-loop-alt `mlp_14_T5` / `mlp_25_T5` | 26,672 / 28,102 | 106,496 / 117,760 | 8.179e11 / 2.261e11 |
| pointer w128 | sc-loop `mlp_12_T2` | 94,256 | 115,200 | 8.847e11 (K = 3, 4); 2.212e11 (K = 2) |
| pointer w128 | sc-plain-same (5) | 72,326 | 71,680 | 5.505e11; 1.376e11 |
| pointer w128 | sc-plain-param (6) | 88,838 | 88,064 | 6.763e11; 1.691e11 |
| pointer w128 | plain-flop (8; repair) | 121,862 | 120,832 | 9.280e11; 2.320e11 |
| pointer w128 | first-RESULT plain-flop (9) | 138,374 | 137,216 | 1.054e12; 2.635e11 |
| extrapolation | ex-loop `mlp_12`, T = K | 27,704 | 34,560 (mean over training K; 19,968-92,928 for K = 1-6) | 6.636e10 |
| extrapolation | ex-loop-fixT, T = 3 | 27,704 | 49,152 | 9.437e10 |
| extrapolation | ex-plain-same / param | 20,294 / 28,614 | 19,968 / 28,160 | 1.534e11 / 2.163e11 |
| extrapolation | ex-plain-flop 12 (repair) / 13 (first RESULT) | 49,414 / 53,574 | 48,640 / 52,736 | 3.736e11 / 4.050e11 |
| CNN | base / ft-noloop | 7,290 | 451,744 | 8.673e10 (ft) |
| CNN | ft-loop `add_23_T2` | 7,291 | 746,656 | 1.434e11 |
| CNN | sc-loop `rep_23_T2` | 7,290 | 746,656 | 2.867e11 |
| CNN | sc-plain-param (= base CNN) | 7,290 | 451,744 | 1.735e11 |
The batch is 128 for the pointer runs and 64 for the CNN. The training MACs of the extrapolation loop use the
logical pass count T = K. The stacked code ran 3 passes for every example and masked the extra ones; the outputs
are identical (checked).

## 6. Divergences and failures
Counted as runs; rows are given where a run has two rows.
- Pointer, first run:
  - stage 1: 0 of 1,152 runs (1,188 rows; the 36 runs of the stopped 20,000-step stage 1 have two rows each);
  - stage 2: 4 of 360 runs (4 rows): width 64 K = 3 plain-param 1; width 128 K = 3 plain-flop 1, K = 4 loop 1,
    K = 4 plain-flop 1. Each diverged after step 5,000;
  - final 0 of 240; fresh seeds 0 of 80.
- Alt arm: stage 2 16 of 45 runs (26 of 90 rows; SGD only); final 0 of 30.
- Repair, pointer:
  - SPEC stage 1: 0 of 1,152 runs (2,304 rows);
  - protocol s1-20k: stage 2 5 of 180 runs (5 rows; all at K = 3 with SGD 0.1: loop 1, plain-param 1,
    plain-flop 3); seeds 0-9 0 of 120; seeds 10-19 0 of 80;
  - protocol s1-5k (8-layer plain-flop): stage 2 0 of 45; seeds 0-9 0 of 30; seeds 10-19 0 of 20;
  - rank check: stage 2 14 of 60 runs (23 of 120 rows; `lin_14_T3` 6, `mlp_12_T3` 3, `mlp_12_T5` 5,
    `plain_d6` 0; SGD 0.03 and 0.1 only); seeds 0-9 0 of 40; seeds 10-19 0 of 40;
  - width 128, 8 layers: stage 2 3 of 45 runs (3 rows); final 0 of 30.
- Extrapolation: stage 1 0 of 192; stage 2 9 of 75 runs (16 of 150 rows: ex-loop 2, ex-loop-fixT 3,
  plain-flop 3, plain-param 1, plain-same 0); final 0 of 50. Repair (12-layer plain-flop): stage 2 2 of 15 runs
  (2 rows); final 0 of 10.
- CNN (zero-shot involves no training):
  - base tuning 0 of 9 runs (18 rows);
  - fine-tuning: stage 1 7 of 54 (lr 0.01), stage 2 0 of 18 runs (36 rows), final 0 of 10;
  - from scratch: stage 1 21 of 81 (lr 0.1), stage 2 0 of 18 runs (36 rows), final 0 of 10.
- A diverged run keeps `diverged: true` and is scored with its measured accuracy if its outputs are finite, else
  with chance. No picked recipe had a diverged tuning run (pointer, alt, extrapolation and every repair pick
  checked).
- Errors (rows with an `error` field): 0 in every file. Processes that failed: the two 20,000-step stage-1 shards
  of the first run (stopped by me, exit 143), the first CNN smoke test (exit 1) and one CNN check (section 2.4).

## 7. Deviations from the SPEC, with reasons
1. **Stage 1 at 5,000 steps instead of 20,000 (first run; repaired).** SPEC.md does not allow a shorter stage 1;
   the first RESULT wrongly called it "the allowed fallback". The cut was made for time: 191-208 s for the most
   expensive configurations at 20,000 steps, about 100-110 min per shard on the loaded machine. The repair ran the
   SPEC stage 1 in full (section 3.1). The first-run tables are kept as secondary (3.2, 4.1, 4.2).
2. **Width 128 has no stage 1 of its own.** It uses the first run's width-64 pick (`mlp_12_T2`) per K. The
   SPEC-protocol width-64 pick differs at every K, so the width-128 rows test a configuration the SPEC protocol
   would not pick. Not repaired (section 8). Its stage-2 grid and final seeds are as specified.
3. **Stacked training** (section 2.1) instead of training each frozen module alone. It is the same procedure up
   to float rounding, it is checked, and it is scored with the frozen forward. Rounding depends on the stack size,
   and at K = 4 that is enough to change the stage-1 pick (2.6, 4.3).
4. The 5,000-step points of stage 2 are read from the 20,000-step runs (constant lr; the state is identical).
5. **Parameter matching.** plain-param follows SPEC's formula even where it lands just outside 5% (+5.4% for the
   i = 1 mlp picks at width 64, -5.7% at width 128). plain-flop for i = 1 is the MAC-closest depth in the repair.
   The first run used the formula depth for i = 1 too and called it the closest depth; that was wrong (2.5).
6. **Extrapolation details.**
   - Stage 1 ran at 5,000 steps (budget; the SPEC gives no step count for this part). With 5 (config, c) pairs
     tied at 100.00% val, a longer stage 1 might pick another configuration. Not checked.
   - Test sets have 5,000 examples per K; the size was not given.
   - "Loop with T fixed at 3 + c" is a separately trained arm with the same (variant, i, j, c) and its own stage-2
     pick. The adaptive nets were also scored at T = 3 + c, at no extra cost.
   - Grouping by K was done with per-example pass counts, which give identical outputs (checked).
7. **CNN details.**
   - The plain-param control for a lin loop is one more 1 x 1 conv layer (272 parameters vs the 256 of F). A
     3 x 3 layer would add 2,320, so it is not "the same parameters". For rep / add the control is the base CNN.
   - The init (He-uniform, zero bias, like `common.MLP`) was not specified.
   - The fine-tuning stream is `Batches(n, 64, 1000 + s)`, as in T1.
   - The base recipe for the tuning seeds comes from the 2,000-step checkpoint of the tuning runs (constant lr).
8. **Selection by exact counts (repair).** The repair picks by summed correct val answers. This equals the mean
   val rule without float ties. The first run's float rule picks the same configurations on the repaired rows.
9. **Additions not in the SPEC, labelled as such:** the alt arm (4.3), the fresh-seed confirmation (4.2), and the
   rank check (4.3, decided after seeing the repaired primary result).
LITERATURE.md was not used.

## 8. What I could not do or cut
- Cut: a width-128 stage 1, and a width-128 rerun with the repaired width-64 picks. Cost: about 3.5 times the
  width-64 runs. Width 128 is secondary and every arm is near the ceiling.
- Cut: a 20,000-step stage 1 for the extrapolation part (exploratory; deviation 6).
- Not tested: why deeper plain nets train worse here; why the extrapolating loop works; why `mlp_12_T5` is
  bimodal at K = 4 (hypotheses in 4.1, 4.3, 4.4).
- The CNN items use seeds 0-4 only, as specified, so their CIs are wide.

## 9. Repair after review round 1
Review: `verify/T3_r1/REVIEW.md` (3 blocking issues, 11 non-blocking). All three blocking issues are real. No
JSONL file was moved to `results/superseded/`: no recorded row was wrong. The first-run rows record exactly the
runs they describe and are still used (as the secondary s1-5k tables, and as the identical control runs). The
repaired runs are in new files (section 1).

### B1. The 5,000-step stage 1 changed the picked loop (confirmed)
- Confirmed: the SPEC stage 1 picks `mlp_12_T4` (K = 3), `lin_23_T2` (K = 4) and `rep_45_T2` (K = 2); the first
  run picked `mlp_12_T2` at every K. At K = 3, `mlp_12_T2` ranks 27th.
- What changed: new scripts `t3_r1_stage1.py` (the SPEC stage 1, exactly as `t3_pointer.stage1` with 20,000
  steps and the same 9-net stacks) and `t3_r1.py` (stage 2, seeds 0-9 and 10-19 for all four arms). The first
  run's scripts are unchanged. Everything affected was rerun (sections 3.1, 4.1, 4.2).
- Difference from the reviewer's check: the reviewer used 6-net stacks and got `mlp_12_T5` at K = 4. My run uses
  the builder's 9-net stacks and gets `lin_23_T2` (2.6). I also ran `mlp_12_T5` (rank 3 here) and reproduced the
  reviewer's numbers exactly (4.3).
- Section 4.3's old claim ("the 5,000-step stage 1 did not cost the loop accuracy") is withdrawn.
- Deviation 1 no longer says the cut was allowed.

### B2. The FLOP control for i = 1 was not the MAC-closest depth (confirmed)
- Confirmed: for `mlp_12_T2` (33,024 MACs), 8 layers (31,744) is closer than 9 (35,840). The same holds at width
  128 (8 vs 9 layers) and in the extrapolation part (12 vs 13 layers).
- What changed: `t3_r1.flop_depth` uses the SPEC formula for i >= 2 (exact MAC match, asserted) and the
  MAC-closest depth for i = 1. Reran: 8-layer plain-flop for the first-run pick at width 64 (K = 2, 3, 4; seeds
  0-9 and 10-19) and width 128 (K = 2, 3, 4), and the 12-layer ex-plain-flop. The repaired picks use the rule
  from the start (15 layers at K = 3, where i = 1; the formula depth, which matches MACs exactly, at K = 2
  (i = 4) and K = 4 (i = 2)).
- Sentences in 2.5 and 7.5 corrected.

### B3. Divergence counts called rows runs (confirmed)
- Confirmed: the alt arm had 16 diverged runs of 45 (26 of 90 rows); extrapolation stage 2 had 9 runs of 75
  (16 of 150 rows).
- What changed: `t3_analyze.py` now counts both rows and runs; section 6 gives runs. The CNN stage-2 and
  base-tuning counts had the same problem (36 and 18 were rows; runs are 18 and 9) and are fixed too.

### Every verdict, before and after
| item | before (first RESULT) | after (repair) |
|---|---|---|
| **HT8 K = 3 (primary)** | +0.63 [+0.42, +0.85] WORKS | +0.65 [+0.46, +0.86] **WORKS** |
| **HT8 K = 4 (primary)** | +0.60 [-0.02, +1.22] UNCLEAR | -2.26 [-2.64, -1.89] **FAILS** as recorded; not determined by the protocol (section 10) |
| **HT8 K = 2 (primary)** | +0.00 [+0.00, +0.00] FAILS | +0.06 [-0.01, +0.16] **FAILS** |
| HT8 K = 3, seeds 10-19 | +0.72 WORKS | +0.80 WORKS |
| HT8 K = 4, seeds 10-19 | -0.63 FAILS | -2.66 FAILS |
| loop - plain-same K = 2 / 3 / 4 | +0.06 FAILS / +0.38 FAILS / -1.11 FAILS | +0.06 FAILS / +0.41 UNCLEAR / -2.67 FAILS |
| loop - plain-flop K = 2 / 3 / 4 | +0.00 FAILS / +0.82 WORKS / +1.64 WORKS (9 layers) | -0.00 FAILS / +2.23 WORKS / -0.80 FAILS (7 / 15 / 8 layers) |
| loop - plain-same, seeds 10-19, K = 3 / 4 | +0.45 UNCLEAR / -1.50 FAILS | +0.53 WORKS / -2.94 FAILS |
| loop - plain-flop, seeds 10-19, K = 3 / 4 | +0.87 WORKS / +0.66 UNCLEAR | +1.74 WORKS / -1.38 FAILS |
| first-run loop - plain-flop (B2) K = 2 / 3 / 4 | 9 layers: +0.00 FAILS / +0.82 WORKS / +1.64 WORKS | 8 layers: +0.02 FAILS / +0.67 WORKS / +0.77 WORKS |
| same, seeds 10-19, K = 3 / 4 | +0.87 WORKS / +0.66 UNCLEAR | +0.79 WORKS / +0.05 UNCLEAR |
| width 128 loop - plain-flop K = 2 / 3 / 4 | +0.00 / +0.02 / -0.20, all FAILS | +0.04 / +0.00 / -0.14, all FAILS |
| extrapolation ex-loop - ex-plain-flop K = 4 / 5 / 6 | +77.86 / +35.88 / +53.60, all WORKS | +77.10 / +36.48 / +52.57, all WORKS |
| alt arm, CNN, rest of extrapolation | as in the first RESULT | unchanged (only wording) |
In the "before" column, the K = 2-4 secondary rows and the seeds 10-19 rows use the first-run pick; in the "after"
column they use the repaired picks, except the B2 rows (first-run pick, corrected control).

### Non-blocking items
1. "K = 2 tie with 3 others": not a tie (14,996 vs 14,995). Fixed in 3.2.
2. "All nets at 100%" at K = 2: plain-same was 99.94. Fixed in the summary.
3. "CI touches 0": now "the CI includes 0" (3.2).
4. K = 3 loop - plain-same FAILS on the boundary: said in 4.1. In the repaired run it is UNCLEAR.
5. Inputs not held out: new section 4.6, with the computed coverage.
6. Extrapolation one-hot K bits never trained: added to 4.4.
7. Hypotheses (a) and (b) of 4.4: the reviewer's checks are cited as theirs; I did not rerun them.
8. CNN fine-tuning arms are essentially the base net: added to 4.5, with counts from the records.
9. The omitted CNN check log `logs/t3_cnn_check.log`: added to 2.4.
10. "Allowed fallback": removed; deviation 1 is a deviation only.
11. Width 128 reuses a pick the SPEC protocol would not make: said in deviation 2; not rerun (section 8).

## 10. Review round 2 (`verify/T3_r2/REVIEW.md`), applied by the orchestrator
The round-2 reviewer confirmed the three round-1 repairs (418 of 418 repaired rows bit-equal; 1,243 of 1,245
recomputed checks agree) and found two blocking issues. Both are about what the K = 4 result means, not about the
recorded numbers. The orchestrator applied them to this RESULT, and recomputed the unstacked K = 4 HT8 from the
reviewer's records (`verify/T3_r2/indep_k4.jsonl`): +1.01 [+0.60, +1.44] 10/10 on seeds 0-9 and
+0.67 [-0.07, +1.31] 8/10 on seeds 10-19, as the reviewer reported.

**B1. HT8 at K = 4 is not determined by the protocol.** The same configuration's stage-1 total moves by a median of
49 and up to 232 of 15,000 val answers between faithful implementations that differ only in float rounding
(9-net stacks, 6-net stacks, one net at a time). The builder's top six configurations lie within 115 of each other.
HT8 at K = 4 for each of them (loop minus its own plain-param net, test points):

| config | stage-1 rank: 9-net / 6-net / unstacked | HT8 seeds 0-9 | HT8 seeds 10-19 |
|---|---|---|---|
| `lin_23_T2` (recorded pick) | 1 / 4 / 9 | -2.26 [-2.64, -1.89] 0/10 FAILS | -2.66 FAILS |
| `mlp_12_T2` | 2 / 3 / 5 | +0.60 [-0.02, +1.22] 7/10 UNCLEAR | -0.63 FAILS |
| `mlp_12_T5` | 3 / 1 / 4 | +0.94 [-3.52, +5.62] 4/10 UNCLEAR | +1.93 UNCLEAR |
| `mlp_12_T3` (reviewer) | 4 / 8 / 6 | +0.59 [-0.12, +1.24] 7/10 UNCLEAR | -0.10 UNCLEAR |
| `mlp_23_T2` (reviewer) | 5 / 5 / 2 | +1.26 [+0.72, +1.74] 9/10 WORKS | +0.71 [-0.03, +1.43] UNCLEAR |
| `mlp_34_T2` (reviewer) | 6 / 2 / 1 | +1.34 [+0.41, +2.17] 8/10 WORKS | +0.31 [-0.33, +0.89] UNCLEAR |
| `mlp_34_T2`, fully unstacked protocol | - / - / 1 | +1.01 [+0.60, +1.44] 10/10 WORKS | +0.67 [-0.07, +1.31] UNCLEAR |

- The recorded primary mark stays FAILS, with this caveat. Three implementations of the same protocol give three
  marks at K = 4: FAILS (9-net stacks), UNCLEAR (6-net stacks), WORKS (unstacked).
- `lin_23_T2` is the only FAILS among the six near-tied configurations and the only `lin` one.
- No configuration WORKS on fresh seeds 10-19.
- The K = 4 FAILS also depends on recipe: on the tuning seeds `lin_23_T2` is ahead of its plain-param net at 3 of 10
  stage-2 recipes and behind at the recipes where the plain net is best.
- Fair reading: at K = 4 some looped nets beat the parameter-matched plain net by about +1 point on seeds 0-9;
  none is confirmed on fresh seeds; the recorded pick is worse than the plain net. "In no case does K = 4 WORK" was
  removed from the summary, and "every plain net beats the picked loop" now names `lin_23_T2`.

**B2. "The best plain net at K = 4 in all T3 records scores 93.88%" was wrong.** That holds at width 64 (140 runs).
The records hold 180 plain K = 4 runs; at width 128 the arm means are 98.65-99.01% and the best run is 99.40%.
Fixed in the summary and in 4.3.

**Non-blocking items applied:** 4.4 now says the first-layer K bits stay at init in every plain net, not in the
loop; the K = 2 summary gives arm means and the single-seed minimum; 4.3 names `lin_23_T2`'s `plain_d6` control;
4.1's depth ordering is limited to K = 3 and 4; 2.6's median is 34.5; the summary adds that K = 3's rank-2
configuration is UNCLEAR on fresh seeds. Not applied: the reviewer's own process notes (section 6, item 9).

**No other verdict changed.** HT8 K = 3 WORKS and K = 2 FAILS were confirmed, also by the reviewer's independent
unstacked reimplementation (K = 3 +0.68 WORKS, loop at 100.00% on every seed).
