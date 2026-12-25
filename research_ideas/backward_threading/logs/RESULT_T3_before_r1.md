# RESULT T3: pointer chasing (positive control for loops), extrapolation, a small CNN

Group T3, 2026-12-24. SPEC.md section T3. Every number below is printed by `code/t3_analyze.py`
(rerun: `cd code && OMP_NUM_THREADS=1 ~/.venvs/orin/bin/python t3_analyze.py --figs`; saved output:
`logs/t3_analyze.log`). CPU only, Apple M5, on a machine shared with the other groups.

## Summary
- **HT8 (primary).** Loop minus a plain net with about the same parameters, width 64. K = 3: **WORKS**
  (+0.63 points). K = 4: **UNCLEAR** (+0.60, CI touches 0). K = 2: **FAILS** (all nets are at 100%).
  The K = 3 result repeats on fresh seeds 10-19 (+0.72, WORKS). The K = 4 result does not: on the fresh
  seeds the sign flips (-0.63, FAILS).
- The gains are small, and they are measured against deeper plain nets that train worse. The plain net
  with the base's 5 layers (`sc-plain-same`, fewer parameters than the loop) is less than 0.5 points
  behind the loop at K = 3 (loop - plain-same +0.38 [+0.28, +0.49], FAILS by the mark) and better than the
  loop at K = 4 (-1.11 [-1.62, -0.62], FAILS). At width 128 every arm is at or above 98.5%,
  and the loop gains nothing.
- **Extrapolation (exploratory).** It shows a large effect. Train on K = 1-3; the loop runs T = K passes;
  test on unseen K = 4, 5, 6. Loop accuracy is 88.7%, 83.0% and 78.3%. The plain nets get 10.8-47.1%,
  and the majority-class rate is about 17%.
- **CNN (exploratory).** Every zero-shot loop HURTS (30 of 30 cells, drops of 71-88 points). Fine-tuning
  with a loop vs plain fine-tuning FAILS (-0.11). Loop from scratch vs a CNN with equal parameters is
  UNCLEAR (-0.22, CI -1.11 to +0.83, 5 seeds).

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
- A configuration name like `mlp_12_T2` means variant mlp, i = 1, j = 2, T = 2. `plain_dN` = plain MLP
  with N hidden layers of width w.
- Arms: `sc-loop` (looped net trained from scratch); `sc-plain-same` (5 hidden layers);
  `sc-plain-param` (5 + round(path parameters / (w^2 + w)) hidden layers); `sc-plain-flop`
  (5 + (T - 1)(j - i + 1 + p) hidden layers).
- c: extra passes in the extrapolation part, T = K + c.
- d: per-seed paired difference in test accuracy, in points: d = 100 x (accuracy of the first arm minus
  accuracy of the second arm). Pairs share the seed, so they share the data, the init seed and the
  training stream.
- CI: 95% percentile bootstrap over seeds (10,000 resamples, `common.paired_ci`). wins/n = number of
  seeds with d > 0 out of n.
- Marks (SPEC section 0): WORKS if mean d >= +0.5 and the CI lower end > 0; FAILS if the CI upper end
  < +0.5; UNCLEAR otherwise; HURTS (zero-shot) if the mean drop >= 0.5 points and the CI of the drop
  excludes 0.
- MACs: multiply-accumulates of all linear maps (convolutions included) per example. Training MACs =
  3 x MACs x batch x steps. Parameters: all stored numbers.
- Majority-class rate: share of the most frequent label in a test set, i.e. the accuracy of always
  guessing that label.

## 1. Commands, code identities, exit statuses
All Python runs used `cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ...`.
| step | command | log | exit |
|---|---|---|---|
| frozen tests | `test_tcommon.py` | (terminal) | 0, ALL PASS |
| stacked-training checks | `t3_test.py` | `logs/t3_test.log` | 0, ALL PASS |
| stage 1, first attempt | `t3_pointer.py stage1 --width 64 --steps 20000 --shard {0,1} --nshards 2` | `logs/t3_s1_w64_shard{0,1}.log` | 143 (I stopped it after 4 configs, see section 7) |
| stage 1 | `t3_pointer.py stage1 --width 64 --steps 5000 --shard {0,1} --nshards 2` | `logs/t3_s1_w64_5k_shard{0,1}.log` | 0, 0 |
| stage 2 + final, width 64 | `t3_pointer.py stage2/final --width 64 --Ks {3,2,4} --s1steps 5000` (via `t3_pipeline.sh A/B`) | `logs/t3_s2_w64_K*.log`, `logs/t3_final_w64_K*.log` | 0 (all 6) |
| stage 2 + final, width 128 | `t3_pointer.py stage2/final --width 128 --Ks 3,4,2 --s1steps 5000 --pick-width 64` | `logs/t3_s2_w128.log`, `logs/t3_final_w128.log` | 0, 0 |
| exploratory alt arm | `t3_pointer_alt.py --Ks 3,4,2` | `logs/t3_pointer_alt.log` | 0 |
| fresh seeds 10-19 | `t3_pointer_fresh.py --Ks 3,4` | `logs/t3_pointer_fresh.log` | 0 |
| extrapolation | `t3_extrap.py all` | `logs/t3_extrap.log` | 0 |
| CNN | `t3_cnn.py all` (runs `check` first) | `logs/t3_cnn.log` | 0 |
| smoke tests | tiny grids into `results/t3_smoke_*.jsonl` (not analysed) | `logs/t3_smoke_*.log` | pointer 0, extrap 0, CNN 1 then 0 (see 2.4) |
| CNN float64 diagnostic | `t3_cnn_float64_diag.py` | `logs/t3_cnn_float64_diag.log` | 0 |
| analysis | `t3_analyze.py --figs` | `logs/t3_analyze.log` | 0 |

Code identities (`common.code_identity` of the files each script lists, stored in every row): t3_pointer
`b1a0e92895258834` (all 2,148 rows), t3_pointer_alt `4480d474569d619b`, t3_pointer_fresh
`81e769f638b56b51`, t3_extrap `ec012e7841265835`, t3_cnn `55ce823831551de4`. No row has an `error` field.
No git command that changes anything was run.

Files: `code/t3_stack.py` (stacked training), `code/t3_pointer.py`, `code/t3_pointer_alt.py`,
`code/t3_pointer_fresh.py`, `code/t3_extrap.py`, `code/t3_cnn.py`, `code/t3_test.py`,
`code/t3_pipeline.sh`, `code/t3_analyze.py`; results `results/t3_{pointer,pointer_alt,pointer_fresh,
extrap,cnn}.jsonl`; CNN base nets `results/t3_cnn_nets/*.pt`; figures `figures/t3_pointer_final.png`,
`figures/t3_extrap.png`, each with its data in a `.csv` beside it.

## 2. Built-in checks
2.1 How training was done. To fit the grid on a shared CPU, several nets of the same architecture train at
once (`t3_stack.py`). Every net is built with the frozen constructors (`common.MLP`, `tcommon.Looped`),
so its init is theirs. Its parameters are copied into stacked tensors and trained with batched matmuls.
The loss is the sum of each net's own mean loss, so each net gets exactly its own gradient. The optimiser
is element-wise, so each net gets its own Adam or SGD-momentum update. After training the weights are
copied back, and accuracy is always computed with the frozen forward (`common.evaluate` on the
`tcommon.Looped` / `common.MLP` module). No learning-rate schedule is used, so the 5,000-step point of a
20,000-step run is the same state as a 5,000-step run (these rows have `from_checkpoint: true`).

2.2 `t3_test.py` (ALL PASS):
- stacked forward = frozen forward, 6 structures (plain; rep, add, lin, mlp, including i = 1), max
  difference < 1e-5;
- 60 training steps, stacked with mixed optimisers vs each net alone with `torch.optim`, max parameter
  difference <= 4.2e-7;
- per-example pass counts (used for T = K + c) vs running each K group through `tcommon.Looped` with its
  own T: max difference <= 4.8e-6.

2.3 In every recorded run: after training, the stacked forward is compared with the frozen module on
256 val inputs (`check_maxdiff`). Pointer, alt, fresh, extrap: max |difference| = 0 in every row where it
could be computed. It cannot be computed for a stack in which some net has non-finite outputs. Skipped
rows: pointer 60, alt 90, extrap 105. All skipped rows are stage-2 tuning rows; every final row has the
check, and it is 0. CNN (unfold convolution vs `nn.Conv2d`): max 7.0e-3 in from-scratch stage 1 (lr 0.1,
up to 4 passes, large weights), <= 2.0e-3 in all other stages. Skipped CNN rows: fine-tuning stage 1
12 and from-scratch stage 1 39 (stacks holding a diverged net). Every CNN final row has the check (max
9.0e-4). These are float32 differences in logits. Accuracies are always computed with the reference module.

2.4 CNN checks (`t3_cnn.py check`, run at the start of every CNN run): T = 1 equals the base for every
pair, variant and init (18 cases); the zero-init lin loop and the add loop with alpha = 0 equal the base at
T = 3 (6 cases); a random lin path changes the function; stacked forward = `nn.Conv2d` reference (5
structures, < 1e-4); one-step gradients agree with autograd of the reference within 1.3e-6 relative; 10 SGD
steps agree with `torch.optim.SGD` within 7.2e-5. The first version compared 30 steps and failed (1.4e-3).
The float64 diagnostic `code/t3_cnn_float64_diag.py` (`logs/t3_cnn_float64_diag.log`, exit 0) shows why.
The weight gap grows slowly from 6e-11 to 2e-9 over 28 steps, then jumps to 4e-6 in one step (step 29,
lr 0.05). That is a ReLU kink flipping because of rounding; the formulas are not wrong. The slow float64
growth comes from `MultiOpt` storing lr in float32, which is below rounding in float32 training. The final
check compares 10 steps with tolerance 2e-4; the one-step gradient check is the precise one.

2.5 Parameter and MAC matching (pointer, width 64, pick `mlp_12_T2`):
- plain-param: path = 6,890 parameters, so round(6,890 / 4,160) = 2 extra layers (`plain_d7`). It has
  28,102 parameters vs the loop's 26,672 (+5.4%, just outside the SPEC's "within 5%").
- At width 128: 1 extra layer, 88,838 vs 94,256 (-5.7%).
- plain-flop: 5 + (2 - 1)(2 - 1 + 1 + 2) = 9 layers, 35,840 MACs vs the loop's 33,024 (+8.5%; i = 1, so
  the MACs cannot match exactly, as SPEC says).

## 3. Primary hypothesis HT8: `sc-loop` - `sc-plain-param`, width 64, test accuracy points
Stage 1 (Adam 0.001, 5,000 steps, 128 configurations x tuning seeds 100-102) picked `mlp_12_T2` at every K.
Mean val: K = 2 99.97 (tied with 3 others, the tie went to the cheapest), K = 3 89.09, K = 4 76.55.
Final runs: seeds 0-9, each arm at its own stage-2 pick. Test is read once per (arm, seed).

| K | loop test % | plain-param test % | majority-class rate % (range over seeds) | d mean [95% CI] wins/n | mark | prediction |
|---|---|---|---|---|---|---|
| 3 | 99.97 +- 0.08 | 99.35 +- 0.33 | 17.29 (16.96-17.90) | +0.63 [+0.42, +0.85] 10/10 | **WORKS** | WORKS |
| 4 | 91.43 +- 1.01 | 90.83 +- 0.85 | 17.36 (16.94-17.50) | +0.60 [-0.02, +1.22] 7/10 | **UNCLEAR** | WORKS |
| 2 | 100.00 +- 0.00 | 100.00 +- 0.00 | 17.36 (16.84-17.62) | +0.00 [+0.00, +0.00] 0/10 | **FAILS** | UNCLEAR or FAILS |

(+- is the standard deviation over the 10 seeds.) Picked recipes: K = 3 loop SGD 0.01 / 20,000 steps,
plain-param SGD 0.03 / 20,000; K = 4 both Adam 0.003 / 20,000; K = 2 loop SGD 0.03 / 5,000,
plain-param SGD 0.01 / 20,000.

## 4. Secondary and exploratory items (labelled)
### 4.1 Secondary: the other controls and width 128 (seeds 0-9)
| width | K | loop - plain-same | loop - plain-flop | plain-flop - plain-param |
|---|---|---|---|---|
| 64 | 2 | +0.06 [+0.00, +0.16] 2/10 FAILS | +0.00 [+0.00, +0.01] 1/10 FAILS | -0.00 [-0.01, +0.00] |
| 64 | 3 | +0.38 [+0.28, +0.49] 10/10 FAILS | +0.82 [+0.47, +1.24] 10/10 WORKS | -0.19 [-0.66, +0.19] |
| 64 | 4 | -1.11 [-1.62, -0.62] 1/10 FAILS | +1.64 [+0.81, +2.39] 8/10 WORKS | -1.04 [-1.61, -0.49] |
| 128 | 4 | -0.50 [-0.68, -0.33] 0/10 FAILS | -0.20 [-0.50, +0.07] 3/10 FAILS | +0.01 [-0.28, +0.36] |

- Width 64, K = 4, test %: plain-same 92.54, loop 91.43, plain-param 90.83, plain-flop 89.79. The more
  hidden layers a plain net has, the worse it does at this budget. The loop beats the deeper plain nets
  but not the 5-layer one.
- Width 128 (it uses the width-64 stage-1 pick, see section 7). Loop - plain-param: K = 4
  -0.19 [-0.52, +0.17] FAILS; K = 3 +0.00 [+0.00, +0.01] FAILS; K = 2 +0.00 FAILS. Every arm is at
  100.00% (K = 2), >= 99.98% (K = 3), and 98.51-99.01% (K = 4).
- Hypothesis (not tested): at n = 6 a plain MLP of width 64-128 with tuned training can learn 3-4 hops
  directly. THEORY section 4 expected that width 64 would not suffice for K = 4, and that is not what
  happened (92.5% with 5 layers).

### 4.2 Confirmation on fresh seeds 10-19 (same picked recipes, nothing re-selected)
SPEC asks for this check when something WORKS on a standard task. Pointer chasing is not one of those,
but HT8 at K = 3 is a small effect, so I ran it.
| K | loop - plain-param | loop - plain-same | loop - plain-flop |
|---|---|---|---|
| 3 | +0.72 [+0.47, +0.99] 10/10 WORKS | +0.45 [+0.25, +0.68] 9/10 UNCLEAR | +0.87 [+0.60, +1.12] 10/10 WORKS |
| 4 | -0.63 [-1.17, -0.10] 3/10 FAILS | -1.50 [-2.13, -0.87] 1/10 FAILS | +0.66 [-0.03, +1.43] 7/10 UNCLEAR |
Test %, seeds 10-19: K = 3 loop 99.92, plain-param 99.20, plain-same 99.47; K = 4 loop 90.69, plain-param
91.33, plain-same 92.20. The K = 3 WORKS repeats. The K = 4 direction does not.

### 4.3 Exploratory: was the 5,000-step stage 1 a handicap? (`sc-loop-alt`, not pre-registered)
The 20,000-step stage 1 had finished 4 configurations before I stopped it: mlp_15_T5, mlp_25_T5,
lin_15_T5, mlp_14_T5. These are the 4 with the most MACs, so they are not a random sample. At 20,000
steps their mean val was 97.6-99.3% at K = 3 and 80.7-83.7% at K = 4. I took the best of the 4 per K and
ran the same stage 2 and seeds 0-9. Its plain-param control is the same 7-layer net as the primary one,
so it pairs with the primary final runs.
| K | config | test % | alt - plain-param | alt - primary sc-loop |
|---|---|---|---|---|
| 3 | mlp_14_T5 | 99.09 +- 0.63 | -0.26 [-0.63, +0.11] 5/10 FAILS | -0.88 [-1.28, -0.53] 0/10 FAILS |
| 4 | mlp_14_T5 | 90.65 +- 1.92 | -0.18 [-1.40, +0.90] 7/10 UNCLEAR | -0.78 [-1.81, +0.21] 4/10 FAILS |
| 2 | mlp_25_T5 | 99.93 +- 0.19 | -0.07 [-0.19, +0.00] 0/10 FAILS | -0.07 [-0.19, +0.00] 0/10 FAILS |
The deeper loop (T = 5, 3.2x the MACs) is not better than the shallow pick. Within this limited check,
the 5,000-step stage 1 did not cost the loop accuracy. 26 of its 90 stage-2 runs diverged, all of them
with SGD (lr 0.01-0.1).

### 4.4 Exploratory: extrapolation to more hops (width 64, seeds 0-9)
Training draws K uniformly from {1, 2, 3} per example. Stage 1 (Adam 0.001 / 5,000 steps, 32 (variant,
pair) x c in {0, 1}) picked `mlp_12` with c = 0 (val 100.00 at K <= 3, tied, the tie went to the
cheapest). So the loop runs T = K passes. Test %, mean +- sd over 10 seeds. K = 4-6 never appear in
training.
| arm | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 |
|---|---|---|---|---|---|---|
| ex-loop (T = K) | 100.00 | 99.99 | 99.98 | **88.65 +- 4.53** | **82.96 +- 7.07** | **78.26 +- 6.44** |
| ex-loop-fixT (trained and tested at T = 3) | 99.99 | 99.98 | 99.91 | 40.79 +- 4.35 | 32.11 +- 2.66 | 52.22 +- 7.43 |
| ex-loop nets scored at T = 3 (same nets as row 1) | 36.14 | 0.00 | 99.98 | 1.56 | 48.53 | 29.03 |
| ex-plain-same (5 layers) | 99.98 | 99.82 | 98.45 | 15.11 +- 3.59 | 45.08 +- 2.87 | 30.18 +- 4.29 |
| ex-plain-param (7 layers) | 99.99 | 99.88 | 98.91 | 13.05 +- 2.82 | 45.10 +- 3.57 | 27.81 +- 3.78 |
| ex-plain-flop (13 layers, MACs of T = 3) | 99.78 | 99.79 | 98.02 | 10.80 +- 2.98 | 47.07 +- 0.58 | 24.66 +- 2.39 |
| majority-class rate | 17.39 | 17.30 | 17.36 | 17.54 | 17.31 | 17.30 |
- Paired, ex-loop minus each other arm, at K = 4 / 5 / 6, all 10/10 seeds:
  - vs plain-param: +75.60 [+72.78, +78.46] / +37.86 [+32.57, +42.67] / +50.46 [+47.13, +53.78];
  - vs plain-same: +73.55 / +37.88 / +48.08;
  - vs plain-flop: +77.86 / +35.88 / +53.60;
  - vs ex-loop-fixT: +47.86 [+44.18, +52.08] / +50.85 [+45.25, +55.33] / +26.04 [+19.90, +32.66].
- At K = 3 the loop is also slightly better (vs plain-param +1.07 [+0.84, +1.35] 10/10).
- MACs of the loop grow with K: 19,968 at K = 1, then 34,560, 49,152, 63,744, 78,336, and 92,928 at K = 6.
  At K = 4-6 it uses more compute than any plain arm. That extra compute is the point of the test.
- Hypotheses (not tested): (a) the shared block learned one hop per pass, which would explain why the
  same nets fail when run with the wrong pass count (0.00% at K = 2 with T = 3); (b) the plain nets' ~45%
  at K = 5 may come from cases where pi^5(s) equals pi^3(s) or pi^1(s) (short cycles). I did not check
  either.

### 4.5 Exploratory: small CNN on digits10 (seeds 0-4)
- Base: 4 conv layers (3 x 3, 16 channels), global average pooling, linear. The recipe lr 0.1 / 2,000
  steps was picked on val (97.68). Test 96.89 +- 1.38. 7,290 parameters, 451,744 MACs.
- Zero-shot (no training; rep and add with alpha = 1 at T in {2, 3, 4, 8}; lin with a random frozen 1 x 1
  path at T in {2, 3}; pairs (2,3), (2,4), (3,4)): **30 of 30 cells HURT** (rep 12/12, add 12/12,
  lin 6/6).
  - Drops are 70.8 to 88.4 points; looped test accuracy is 8.5-26.1% (chance 10%).
  - Spearman(T, drop): rep +0.58, add +0.82 (12 cells each).
  - Spearman(fixed-point ratio, drop): rep +0.24, add +0.35.
  - Fixed-point ratios |z_2 - z_1| / |z_1| are 3.0 to 21.3.
- Fine-tuning with the loop vs plain fine-tuning:
  - Stage 1 (lr 0.01 / 2,000 steps) picked `add_23_T2`. Its val (97.68) equals the untouched base's: the
    function-preserving start barely moved, and the tie went to the cheapest.
  - Both arms picked lr 0.003 / 1,000 steps.
  - Test: ft-loop 96.78 +- 1.31, ft-noloop 96.89 +- 1.38.
  - ft-loop - ft-noloop: **-0.11 [-0.33, +0.00] 0/5, FAILS**.
- From scratch vs a CNN with the same parameters:
  - Stage 1 ran at the base recipe (lr 0.1 / 2,000 steps) and picked `rep_23_T2` (val 93.50). The next
    best had 66.57, and 21 of the 81 stage-1 runs diverged at this lr.
  - The control for a rep loop is the base CNN (same parameters).
  - Stage 2: loop lr 0.03 / 2,000 steps (val 97.31); control lr 0.1 / 2,000 (val 97.68).
  - Test: sc-loop 96.67 +- 1.13, sc-plain-param 96.89 +- 1.38.
  - sc-loop - sc-plain-param: **-0.22 [-1.11, +0.83] 1/5, UNCLEAR** (5 seeds, wide CI).
  - The control picked the base recipe and uses the same init and stream as the base nets, so its numbers
    equal the base's.

## 5. Costs (parameters; inference MACs per example; training MACs of the final runs)
| part | arm | parameters | MACs / example | training MACs (final) |
|---|---|---|---|---|
| pointer w64 | sc-loop mlp_12_T2 | 26,672 | 33,024 | 2.536e11 (K = 3, 4); 6.341e10 (K = 2) |
| pointer w64 | sc-plain-same (5) | 19,782 | 19,456 | 1.494e11 (K = 3, 4); 3.736e10 (K = 2) |
| pointer w64 | sc-plain-param (7) | 28,102 | 27,648 | 2.123e11 |
| pointer w64 | sc-plain-flop (9) | 36,422 | 35,840 | 2.753e11 (K = 3, 4); 6.881e10 (K = 2) |
| pointer w64 | sc-loop-alt mlp_14_T5 / mlp_25_T5 | 26,672 / 28,102 | 106,496 / 117,760 | 8.179e11 / 2.261e11 |
| pointer w128 | sc-loop mlp_12_T2 | 94,256 | 115,200 | 8.847e11 (K = 3, 4); 2.212e11 (K = 2) |
| pointer w128 | sc-plain-same (5) | 72,326 | 71,680 | 5.505e11; 1.376e11 |
| pointer w128 | sc-plain-param (6) | 88,838 | 88,064 | 6.763e11; 1.691e11 |
| pointer w128 | sc-plain-flop (9) | 138,374 | 137,216 | 1.054e12; 2.635e11 |
| extrapolation | ex-loop mlp_12, T = K | 27,704 | 34,560 (mean over training K; 19,968-92,928 for K = 1-6) | 6.636e10 |
| extrapolation | ex-loop-fixT, T = 3 | 27,704 | 49,152 | 9.437e10 |
| extrapolation | ex-plain-same / param / flop | 20,294 / 28,614 / 53,574 | 19,968 / 28,160 / 52,736 | 1.534e11 / 2.163e11 / 4.050e11 |
| CNN | base / ft-noloop | 7,290 | 451,744 | 8.673e10 (ft) |
| CNN | ft-loop add_23_T2 | 7,291 | 746,656 | 1.434e11 |
| CNN | sc-loop rep_23_T2 | 7,290 | 746,656 | 2.867e11 |
| CNN | sc-plain-param (= base CNN) | 7,290 | 451,744 | 1.735e11 |
The batch is 128 for the pointer runs and 64 for the CNN. The training MACs of the extrapolation loop use
the logical pass count T = K. The stacked code ran 3 passes for every example and masked the extra ones;
the outputs are identical (checked).

## 6. Divergences and failures (counted as runs = rows)
- Pointer:
  - stage 1: 0 of 1,152 runs (5,000 steps) and 0 of 36 (20,000 steps);
  - stage 2: 4 runs (width 64 K = 3 plain-param 1; width 128 K = 3 plain-flop 1, K = 4 loop 1,
    K = 4 plain-flop 1);
  - final: 0 of 240.
- Alt arm: stage 2 26 of 90 (SGD only); final 0 of 30. Fresh seeds: 0 of 80.
- Extrapolation: stage 1 0 of 192; stage 2 16 (ex-loop 4, ex-loop-fixT 6, plain-flop 5, plain-param 1,
  plain-same 0); final 0 of 50.
- CNN (zero-shot involves no training):
  - base tuning 0 of 18;
  - fine-tuning: stage 1 7 of 54 (lr 0.01), stage 2 0 of 36, final 0 of 10;
  - from scratch: stage 1 21 of 81 (lr 0.1), stage 2 0 of 36, final 0 of 10.
- A diverged run keeps `diverged: true` and is scored with its measured accuracy if its outputs are
  finite, else with chance. No picked (optimiser, lr, steps) recipe had a diverged tuning run (checked
  for pointer, alt and extrapolation by matching the final settings against the diverged stage-2 rows).
- Errors (rows with an `error` field): 0 in every file. Processes that failed: the two 20,000-step stage-1
  shards (stopped by me, exit 143) and the first CNN smoke test (exit 1, check too strict, section 2.4).

## 7. Deviations from the SPEC, with reasons
1. **Stage 1 at 5,000 steps instead of 20,000** (the task allows this fallback).
   - Measured at 20,000 steps: 191-208 s for the most expensive configurations. Projected: about
     100-110 min per shard on the shared machine (load average up to 96 during the run).
   - The 4 configurations that finished at 20,000 steps are kept; they are used only in section 4.3.
   - Possible bias: a 5,000-step stage 1 favours configurations that learn fast. The pick was the cheap
     `mlp_12_T2` at every K. Section 4.3 is a limited check of that bias.
2. **Width 128 has no stage 1 of its own.** It uses the width-64 stage-1 pick (`mlp_12_T2`) per K, to save
   about 1 h. Its stage-2 grid and final seeds are as specified.
3. **Stacked training** (section 2.1) instead of training each frozen module alone. It is mathematically
   the same procedure, it is checked, and it is scored with the frozen forward.
4. The 5,000-step points of stage 2 are read from the 20,000-step runs (constant lr; the state is
   identical).
5. **Parameter matching.** plain-param follows SPEC's formula even where it lands just outside 5%
   (+5.4% at width 64, -5.7% at width 128). plain-flop for i = 1 is the closest depth (+8.5% MACs).
6. **Extrapolation details.**
   - Stage 1 ran at 5,000 steps (budget).
   - Test sets have 5,000 examples per K; the size was not given.
   - "Loop with T fixed at 3 + c" is a separately trained arm with the same (variant, i, j, c) and its own
     stage-2 pick. The adaptive nets were also scored at T = 3 + c, at no extra cost.
   - Grouping by K was done with per-example pass counts, which give identical outputs (checked).
7. **CNN details.**
   - The plain-param control for a lin loop is one more 1 x 1 conv layer (272 parameters vs the 256 of
     F). A 3 x 3 layer would add 2,320, so it is not "the same parameters". For rep / add the control is
     the base CNN.
   - The init (He-uniform, zero bias, like `common.MLP`) was not specified.
   - The fine-tuning stream is `Batches(n, 64, 1000 + s)`, as in T1.
   - The base recipe for the tuning seeds comes from the 2,000-step checkpoint of the tuning runs
     (constant lr).
8. **Additions not in the SPEC, labelled as such:** the alt arm (4.3) and the fresh-seed confirmation
   (4.2).
LITERATURE.md was not used.

## 8. What I could not do or cut
- Cut: the 20,000-step stage 1 (deviation 1) and a width-128 stage 1 (deviation 2). Nothing else was cut.
- Not done: a full 20,000-step stage 1 over all 128 configurations. Section 4.3 checks only 4 of them, and
  not a random 4.
- Not tested: why deeper plain nets train worse here; why the extrapolating loop works (hypotheses in
  4.1 and 4.4).
- The CNN items use seeds 0-4 only, as specified, so their CIs are wide.
