# E2: feeding a model's own intermediate results back in as inputs (owner's idea 1.2)

Run on 2026-12-23, CPU only, single thread, `nice -n 15`, about 31 minutes of wall-clock (at most 2 processes).
No internet. Prior work below is cited from memory and is unverified.

## 1. Question

A small model is trained. Then something it computed is given back to a model as an extra input:

- **E2a** the *region* its hidden layer puts an input in (k-means cluster id of the hidden activations);
- **E2b** its own *logit* (stacking, with out-of-fold logits during training);
- **E2c** its own logit fed back into its hidden layer, for 3 passes (a weight-tied recurrence).

Does that beat simply giving a plain model the same number of parameters?

**Short answer.** No, except in one cell. Across 5 distinct (task, width) cells, the 3 pre-registered ideas got
1 WORKS, 7 FAILS and 7 UNCLEAR against their equal-parameter plain baselines (SPEC marks; planted-cap is the
same run as planted-mid and is not counted twice). The one WORKS (stacking on `global`, width 4, the weakest
~80% base model) disappears once the base model that the stacker needs at inference is counted: a single plain
model with the same total parameters is 3.8 points better. The self-feedback idea has a clean mechanistic
failure: with 3 passes the network's final decision equals its first-pass decision on every validation input
we checked (section 6).

## 2. Symbols

- x: input vector, d = its dimension (20 for `planted` and `global`, 64 for `digits2`).
- w: hidden width of the one-hidden-layer ReLU network ("model of width w"). Params of a plain model:
  P(w) = (d + 2) w + 1.
- Base model: plain width-w model, trained like every other arm. Its hidden activations are h(x) (w numbers);
  its logit is s(x) (one number; prediction = 1 if s > 0).
- r(x): region id in {0,1,2,3} = KMeans(K = 4) cluster of h(x), fitted on the train split.
- z(x): the base logit, standardised by the mean and standard deviation of the out-of-fold train logits.
- Accuracy points: 100 x accuracy. "diff" = arm minus baseline, paired by seed.
- CI: 95% percentile bootstrap over the 10 final seeds of the paired differences (`common.paired_ci`).
- Marks (SPEC section 0): WORKS if mean diff >= +0.5 and CI lower > 0; FAILS if CI upper < +0.5; else UNCLEAR.

## 3. What was run

Tasks `planted` (4 hidden sub-populations, each with its own linear rule), `global` (one curved rule),
`digits2` (sklearn 8x8 digits, {0..4} vs {5..9}). All binary, about 1:1.

Regimes. **cap** = the smallest width in {2,3,4,6,8} whose mean val accuracy after 4000 steps at lr 0.05
(tuning seeds 100-102) is closest to 0.82. **mid** = width 8. Measured cap widths (mean val acc for w = 2, 3, 4, 6, 8):

| task | val acc by width | cap width |
|---|---|---|
| planted | 0.662, 0.717, 0.769, 0.855, 0.844 | **8** (= mid: one run serves both) |
| global | 0.617, 0.746, 0.790, 0.875, 0.911 | **4** |
| digits2 | 0.912, 0.929, 0.948, 0.960, 0.968 | **2** (no width gets near 0.82) |

Training. Every arm: 4000 steps of SGD (momentum 0.9), batch 64. LR from {0.01, 0.03, 0.1} chosen per arm by
mean val accuracy on tuning seeds 100-102 (tie: lower mean val loss). Final seeds 0-9; test read once per
(arm, seed). Seeds fix the data split, the init and the batch order, so all arms are paired.

Arms (all one hidden layer of width w unless said; params given for w = 8, d = 20):

| arm | what | params |
|---|---|---:|
| plain@v | plain model of width v; plain@w is also the base model | (d+2)v+1 |
| region (E2a) | input [x, onehot(r(x))] | 209 |
| region_shuf (E2a control) | same, region ids permuted inside each split (same frequencies, no link to x) | 209 |
| stack (E2b) | input [x, z(x)]; train uses 5-fold out-of-fold base logits, val/test use the base trained on all train | 185 |
| rec3_last / rec3_avg (E2c) | h_t = relu(W1 x + U s_{t-1} + b1), s_t = w2 . h_t + b2, s_0 = 0, 3 passes, tied weights; loss on pass 3 / averaged over passes; variant picked on val | 185 |
| rec1 (E2c control) | the same net, 1 pass (U unused) | 185 |
| untied3_* (E2c control) | the same 3-pass recurrence with separate weights per pass (same compute per pass, ~3x params) | 547 |
| mlp3 (E2c control) | plain 3-hidden-layer net [v3, v3, v3], params >= rec3 | 217 |
| hfeat (EXTRA) | input [x, standardised h(x)] | 241 |
| ens2 (EXTRA) | mean logit of the base and a second plain@w (seed + 1000) | 354 |

Equal-param baselines: the smallest plain width whose params are >= the arm's: `plain_eqA` for region (and
region_shuf), `plain_eq1` for stack and rec3 (both have (d+3)w+1 params), `plain_eqH` for hfeat. EXTRA
"pipeline" controls also count the base model that must run at inference: `plain_pipeA` >= base + 4 centroids +
region; `plain_pipeB` >= base + stack.

## 4. Commands, code identity, runtime

All from `research_ideas/partition_gradient/code`, each as
`OMP_NUM_THREADS=1 nice -n 15 /Users/<owner>/.venvs/orin/bin/python <script> ...`:

```
e2_feedback.py run planted mid smoke      # smoke test (200 steps) -> results/e2_feedback_smoke.jsonl
e2_feedback.py cap                        # cap widths
e2_feedback.py run planted mid ; e2_feedback.py run global cap ; e2_feedback.py run global mid      # process A
e2_feedback.py run digits2 cap ; e2_feedback.py run digits2 mid                                     # process B
e2_followup.py run TASK REGIME            # for the 5 cells (EXTRA follow-up 1)
e2_followup.py diag                       # E2c dynamics, tuning seeds, val only
e2_followup2.py run TASK REGIME           # for the 5 cells (EXTRA follow-up 2), 2 processes
e2_diag2.py                               # run twice; the 2nd run adds the w2*U sign check
e2_report.py ; e2_report.py compact       # tables (read-only)
```

| results file | rows | code (Recorder 'code' field) | what |
|---|---:|---|---|
| results/e2_feedback.jsonl | 1623 | cca657e5735a149e | cap widths, tuning, final runs (pre-registered E2) |
| results/e2_followup.jsonl | 335 | 4acee60a04a1a0a2 | follow-up 1 + E2c dynamics diagnostic |
| results/e2_followup2.jsonl | 610 | a6c59009af9a14b0 | follow-up 2 |
| results/e2_diag2.jsonl | 20 | 3ebeed842fb7f8b9, ebcb328c98e14d7b | E2c mechanism check (2 runs) |
| results/e2_feedback_smoke.jsonl | 105 | 48713e836fde0885 | smoke test only (not used) |

Every process exited with status 0 (logs/e2_*.log end in `EXIT=0`). Each main cell took 245-306 s; the sum of
per-run training time over all E2 scripts is about 37 minutes. Full tables (every arm, every comparison, LR grids):
`results/e2_feedback_tables.md`.

## 5. Results (test accuracy, final seeds 0-9, tuned LRs; every arm that ran is in the full tables)

### H2a region-id input (E2a)

| task / regime | w | arm (params) | equal-param baseline (params) | arm test | baseline test | diff [95% CI], wins | verdict | vs same-width plain | vs shuffled ids | vs pipeline-equal plain |
|---|---|---|---|---|---|---|---|---|---|---|
| planted / cap = mid | 8 | region (209) | plain@10 (221) | 87.94 | 89.08 | -1.13 [-2.16, -0.20], 3/10 | **FAILS** | -0.07 [-1.64, +1.32] | +0.46 [-0.82, +1.91] | -1.37 [-2.63, -0.21] |
| global / cap | 4 | region (105) | plain@5 (111) | 80.22 | 86.37 | -6.15 [-8.74, -3.59], 1/10 | **FAILS** | -0.10 [-1.64, +1.28] | +1.38 [+0.18, +2.54] | -11.92 [-13.71, -10.18] |
| global / mid | 8 | region (209) | plain@10 (221) | 91.19 | 92.14 | -0.95 [-3.08, +0.47], 3/10 | **FAILS** | -0.47 [-2.83, +1.44] | -1.00 [-2.77, +0.05] | -1.00 [-2.72, +0.01] |
| digits2 / cap | 2 | region (141) | plain@3 (199) | 91.97 | 92.78 | -0.81 [-2.28, +0.58], 3/10 | **UNCLEAR** | +0.83 [-0.33, +2.25] | +1.17 [-0.00, +2.44] | -3.14 [-4.56, -1.97] |
| digits2 / mid | 8 | region (561) | plain@9 (595) | 96.44 | 96.53 | -0.08 [-0.92, +0.78], 5/10 | **UNCLEAR** | +0.25 [-0.36, +0.89] | -0.19 [-0.64, +0.22] | -0.69 [-1.19, -0.14] |

The region ids do carry some information (region beats shuffled ids on 3 of 5 cells; only `global` cap clears
the marks, +1.38 [+0.18, +2.54]), but 4 one-hot inputs are worth less than one extra hidden unit. On `planted`
the regions match the true sub-populations closely (normalised mutual information with the true group 0.90 on
val; diagnostic only, never used for training), yet they still do not help: same-width diff -0.07.

### H2b stacking (E2b)

| task / regime | w | arm (params) | equal-param baseline (params) | arm test | baseline test | diff [95% CI], wins | verdict | vs same-width plain | vs pipeline-equal plain | vs ensemble of 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| planted / cap = mid | 8 | stack (185) | plain@9 (199) | 87.39 | 87.61 | -0.22 [-1.22, +1.19], 3/10 | **UNCLEAR** | -0.62 [-1.28, -0.08] | -1.83 [-2.58, -0.91] | -1.93 [-2.69, -0.97] |
| global / cap | 4 | stack (93) | plain@5 (111) | 87.83 | 86.37 | +1.47 [+0.07, +3.04], 7/10 | **WORKS** | +7.51 [+7.02, +7.97] | **-3.80 [-4.43, -3.26]** | +4.26 [+2.96, +5.54] |
| global / mid | 8 | stack (185) | plain@9 (199) | 91.46 | 91.63 | -0.17 [-1.12, +0.57], 8/10 | **UNCLEAR** | -0.20 [-0.40, +0.02] | -0.82 [-1.82, -0.00] | -1.27 [-1.97, -0.60] |
| digits2 / cap | 2 | stack (135) | plain@3 (199) | 90.94 | 92.78 | -1.83 [-3.19, -0.39], 2/10 | **FAILS** | -0.19 [-1.97, +1.81] | -4.17 [-5.72, -2.72] | -2.44 [-3.64, -1.39] |
| digits2 / mid | 8 | stack (537) | plain@9 (595) | 96.64 | 96.53 | +0.11 [-0.64, +0.92], 5/10 | **UNCLEAR** | +0.44 [+0.00, +0.86] | -0.50 [-1.14, +0.11] | -0.17 [-0.75, +0.42] |

Stacking helps only where the base is weak and the task needs more units than it has (`global`, w = 4, base val
80.8%): the stacker is a second width-4 stage on top of the first, +7.5 points over the base. That is extra
capacity, not a free lunch: base (89 params) + stacker (93) = 182 params, and plain@9 (199 params) is 91.63%.

### H2c self-feedback (E2c; rec3 = the variant picked on val, which was rec3_avg in all 5 cells)

| task / regime | w | arm (params) | equal-param baseline (params) | arm test | baseline test | diff [95% CI], wins | verdict | vs 1 pass (rec1) | vs 3-layer plain (mlp3) | vs untied 3-pass (val-picked) |
|---|---|---|---|---|---|---|---|---|---|---|
| planted / cap = mid | 8 | rec3_avg (185) | plain@9 (199) | 87.77 | 87.61 | +0.16 [-1.31, +1.73], 6/10 | **UNCLEAR** | +0.27 [-0.15, +0.78] | -0.84 [-1.82, +0.28] | +1.90 [-1.82, +6.86] |
| global / cap | 4 | rec3_avg (93) | plain@5 (111) | 78.35 | 86.37 | -8.02 [-10.29, -5.73], 0/10 | **FAILS** | -0.10 [-0.40, +0.16] | -0.62 [-2.92, +1.62] | -10.12 [-12.95, -6.81] |
| global / mid | 8 | rec3_avg (185) | plain@9 (199) | 91.80 | 91.63 | +0.16 [-0.83, +0.96], 8/10 | **UNCLEAR** | -0.03 [-0.29, +0.19] | +3.31 [+0.42, +7.64] | -0.21 [-1.32, +0.70] |
| digits2 / cap | 2 | rec3_avg (135), 4/10 seeds diverged | plain@3 (199) | 70.17 | 92.78 | -22.61 [-34.83, -10.53], 1/10 | **FAILS** | -20.83 [-33.56, -8.36] | -11.97 [-28.89, +5.36] | -24.31 [-37.17, -11.56] |
| digits2 / mid | 8 | rec3_avg (537) | plain@9 (595) | 96.14 | 96.53 | -0.39 [-1.14, +0.31], 6/10 | **FAILS** | +0.00 [-0.28, +0.28] | +0.14 [-0.36, +0.78] | -0.69 [-1.44, +0.06] |

- digits2 / cap: on the tuning seeds lr 0.01 and 0.1 tied on val accuracy (92.48); the tie-break (val loss)
  picked 0.1, and 4 of 10 final seeds went non-finite. The verdict stands without the divergence: the other
  variant, rec3_last at lr 0.01 (no divergence), is -2.94 [-4.72, -1.28] (FAILS).
- rec3 minus rec1 is within 0.3 points in the 4 non-diverged cells: the second and third passes add nothing.
  Section 6 shows why.
- The untied 3-pass stack (3x params) and mlp3 are not better tools either: mlp3 (deep and narrow) trains
  badly in the cap cells (82.14 on digits2 cap, 78.97 on global cap).

### Summary of verdicts (primary comparison: test, final seeds, vs equal-param plain)

| hypothesis | planted (cap = mid) | global cap | global mid | digits2 cap | digits2 mid |
|---|---|---|---|---|---|
| H2a region id | FAILS (-1.13) | FAILS (-6.15) | FAILS (-0.95) | UNCLEAR (-0.81) | UNCLEAR (-0.08) |
| H2b stacking | UNCLEAR (-0.22) | **WORKS (+1.47)** | UNCLEAR (-0.17) | FAILS (-1.83) | UNCLEAR (+0.11) |
| H2c self-feedback | UNCLEAR (+0.16) | FAILS (-8.02) | UNCLEAR (+0.16) | FAILS (-22.61) | FAILS (-0.39) |

Base model val accuracy (= plain@w): planted 87.9, global-cap 80.8, global-mid 92.1, digits2-cap 92.3,
digits2-mid 96.5. Only global-cap matches the owner's "about 80%" premise.

## 6. Why the 3-pass self-feedback cannot change decisions (mechanism, E2c)

Fix an input x and write a = W1 x + b1. One pass is s_t = phi(s_{t-1}) with phi(z) = w2 . relu(a + U z) + b2,
and s_0 = 0, so s_1 = phi(0) is exactly a plain one-hidden-layer net.

**Fact 1 (algebra).** If the same ReLU units are active in all 3 passes, phi is affine along the path:
phi(z) = s_1 + g z with g = sum over active units of w2_i U_i. Then s_2 = s_1 (1 + g) and
s_3 = s_1 (1 + g + g^2). Because 1 + g + g^2 = (g + 1/2)^2 + 3/4 > 0, **sign(s_3) = sign(s_1)**.
Worked example: s_1 = 2, g = -2 gives s_2 = -2 (pass 2 flips the decision) and s_3 = 2 x 3 = 6 (pass 3 flips it
back, more confident). The same holds for any odd number of passes t: s_t = s_1 (1 + g + ... + g^(t-1)), and for
odd t that factor is positive for every real g. For even t it can be negative (g < -1), which flips the decision.

**Fact 2 (algebra).** If phi is monotone in z (for example all products w2_i U_i have one sign), then
sign(s_3) = sign(s_1) even when units switch on or off. Non-decreasing phi, s_1 > 0: s_2 = phi(s_1) >= phi(0) =
s_1 > 0, so s_3 >= s_1 > 0. Non-increasing phi, s_1 > 0: if s_2 <= 0 then s_3 = phi(s_2) >= phi(0) = s_1 > 0; if
s_2 > 0 then s_2 <= s_1 and s_3 = phi(s_2) >= phi(s_1) = s_2 > 0. The case s_1 < 0 is symmetric.

**Observed.**
- In 30 diagnostic trainings (5 cells x 2 variants x tuning seeds 100-102, val only), **0.00%** of val
  decisions differed between pass 1 and pass 3. In the final runs, mean val accuracy of pass 1 equals pass 3 in
  every cell (`results/e2_feedback_tables.md`).
- With loss on the last pass only, pass 2 flipped 20-33% of val decisions on planted, global-mid and digits2-mid
  (diagnostic means), and pass 3 flipped them back: an oscillation, not a refinement. In the seed-100 planted and
  global-mid `rec3_last` nets, g < -1 for 47% and 31% of val inputs.
- Fact 1 checked numerically (seed 100, 10 nets): where the ReLU pattern did not change, s_1 (1 + g + g^2)
  reproduces s_3 to at most 3.1e-5. The pattern stayed fixed for 2%-82% of val inputs depending on the net.
- Fact 2 covers every input of the 4 `digits2` nets (all w2_i U_i > 0). The 6 `planted`/`global` nets have
  mixed signs, so for their inputs whose pattern changed the 0% is an observation, not a proof.

**Consequence.** A 3-pass weight-tied net that feeds back its own scalar logit makes the same decisions as its
first pass, a plain width-w net. It can only change confidence. That is why rec3 ~ rec1.

## 7. EXTRA follow-ups (written after seeing the tables; exploratory, no verdict words)

**Follow-up 1: base hidden activations as input (`hfeat`).** Against its own equal-param plain, hfeat looked
good on planted (+2.40 [+0.81, +4.01]) and global-cap (+2.96 [+1.76, +4.46]); ~0 elsewhere (-0.26, -0.03,
-0.19). But base + hfeat is a 2-hidden-layer net with a skip from x, trained in two stages. Controls with the
pipeline's parameter count (hfeat minus control, test, paired):

| task / regime | vs 1-layer plain, pipeline params | vs 2-layer plain, pipeline params | vs same architecture trained jointly end-to-end |
|---|---|---|---|
| planted / mid | +1.36 [+0.53, +2.21] | +0.60 [-0.28, +1.49] | +0.83 [-0.15, +1.68] |
| global / cap | -2.31 [-2.75, -1.87] | -2.08 [-2.87, -1.34] | -0.99 [-1.59, -0.40] |
| global / mid | +0.00 [-0.60, +0.47] | +0.56 [-0.41, +1.44] | +0.91 [+0.30, +1.41] |
| digits2 / cap | -2.36 [-3.42, -1.47] | -1.22 [-2.00, -0.44] | -1.47 [-2.22, -0.69] |
| digits2 / mid | -0.81 [-1.50, -0.19] | -0.36 [-0.94, +0.17] | -0.36 [-0.81, +0.11] |

So reusing hidden activations is mostly "more depth and parameters", not a new effect. One pattern worth a
pre-registered test: two-stage training beat joint training of the same architecture at width 8 on planted and
global (+0.83, +0.91), and lost at the cap widths.

**Follow-up 1b: ensemble of 2 (`ens2`) vs one plain model with at least the same total params:** +0.10
(planted), -8.06 (global cap), +0.45 (global mid), -1.72 (digits2 cap), -0.33 (digits2 mid). When capacity is
the limit, one wider model beats two narrow ones.

**Follow-up 2: ways around the mechanism of section 6.** Even pass counts (`rec2_last`, `rec4_last`, scalar
logit feedback) and hidden-state feedback (`rech3`: h_t = relu(W1 x + V h_{t-1} + b1), V is w x w, tied)
do change decisions between first and last pass (up to 19% of val inputs for rec2, 37% for rech3_last). None
beat equal-param plain models:

| task / regime | rec2_last vs plain_eq1 | rech3 (val-picked) vs plain with >= its params | rech3 vs 3-layer plain with >= its params |
|---|---|---|---|
| planted / mid | +0.09 [-1.08, +1.34] | +0.71 [-0.61, +2.24] (last) | +0.13 [-1.24, +2.03] |
| global / cap | -8.26 [-10.57, -5.79] | -5.17 [-6.66, -3.39] (last) | +2.22 [+0.75, +4.01] |
| global / mid | -3.55 [-6.90, -0.77] | -0.49 [-1.12, -0.05] (avg) | +0.50 [-0.88, +2.75] |
| digits2 / cap | -2.86 [-4.61, -1.22] | -1.47 [-3.11, +0.00] (avg) | +9.17 [+0.11, +21.36] |
| digits2 / mid | -0.64 [-1.67, +0.25] | -0.11 [-0.53, +0.28] (avg) | +0.47 [-0.22, +1.22] |

rech3 beats the deep narrow plain net where that net trains badly, but not the wide shallow one.
rec4_last diverged on 2 of 10 seeds on digits2-mid (lr 0.1).

## 8. Deviations from the SPEC and the task text

1. **Depth.** "Width" was read as one hidden layer for every arm and for the cap search, because the E2c
   recurrence is defined on a one-hidden-layer net. E1 used two hidden layers [w, w] for planted/global, so its
   cap widths differ (E1: planted 6, global 4; E2: planted 8, global 4). E2 cap and E1 cap are different models.
2. **planted cap = planted mid.** The cap rule gave width 8 on planted (0.844 is closer to 0.82 than 0.855 at
   width 6), so the cap and mid cells are the same run. It is listed twice in the generated tables but counted
   once here. On digits2 no width reaches 0.82; width 2 (0.912) was used.
3. **Equal-param rounding.** Baselines use the smallest width with params >= the arm's (task text). At tiny
   widths this gives the baseline much more: +6% to +19% params on global-cap, +41% to +47% on digits2-cap. On
   global, going from 4 to 5 hidden units alone is worth +6 points (80.32 -> 86.37). Same-width comparisons are
   reported next to every verdict for this reason. Plain accuracy is also not monotone in width at this noise
   level (planted: 88.01, 87.61, 89.08, 88.28 for widths 8-11), so differences under about 1 point are fragile.
4. **E2b details not fixed by the SPEC:** the fed-back logit is standardised with the out-of-fold train mean and
   standard deviation; fold models use the base's init seed and LR; folds come from a seeded permutation.
5. **E2c controls:** the SPEC asks for an "untied 3-layer net of equal params" and the task text for an
   "untied stack of the same per-pass compute". Both were run: `mlp3` (equal params) and `untied3` (same compute,
   ~3x params). The loss variant (last / averaged) was picked on val jointly with the LR, for rec3 and untied3.
   U is initialised like W1 (He-uniform with bound sqrt(6/(d+1))).
6. **LR tie-break** by val loss picked lr 0.1 for digits2-cap rec3_avg on a val-accuracy tie; it diverged on
   4/10 final seeds. Kept as pre-registered, and reported.
7. **Extras not in the SPEC:** hfeat, ens2, pipeline-equal controls, follow-ups 1 and 2, and the diagnostics.
   They are labelled EXTRA and get no verdict words.
8. **Diagnostic for digits2:** "true group" in the NMI line is the original digit (0-9), not a planted group.
9. No seed reduction: 3 tuning seeds and 10 final seeds everywhere.

Checks of the code: `rec1` and plain@w (same function class) agree within noise except on global-cap (-1.87
[-3.47, -0.78], different init and a different picked LR), which shows how sensitive the cap cells are. Follow-up
2's plain baselines reproduced the main run's plain@5 (global cap) and plain@3 (digits2 cap) exactly on 10/10
seeds (runs are deterministic). No bug found in `common.py`.

## 9. Surprises

- The region clusters found the planted sub-populations (NMI 0.90) but did not help. Interpretation
  (untested): an additive one-hot only shifts each unit's threshold per region; using it to switch the rule per
  region needs units that are gated off region by region, and a narrow model has no units to spare.
- Odd-pass scalar self-feedback can never change a decision in the locally-linear regime (section 6), and in
  practice never did. Loss on the last pass only produced a pass-2 sign oscillation.
- One extra hidden unit is worth 6 points on global at width 4. Integer widths make "equal parameters" a
  coarse, jumpy baseline in the cap regime.
- Stacking was the only idea that helped, and only on the weakest base. It works as "add a second stage of
  capacity", which a plain model of the same total size does better.

## 10. What I would test next

1. Multi-dimensional feedback in a multi-class task (digits10: feed back 10 logits or the hidden state), with
   pass count (odd / even) fixed in advance.
2. Use region ids multiplicatively (gating or mixture of experts), not as additive inputs. This is E1's
   `route` / `softmix` direction.
3. Pre-register two-stage vs joint training of the same architecture (hfeat vs hfeat_e2e) at width 8, on fresh
   seeds (for example 20-39).
4. A smoother equal-parameter baseline: fit accuracy against parameter count over several plain widths and
   compare each arm to the fitted curve, instead of one rounded-up width.

Prior work, from memory (unverified): stacked generalisation with cross-fitted predictions (Wolpert, 1992);
"auto-context", which feeds a classifier's outputs back as features over several rounds (Tu, about 2008);
weight-tied depth and fixed-point networks (Universal Transformers, about 2018; Deep Equilibrium Models, about
2019).

## 11. Files

- Scripts: `code/e2_feedback.py` (main), `code/e2_followup.py`, `code/e2_followup2.py`, `code/e2_diag2.py`,
  `code/e2_report.py` (tables only).
- Records: `results/e2_feedback.jsonl`, `results/e2_followup.jsonl`, `results/e2_followup2.jsonl`,
  `results/e2_diag2.jsonl`, `results/e2_feedback_smoke.jsonl`; full tables `results/e2_feedback_tables.md`.
- Logs: `logs/e2_cap.log`, `logs/e2_{planted_mid,global_cap,global_mid,digits2_cap,digits2_mid}.log`,
  `logs/e2_followup.log`, `logs/e2_followup2_{a,b}.log`, `logs/e2_diag.log`, `logs/e2_diag2.log`, `logs/e2_diag2b.log`.

## 12. Independent review, round 1 (note added by the lead; the text above is unchanged)
Reviewer's structured verdict: `verify/E2_r1/REVIEW_round1.json`; checks in `verify/E2_r1/`.
Reproduction: seeds 0-1, full re-tuning, all 5 cells: 2063 numbers identical. **No blocking issue;
all 15 primary verdicts follow the marks** (1 WORKS, 7 FAILS, 7 UNCLEAR). Fragility and wording:
- The one WORKS (stacking, global cap, +1.47 [+0.07, +3.04]) rests on 2 seeds where plain@5 trained
  poorly; a t-interval and the val difference both include 0.
- Planted H2a FAILS depends on the rounded-up baseline width 10 (a local high point); against widths 9
  and 11 it is UNCLEAR. Global-mid H2a FAILS is driven by one seed. The digits2-cap FAILS for stacking
  and self-feedback are against a baseline with 47% more parameters; at the same width they are UNCLEAR.
- **Section 6's general claim is too strong.** "A 3-pass tied scalar-feedback net makes the same
  decisions as its first pass" is proven only when the ReLU pattern stays fixed or phi is monotone. With
  mixed signs and a pattern change, pass 3 can flip the decision (counterexample: d = 1, w = 2,
  a = (0, -1), U = (1, 1), w2 = (4, -5.5), b2 = 1 gives s1, s2, s3 = 1, 5, -1). The 0% flips observed in 30
  trained nets is an observation, not a theorem.
- untied3 is "not better per parameter", not "not better": it is +2.10 / +1.69 / +0.37 against the
  equal-param baseline in three cells while using about 3 x the parameters.
- The 3-point LR grid does not bracket the optimum for most arms (lower edge on planted/global, upper on
  digits2-mid).
