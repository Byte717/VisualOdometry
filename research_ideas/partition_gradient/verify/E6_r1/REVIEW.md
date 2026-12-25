# Review E6_r1: adversarial check of E6a-E6f (SPEC_E6.md, RESULT_E6.md)

Reviewer: independent; did not write the code under review. Written 2026-12-23. No internet, nothing
installed, nothing edited outside `verify/E6_r1/`. Every Python process ran as
`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python`, at most 2 at once.

**Bottom line.** All six experiments reproduce bit-for-bit on the seeds re-run. Every pre-registered
verdict in RESULT_E6.md follows the marks of SPEC section 0 when recomputed from the records. Nothing I
found changes a primary verdict or a headline number. The two confounds I tested do not change the
verdicts: the rank-1 10-class output layer in E6a, and, in E6e, the learning-rate change plus a rule
written after the test scores of the same seeds were seen. Several sentences in the prose claim more than
the numbers support (section 5); they need rewording. Two provenance gaps need fixing.

## 1. What I ran (all in `verify/E6_r1/`)

| item | how | result |
|---|---|---|
| code identity | sha256 of the current scripts in the Recorder's way (`common.code_identity`) | every `code` field in `results/e6*.jsonl` matches the current files (e6_lead 77427b501fe6dfb2, e6c 62fbd12233dbfb15, e6d 1e8224018a6907bb, e6e 5feb035802c8a4bd, e6f e921a02c8e13e973) |
| E6a | `code/e6_lead.py a`, a copy with only the Recorder name (`verify_E6_r1_a`) and `FINAL = [0, 9]` changed (`diff` in section 7) | **120/120 rows identical** to `e6_lead_a.jsonl`: all 18 tuning rows (val means, so the lr/steps pick too), full-net rows (val, test, per-layer energy ranks, gradient energies) and 96 compressed rows (val, test, stored_frac). `compare.py` ignores only `t`, `code` and `train_s` |
| E6c | `code/e6c_kfac.py` copy (`verify_E6_r1_c`, seeds 0 and 9); `picked_recipes` reads a byte copy of the lead's `e6_lead_a.jsonl` placed in `verify/E6_r1/results/` | **96/96 rows identical** |
| E6d | `code/e6d_alloc.py` copy (`verify_E6_r1_d`, seeds 0 and 9) | **60/60 rows identical** (ranks, stored, budget, val, test, grad_energy) |
| E6f | `code/e6f_scratch.py` copy (`verify_E6_r1_f`, seeds 0 and 9; full tuning re-run) | **48/48 rows identical** (36 tuning + 12 final) |
| E6e | `code/e6e_restart.py b` copy (`verify_E6_r1_eb`, seeds 0 and 9) | see section 1a |
| all tables | `recompute.py`: my own reader + bootstrap + marks, not `analyze_e6.py` (`logs/recompute.log`) | matches RESULT_E6.md except third-decimal double rounding (for example planted rho 0.05 seed+lr-dW is 0.59748, printed 0.5975, reported 0.598) |
| E6a confound | `code/diag_e6a_head.py`: digits10, seeds 0-9, same recipe; output layer kept in full in both arms, or only the output layer compressed (`logs/diag_head_summary.log`) | section 4 |
| E6e confound | `code/diag_e6e.py`: planted; lr change and restarts separated; E6e recipe on fresh seeds 10-19 (`logs/diag_e6e_summary.log`) | section 4 |

Cross-checks inside the records: the E6c full-net test accuracies equal E6a's (30/30), and the E6c `svd`
arm equals E6a's `lr-W` (max difference 0.0 over 90 cells). E6d's per-layer gradient-energy lists are
bit-equal to E6a's for every row, so E6d trained the same nets. E6d `uniform` equals E6a `seed+lr-dW` in
5 of 6 cells; global rho 0.05 differs by at most 5e-5 (one test example of 20,000), from float64 against
float32 SVD.

### 1a. E6e reproduction (partial, stopped for the time budget)
The `e6e_restart.py b` copy (seeds 0 and 9) ran through all of planted and through global single16 and
experts4x4, plus 2 of global experts4x16's 3 tuning rows. I then stopped it (exit 143, noted in
`logs/e.log`) to stay inside the reviewer time budget. **27/27 written rows are identical** to
`e6e_restart_b.jsonl`. They include planted seed 9, whose second expert needed 2 restarts
(`restarts = [0, 2, 0, 0]`), so the restart path reproduces exactly. Global experts4x16 (finals) and
digits2 were not re-run. Those arms had no restarts and equal E6b's records. (`logs/compare_e.log`)

## 2. Formulas and code, item by item

- **Pruning (`prune_keep`)**: `thr = kthvalue(N - k)` (the (N-k)-th smallest |value|) and keeps `|M| > thr`.
  Without ties this keeps exactly k values. With ties at the threshold it keeps fewer than k, never more,
  so a pruning arm can only lose storage. Exact ties at a non-zero value are practically impossible in
  float32. Delta W does contain exact zeros (rows and columns of dead ReLU units). Those zeros only matter
  when fewer than k entries are non-zero, and then every non-zero entry is kept, which is equivalent.
  Index storage is ignored in both pruning arms, as stated. OK.
- **SVD truncation**: `(U[:, :r] * S[:r]) @ Vh[:r]` is the best rank-r approximation. OK.
- **Stored values in E6a**: `k = min(r(m+n), mn)` with `r = max(1, round(rho * min(m, n)))`. `stored_frac`
  is computed the same way for every arm (one value per rho in the records). Biases are untouched in
  every arm. The output layer is compressed by the same rule in every arm. In the binary tasks the
  1 x 64 output layer is exact at rank 1, so it costs 64 values in every arm. **The comparison is at equal
  storage, and the arms treat the last layer and the biases identically.** Python's `round` gives
  round(0.5) = 0, so digits10's 10 x 64 output layer is rank 1 at both rho 0.05 and 0.1 (see section 4).
- **Seed + Delta W uses the true W_0**: in `train_net` (E6a), `train_record` (E6c, E6d) and `LoRANet`
  (E6f), W_0 is cloned from the same `C.MLP(..., seed=seed)` before training. The generator is seeded per
  net, and `MLP.__init__` draws nothing else. OK.
- **S_h, S_g (E6c, E6d)**: forward hooks add `h^T h` for the layer input. Full backward hooks take
  `grad_output` (the gradient of the batch-mean loss with respect to the pre-activation). They multiply it
  by the batch size, which gives the per-example gradient (correct for mean-reduced BCE and CE), and add
  `delta^T delta`. Both sums are divided by the same example count. The first layer's backward hook does
  fire (PyTorch warns that it fires on the outputs because the inputs need no gradient), so `cnt[0] > 0`.
  Recording window: after step s the hook sets `on = (s + 1) >= start`, so steps start..steps-1 are
  recorded: 1200 of 4000 or 600 of 2000 steps, exactly the last 30%. The batch-size factor is the same for
  every layer, so it changes nothing in E6c (truncation is invariant to scaling A or B) or in E6d
  kfac-greedy (a common factor across layers). OK.
- **Damping**: `S + 0.01 * mean(diag S) * I`; the mean of the diagonal equals the mean eigenvalue, as
  the spec says. OK.
- **K-FAC truncation**: `B^-1 [B W A]_r A^-1` with A = S_h^1/2 and B = S_g^1/2 (shapes in x in and
  out x out) minimises ||B (W - W') A||_F over rank-r W'. The result is rank r, so it costs r(m+n) values
  like plain SVD; A and B need not be stored. `act`, `grad` and `seed+kfac-dW` match the spec. OK.
- **E6d budget**: `budget = sum_l uni_r_l (m_l + n_l)` is NOT capped at m*n. For the binary tasks this
  counts the 1 x 64 output layer as 65, so the E6d budget is 1685 / 3305 against E6a's 1684 / 3304. That
  is 1 value, negligible. Every row has `stored <= budget` (asserted). Arms that leave budget unused are
  disadvantaged, never advantaged; see section 5 for how much `inverse` leaves unused.
- **E6d `grad` allocator**: target `r_l = (G_l / sum G) * budget / (m_l + n_l)`, which is proportional to
  G_l / (m_l + n_l) as the spec says. `proportional()` starts every layer at 1 and adds rank to the
  largest positive deficit that still fits. A layer capped below its target (for example a 1 x 64 output
  layer) does not pass its share on to other layers.
- **E6d `greedy` within-layer order**: candidates are `(sigma_k^2/cost_l, l, k)` for k >= 1, sorted in
  descending order, and a candidate is taken only if `k == r[l]`. Singular values are non-increasing, so
  within a layer the candidates come in order k = 1, 2, .... An exact tie would put the larger k first
  and block the layer, but exact ties do not occur in float64 spectra of trained Delta W within the
  budget. Once a layer's next component does not fit, the layer stops; cheaper layers can still grow.
  This is the stated greedy rule. OK.
- **E6e restart rule**: accuracy on the net's own training shard (`D['Xtr'][sel]`); for the single net
  `sel` is the whole train set. The same `train_on` runs for every arm with `seed + 1000*attempt`, up to 3
  restarts. Only training data is used. OK. Limitations (not errors): restarted nets get up to 4x the
  steps. If all 4 attempts fail, the last net is kept and the record cannot show it (`restarts` = 3 is
  ambiguous). On a heavily imbalanced shard the 0.6 rule cannot detect a constant-output collapse.
- **E6f small-dense width**: the largest w with weight count <= budget: 23 for digits10 (3818 <= 3914)
  and 26 for planted and global (3250 <= 3304). This matches the records. Biases are not counted in any
  arm, so small-dense also has fewer free biases (125 or 131 against 330 or 321). Both differences
  disadvantage small-dense, and H6f FAILS anyway, so they cannot explain the verdict.
- **E6f LoRA**: `W = W_0 + U V`, with W_0 from `C.MLP(seed=seed)` (the dense net's start, held in a plain
  list, not a Parameter), `V = 0` at start, and `U` drawn from a separate generator. The trained
  parameters are U, V, all biases and `Wfull` only where `r(m+n) >= mn` (the binary 1 x 64 output layer).
  Stored = 3914 / 3304 = budget. OK.

## 3. Test discipline

- Recipes and LRs are picked on val with seeds 100-102 only, with strict `>` in grid order (E6a, E6b,
  E6e, E6f). E6c and E6d reuse E6a's pick through `picked_recipes()`, which re-derives the same argmax
  from the tuning rows. The file has 18 tuning rows and no duplicates. OK.
- Test is read once per (arm, rho, seed) in final runs. E6c's `svd` re-reads the same quantity as E6a's
  `lr-W`, which is harmless. No arm or rho was chosen on test: the primary rho values were fixed in the
  spec.
- Pairing: `analyze_e6.py` and my `recompute.py` pair by seed on the same data split and the same trained
  net. All cells have exactly seeds 0-9, with no duplicates (asserted).
- **Adaptive design (disclosed, but it matters for E6e).** E6d was written after E6a's test results.
  E6e's restart rule was written after seeing that E6b's test scores were bimodal on the SAME final seeds
  0-9. E6e was then scored on those seeds. I checked it on fresh seeds (section 4): the verdict holds.

## 4. Confound checks (reviewer diagnostics; diagnostic use of test only, nothing selected)

**E6a, digits10 output layer.** At rho 0.05 and 0.1 every arm truncates the 10 x 64 output layer to
rank 1. Compressing only that layer already caps `lr-W` at 0.203. Is that why the gap is so large?
Same nets, seeds 0-9 (my `scope=all` reproduces E6a's 160 digits10 cells exactly):

| rho | scope | stored | lr-W | seed+lr-dW | seed+lr-dW minus lr-W |
|---|---|---|---|---|---|
| 0.1 | all layers (= E6a) | 0.185 | 0.129 | 0.854 | +72.4 [+65.4, +78.3] |
| 0.1 | output layer kept in full in both arms | 0.212 | 0.165 | 0.904 | +73.9 [+69.0, +78.1] |
| 0.2 | all layers | 0.401 | 0.305 | 0.938 | +63.3 [+59.3, +67.4] |
| 0.2 | output layer kept in full | 0.424 | 0.560 | 0.958 | +39.8 [+33.6, +47.3] |
| 0.3 | all layers | 0.586 | 0.513 | 0.953 | +43.9 [+39.8, +49.0] |
| 0.3 | output layer kept in full | 0.606 | 0.813 | 0.961 | +14.8 [+12.4, +17.5] |

The output layer does **not** explain the primary result. At rho 0.1, truncating the hidden layers alone
leaves `lr-W` at 0.165. It does inflate the secondary digits10 gaps: two thirds of the rho 0.3 gap comes
from the rank-3 output layer. In the binary tasks the 1 x 64 output layer is exact at rank 1 and the
biases are kept everywhere, so no such confound exists there. The remaining mechanism is the one the
report gives: W is dominated by the full-rank random W_0, and plain truncation deletes most of it. The
size of the effect therefore depends on how far training moves W from W_0. The task with the largest
learning rate (global, 0.1) is the only one where `lr-W` catches up (rho >= 0.2). The report should
say the effect depends on the recipe.

**E6e, planted.** E6e changed two things against E6b: restarts, and the val-picked lr for the 4 x 4
experts (0.01 to 0.03). Paired over seeds 0-9 against single16:

| arm | 4x4 test | minus single16 |
|---|---|---|
| E6b: lr 0.01, no restarts | 0.870 | -2.5 [-5.6, +0.6] |
| A: lr 0.03, no restarts | 0.856 | -3.9 [-8.3, +0.0] (FAILS) |
| B: lr 0.01, restarts | 0.922 | +2.7 [+2.2, +3.1] 10/10 (WORKS) |
| E6e: lr 0.03, restarts | 0.918 | +2.3 [+1.4, +3.1] 9/10 (WORKS) |
| E6e recipe on **fresh seeds 10-19** | 0.921 (single 0.892) | **+2.9 [+1.9, +3.9] 10/10 (WORKS)** |

The gain comes from the restarts, not the lr change. With restarts at lr 0.01, `B` equals E6b exactly
on every seed without a restart. H6e on planted holds on seeds never used to design the rule. Restarts
were common on fresh seeds: 12 of 40 expert nets in 9 of 10 seeds, two of them needing all 3 restarts.
So "tiny experts need a collapse check" is right. The compute caveat (restarted nets train up to 4x
longer) should be stated next to the verdict.

## 5. The report against the records

### Verdicts against the marks (WORKS: mean >= +0.5 and CI lower > 0; FAILS: CI upper < +0.5)

| claim | recomputed | follows the marks? |
|---|---|---|
| H6a rho 0.1: WORKS on digits10, planted, global | +72.4 [+65.4, +78.3]; +11.2 [+6.9, +15.1]; +3.2 [+2.1, +4.8] | yes |
| H6a secondary, global rho 0.2 and 0.3 | -2.3 [-2.8, -1.9]; -2.1 [-2.4, -1.8] | FAILS by the marks; the report says "plain low-rank W is better" but never uses the word |
| H6b: UNCLEAR planted, FAILS global and digits2 | -2.5 [-5.6, +0.6]; -14.8; -3.6 | yes |
| H6c rho 0.1: WORKS digits10 and global, UNCLEAR planted | +7.6 [+4.1, +10.9]; +2.2 [+1.1, +3.7]; +3.0 [-0.3, +6.2] | yes |
| H6c, planted rho 0.05 and 0.2 WORKS | +3.1 [+1.6, +4.5]; +17.7 [+13.5, +21.8] | yes |
| "`grad` WORKS only on global at rho 0.1 and 0.2; elsewhere UNCLEAR" | digits10 rho 0.05: **+5.1 [+2.5, +7.7] 9/10 = WORKS** | **no**: one secondary cell is misreported (understated) |
| H6d rho 0.05: FAILS digits10, UNCLEAR planted, WORKS global | -5.3 [-10.3, -0.7]; +2.3 [-3.3, +7.8]; +11.6 [+4.1, +18.0] | yes |
| H6d rho 0.1: UNCLEAR, WORKS, WORKS | +0.5 [-2.0, +3.4]; +11.6 [+6.9, +16.8]; +12.3 [+12.0, +12.5] | yes (the tight global CI is real: per-seed differences 11.4 to 12.8) |
| H6e: WORKS planted, FAILS global and digits2 | +2.3 [+1.4, +3.1]; -14.8; -3.6 | yes (and confirmed on fresh seeds) |
| "even 4 experts of 4 x the size" (E6e planted) | 4x4 minus 4x16: +1.0 [+0.5, +1.4] 9/10 | yes |
| H6f: FAILS 3/3 | -5.8 [-7.8, -3.7]; -1.3 [-2.1, -0.7]; -0.7 [-1.2, -0.2] | yes |
| E6f: small-dense better than the full net on planted and global | +1.6 [+1.2, +2.0]; +1.4 [+0.9, +1.8] | yes |

### Claims stronger than the numbers allow (wording to fix; no pre-registered verdict changes)

1. **E6d, "kfac-greedy beats every other arm in all six cells"** (and the summary row "kfac-greedy best
   in 6/6 cells"). This holds for the means only. Against the runner-up arm, by the marks: digits10 rho
   0.05 vs uniform +5.6 [-1.1, +14.8] UNCLEAR; digits10 rho 0.1 vs greedy +0.5 [-1.3, +2.2] UNCLEAR; global
   rho 0.1 vs grad +0.49 [+0.25, +0.73] UNCLEAR (mean < 0.5). It is established in 3 of 6 cells (planted
   both rhos, global rho 0.05).
2. **E6d, "Inverse allocation is worst or near worst everywhere, so the direction of the owner's idea ...
   is right."** At the primary rho on digits10, `grad` is *below* `inverse` (-2.1 [-5.4, +0.9]); `grad`
   is the worst arm in that cell (0.531). Also, `inverse` leaves much of its budget unused because
   `proportional()` does not pass the share of capped layers on: 563-567 of 3305 values (17%) on planted and
   global at rho 0.1, and 141-230 of 1685 at rho 0.05. Part of its deficit is therefore an allocator
   artefact. Suggested wording: "the gradient-energy direction beats its inverse on planted and global;
   not on digits10 at rho 0.05".
3. **E6a, bold claim "The layers that received the most gradient are the ones whose updates need the most
   rank".** Gradient energy is almost a pure function of depth. The mean per-seed Spearman of gradient
   energy with (minus) layer index is 0.67 / 0.99 / 1.00, against 0.65 / 0.97 / 0.98 with the relative
   erank of Delta W. With 5 layers per seed the data cannot tell "more gradient" from "earlier layer".
   It is a descriptive correlation, confounded with depth.
4. **E6c, "Most of the gain comes from using both sides."** This is task-dependent. On digits10 the
   activation side alone (`act`) gives about all of it: act minus svd +9.6 / +7.2 / +15.8 against kfac
   +10.4 / +7.6 / +11.8 at rho 0.05 / 0.1 / 0.2. At rho 0.2 `act` is better than `kfac` (0.463 vs 0.423). On
   global the gradient side alone about equals kfac. Only on planted are both clearly needed (rho 0.2:
   kfac +17.7, act +9.7, grad +2.8). On planted at rho 0.1 `act` alone is worse than plain SVD
   (-4.8 [-7.7, -1.1], FAILS).
5. **E6c, "seed+kfac-dW gives the best compressed nets at rho <= 0.1 on every task".** This holds for the
   means. Against E6a's seed+lr-dW (same nets, paired): digits10 rho 0.05 +2.8 [-4.8, +12.3] and rho 0.1
   +1.5 [-1.2, +4.2] UNCLEAR; global rho 0.1 +0.36 [+0.07, +0.71] UNCLEAR. It is clearly better on
   planted at both rhos and on global at 0.05.
6. **E6a, "truncating W acts as a regulariser on that task"** (global rho 0.2 and 0.3 above the full
   net). This is a plausible hypothesis, not a measurement.
7. **E6a caveat "a low-rank net trained from scratch at equal size was not run"** is stale: E6f ran it.
8. **E6e**: the restart compute (up to 4x steps per restarted net, 6 of 40 nets on seeds 0-9) is not
   mentioned next to the verdict. E6b's note that experts already get 4x the steps still applies.
9. **E6f, "lora-scratch was worse than the small dense net too"**: its val pick is at the corner of the
   grid for digits10 and planted (lowest lr 0.01, most steps 4000). LoRA may be under-tuned. The claim is
   descriptive and has no pre-registered verdict, but it should carry that caveat.

### Provenance gaps
- RESULT_E6.md says "Tables are produced by `code/analyze_e6.py`". That script has no E6e or E6f table:
  `table_b` reads only `e6_lead_b`. The E6e and E6f tables have no committed script. I recomputed them
  (`recompute.py`), and they match. The scripts list in RESULT_E6.md also omits `e6f_scratch.py`.
- E6b, "a direct check on seed 0 showed width-4 nets on the true clusters reaching 0.92 at lr 0.01 but
  0.49 at lr 0.1": I found no script, record or log for this check under `code/`, `results/` or `logs/`.
  Either add it or label it unrecorded. (My diagnostic in section 4 supports the collapse explanation by
  other means.)
- Cosmetic: some third decimals are double-rounded from the 4-decimal output of `analyze_e6.py`
  (0.598 vs 0.597, 0.567 vs 0.566, 0.193 vs 0.192, 0.528 vs 0.527).

## 6. Classification

- **Blocking issues** (could change a verdict or headline number): **none found.**
- **Must-fix wording**: items 1-5 of section 5 (overclaims in E6c and E6d), and the misreported
  secondary cell (`grad` vs `svd` is WORKS on digits10 at rho 0.05).
- **Non-blocking**: the E6d budget is 1 value over E6a's for binary tasks. Inverse leaves budget unused
  (allocator artefact). The digits10 output layer inflates E6a's secondary gaps (rho 0.2 and 0.3). E6a's
  advantage depends on the recipe (||Delta W|| against ||W_0||, not measured). Restart compute in E6e.
  E6f's small-dense has fewer stored values and biases (works against the reported direction). The E6f
  LoRA recipe sits at the grid corner. Provenance gaps. Stale caveat. Double rounding.
- **Verdicts follow the marks**: yes, for every pre-registered primary and secondary verdict stated,
  except that the E6c secondary sentence on `grad` misses one WORKS cell (digits10 rho 0.05), and E6a's
  global rho 0.2 and 0.3 cells are FAILS by the marks but described without the word.

## 7. Files

- `verify/E6_r1/code/`: unchanged copies of `common.py`, `e6c_kfac.py`; copies of `e6_lead.py`,
  `e6d_alloc.py`, `e6e_restart.py`, `e6f_scratch.py`. In each copy only the Recorder name and the final
  seed list (`[0, 9]`) changed (`diff` checked). Also the reviewer diagnostics `diag_e6a_head.py` and
  `diag_e6e.py`.
- `verify/E6_r1/results/`: `verify_E6_r1_{a,c,d,f,eb}.jsonl`, `diag_e6a_head.jsonl`, `diag_e6e.jsonl`,
  and `e6_lead_a.jsonl` (a byte copy of the lead's record, input to `picked_recipes`). The verify copy of
  `common.py` resolves `RESULTS` to `verify/E6_r1/results/`, so nothing was written to `BASE/results/`.
- `verify/E6_r1/compare.py`, `recompute.py`, `summarize_diag_head.py`, `summarize_diag_e6e.py`;
  logs in `verify/E6_r1/logs/`.
- Commands: `cd verify/E6_r1/code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python e6_lead.py a`
  (likewise `e6c_kfac.py`, `e6d_alloc.py`, `e6f_scratch.py`, `e6e_restart.py b`, `diag_e6a_head.py`,
  `diag_e6e.py`); then `cd verify/E6_r1 && python compare.py verify_E6_r1_a e6_lead_a` (and c, d, f, eb),
  `python recompute.py`, `python summarize_diag_head.py`, `python summarize_diag_e6e.py`.
