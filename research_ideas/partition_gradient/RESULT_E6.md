# RESULT E6: the lead's extra tests (SPEC_E6.md)

All CPU, 1 thread, `nice -n 15`, no downloads, Python `~/.venvs/orin`. Test accuracy, final seeds 0-9,
recipes picked on val with tuning seeds 100-102. Differences are in accuracy points, paired over seeds:
mean [95% bootstrap CI] and wins/n. Marks of SPEC section 0: WORKS if mean >= +0.5 and CI lower > 0;
FAILS if CI upper < +0.5; UNCLEAR otherwise. Tables for E6a-E6d are produced by `code/analyze_e6.py`;
the E6e and E6f tables were computed by inline scripts in the session (recomputed independently by the
reviewer, `verify/E6_r1/recompute.py`). The figure `figures/e6_compression.png` (data in
`figures/e6_compression.csv`) is drawn by `code/fig_e6.py`.

**Independent review (round 1, `verify/E6_r1/REVIEW.md`):** every re-run row reproduced bit for bit
(E6a 120/120, E6c 96/96, E6d 60/60, E6f 48/48, E6e 27/27 written), no blocking issue, all verdicts
follow the marks. Its wording corrections and confound checks are applied below and marked "(review)".

Scripts and code identities (Recorder `code` field): `e6_lead.py a` (E6a), `e6_lead.py b` (E6b),
`e6c_kfac.py` (E6c), `e6d_alloc.py` (E6d), `e6e_restart.py b` (E6e), `e6f_scratch.py` (E6f); records in
`results/e6*.jsonl`.
Commands: `cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python <script> [a|b]`.
All runs exited 0 (`logs/e6*.log`).

## E6a. Compress what the gradients wrote, not the weights

Nets: MLP 5 x [64]; recipes picked on val: digits10 lr 0.03 / 4000 steps, planted lr 0.03 / 4000,
global lr 0.1 / 2000. All layers compressed at once with the same rank fraction rho; "stored" is the
fraction of weight values kept (biases kept in full everywhere; the seed of W_0 costs nothing).

| task | rho | stored | lr-W | seed+lr-dW | prune-W | seed+prune-dW | seed+lr-dW minus lr-W | seed+prune-dW minus prune-W |
|---|---|---|---|---|---|---|---|---|
| digits10 (full 0.963) | 0.05 | 0.094 | 0.096 | 0.584 | 0.195 | 0.888 | +48.8 [+40.5, +55.0] 10/10 | +69.3 [+65.6, +72.3] 10/10 |
| | **0.1** | 0.185 | 0.129 | **0.854** | 0.379 | 0.938 | **+72.4 [+65.4, +78.3] 10/10** | +55.9 [+48.3, +63.5] 10/10 |
| | 0.2 | 0.401 | 0.305 | 0.938 | 0.774 | 0.959 | +63.3 [+59.3, +67.4] 10/10 | +18.5 [+14.1, +22.8] 10/10 |
| | 0.3 | 0.586 | 0.513 | 0.953 | 0.926 | 0.963 | +43.9 [+39.8, +49.0] 10/10 | +3.7 [+2.5, +4.9] 10/10 |
| planted (full 0.882) | 0.05 | 0.095 | 0.503 | 0.598 | 0.511 | 0.693 | +9.4 [+6.5, +12.4] 10/10 | +18.2 [+16.6, +19.6] 10/10 |
| | **0.1** | 0.186 | 0.567 | **0.678** | 0.543 | 0.761 | **+11.2 [+6.9, +15.1] 9/10** | +21.8 [+18.6, +25.3] 10/10 |
| | 0.2 | 0.398 | 0.616 | 0.807 | 0.668 | 0.834 | +19.1 [+15.1, +22.8] 10/10 | +16.5 [+12.5, +20.9] 10/10 |
| | 0.3 | 0.581 | 0.642 | 0.857 | 0.754 | 0.864 | +21.6 [+17.8, +25.2] 10/10 | +11.1 [+8.6, +13.5] 10/10 |
| global (full 0.887) | 0.05 | 0.095 | 0.510 | 0.640 | 0.647 | 0.752 | +12.9 [+11.2, +14.9] 10/10 | +10.5 [+7.8, +13.5] 10/10 |
| | **0.1** | 0.186 | 0.734 | **0.766** | 0.741 | 0.812 | **+3.2 [+2.1, +4.8] 10/10** | +7.1 [+5.6, +8.7] 10/10 |
| | 0.2 | 0.398 | 0.907 | 0.884 | 0.826 | 0.858 | -2.3 [-2.8, -1.9] 0/10 | +3.2 [+2.6, +3.8] 10/10 |
| | 0.3 | 0.581 | 0.907 | 0.886 | 0.860 | 0.876 | -2.1 [-2.4, -1.8] 0/10 | +1.6 [+1.3, +2.0] 10/10 |

**H6a (primary, rho = 0.1): WORKS on all three tasks.** Secondary: WORKS at every rho on digits10 and
planted; on global at rho 0.2 and 0.3 it **FAILS**: the plain low-rank W is better by about 2 points (and is even above
the uncompressed net, 0.907 vs 0.887: truncating W acts as a regulariser on that task). For pruning, the
seed + Delta W form wins at every rho on every task.

Why (descriptive, per layer, mean over seeds): the energy rank (singular values needed for 90% of the
squared norm) of a 64 x 64 layer is about 33 for W but 9 to 19 for Delta W. The update is low rank; the
random start is not, and it is free to store.

| task | layer 0 | 1 | 2 | 3 | 4 | (out) |
|---|---|---|---|---|---|---|
| digits10: erank W / erank dW | 33.2 / 16.6 | 33.1 / 15.4 | 33.0 / 12.2 | 32.7 / 10.2 | 33.1 / 9.1 | 8.4 / 6.8 |
| planted (layer 0 is 64 x 20) | 14.1 / 10.1 | 31.3 / 19.0 | 32.6 / 17.9 | 33.0 / 14.5 | 33.0 / 10.5 | 1 / 1 |
| global (layer 0 is 64 x 20) | 12.1 / 11.6 | 28.0 / 19.3 | 30.6 / 18.4 | 32.1 / 15.4 | 32.8 / 10.3 | 1 / 1 |

Accumulated gradient energy sum_t |g_l|^2 falls with depth (planted 3430, 1430, 677, 406, 308) and is
rank-correlated with the relative energy rank of Delta W: Spearman 0.65 (digits10), 0.97 (planted),
0.98 (global), mean over seeds, input and hidden layers. This agrees with the THEORY section 2.3
prediction (layers that received more gradient need more rank for their update), but it does not test it:
(review) gradient energy is almost a pure function of depth here (Spearman with layer order 0.67 / 0.99 /
1.00), so with 5 layers "more gradient" cannot be told apart from "earlier layer".

Caveats: no fine-tuning after compression (fine-tuning would narrow every gap); storing W_0 as a seed
assumes a bit-exact random generator wherever the model is rebuilt; "stored values" ignores index
storage for pruning (it favours both pruning arms equally); nets trained small from the start are
compared in E6f.
(review) Confound on digits10: at rho 0.05 and 0.1 the 10 x 64 output layer is cut to rank 1 in every arm
(Python rounds 0.5 down), and that cut alone caps low-rank W near 0.20. Keeping the output layer in full
in both arms leaves the primary gap at +73.9 [+69.0, +78.1] but shrinks the secondary rho 0.3 gap from
+43.9 to +14.8. The binary tasks have no such confound (their 1 x 64 output layer is exact at rank 1).
(review) The advantage may depend on how far training moves W from W_0: global, trained at lr 0.1, is the
only task where plain low-rank W catches up; |Delta W| / |W_0| was not measured.

## E6b. Equal-parameter routed experts (split the capacity with the data)

Single net: 1 hidden layer of width 16. Experts: 4 nets of width 4 (equal parameters) or width 16
(4 x parameters, reference), each trained 4000 steps on its own k-means region (so the experts used 4 x
the training steps of the single net: this favours them). Router: decision tree, depth 6, on x.

| task | single16 | experts 4 x 4 (equal params) | experts 4 x 16 (4 x params) | 4x4 minus single | 4x16 minus single | router agreement (val) |
|---|---|---|---|---|---|---|
| planted | 0.895 | 0.870 | 0.908 | -2.5 [-5.6, +0.6] | +1.3 [+0.6, +2.1] | 0.999 |
| global | 0.923 | 0.776 | 0.861 | -14.8 [-15.5, -14.1] | -6.3 [-6.5, -6.0] | 0.543 |
| digits2 | 0.971 | 0.934 | 0.947 | -3.6 [-4.6, -2.7] | -2.4 [-3.3, -1.6] | 0.845 |

Parameters: 353 / 356 / 1412 (planted, global), 1057 / 1060 / 4228 (digits2).
**H6b: UNCLEAR on planted, FAILS on global and digits2.** With 4 x parameters the experts WORK on planted
only (+1.3 [+0.6, +2.1]).

Why, from the per-seed numbers: on planted the equal-parameter experts are bimodal: 0.91-0.94 in 5
seeds (all above the single net's 0.88-0.92) and 0.81-0.83 in the other 5. A drop of about 0.1 is what
one collapsed expert (constant output, 50% on a quarter of the data) costs; a direct check on seed 0
showed width-4 nets on the true clusters reaching 0.92 at lr 0.01 but 0.49 (collapsed) at lr 0.1 in
3 of 4 clusters. On global the router reproduces the k-means regions on only 54% of val points
(isotropic data has no natural clusters for a depth-6 tree to find), and the rule is shared by all
regions, so every expert relearns it from a quarter of the data. Digits2 sits in between. E6e tests the
collapse explanation with restarts.

## E6c. Compress in the metric of the recorded gradients (K-FAC metric)

Same nets as E6a (deterministic retraining; check: the `svd` arm reproduced E6a's `lr-W` exactly,
max difference 0.0 over all 90 matched cells). Moments recorded over the last 30% of training steps.
Stored values are equal across arms (r(m + n) per layer).

| task | rho | svd | act (S_h) | grad (S_g) | kfac (both) | seed+kfac-dW | kfac minus svd | grad minus svd |
|---|---|---|---|---|---|---|---|---|
| digits10 | 0.05 | 0.096 | 0.193 | 0.147 | 0.200 | 0.613 | +10.4 [+8.2, +12.7] | +5.1 [+2.5, +7.7] |
| | **0.1** | 0.129 | 0.201 | 0.168 | 0.205 | 0.869 | **+7.6 [+4.1, +10.9]** | +3.8 [-0.5, +7.8] |
| | 0.2 | 0.305 | 0.463 | 0.288 | 0.423 | 0.948 | +11.8 [+6.9, +16.2] | -1.7 [-4.7, +1.7] |
| planted | 0.05 | 0.503 | 0.518 | 0.512 | 0.534 | 0.637 | +3.1 [+1.6, +4.5] | +0.9 [-0.6, +2.7] |
| | **0.1** | 0.567 | 0.519 | 0.578 | 0.596 | 0.727 | **+3.0 [-0.3, +6.2]** | +1.1 [-2.2, +4.6] |
| | 0.2 | 0.616 | 0.713 | 0.644 | 0.793 | 0.865 | +17.7 [+13.5, +21.8] | +2.8 [-0.4, +6.2] |
| global | 0.05 | 0.510 | 0.528 | 0.507 | 0.517 | 0.666 | +0.7 [-1.5, +2.9] | -0.3 [-1.8, +1.0] |
| | **0.1** | 0.734 | 0.749 | 0.753 | 0.756 | 0.770 | **+2.2 [+1.1, +3.7]** | +2.0 [+0.8, +3.5] |
| | 0.2 | 0.907 | 0.910 | 0.917 | 0.915 | 0.887 | +0.8 [+0.5, +1.2] | +1.0 [+0.7, +1.3] |

**H6c (primary, rho = 0.1): WORKS on digits10 and global, UNCLEAR on planted** (and WORKS on planted at
rho 0.05 and 0.2). The gradient side alone (`grad`, the owner's recorded gradients by themselves) WORKS
on global at rho 0.1 (+2.0 [+0.8, +3.5]) and 0.2, and (review: missed in the first version) on digits10 at
rho 0.05 (+5.1 [+2.5, +7.7]); elsewhere UNCLEAR. Which side carries the gain depends on the task
(review): on digits10 the activation side alone gives about all of it (act minus svd +9.6 / +7.2 / +15.8
against +10.4 / +7.6 / +11.8 for both); on global the gradient side alone about equals both; only planted
clearly needs both. Combining both ideas (`seed+kfac-dW`) has the highest mean among these arms at
rho <= 0.1 on every task (digits10 0.869 at 18.5% of the stored values, vs 0.854 for E6a's seed+lr-dW
and 0.129 for plain SVD of W), but against E6a's seed+lr-dW the paired difference is UNCLEAR on digits10
at rho 0.05 and 0.1 and on global at rho 0.1 (review).

Note on the SPEC text: "bounded via" should read "equals, under the Kronecker (K-FAC) independence
approximation"; the expected squared loss change is ||S_g^1/2 (W - W') S_h^1/2||_F^2 only under that
approximation.

## E6d. Spend the update's rank budget by recorded gradient energy

Same nets; every arm stores the seed of W_0 plus per-layer rank-r_l factors of Delta W, with the total
stored values at most E6a's uniform budget (checked for every row). G_l = sum over steps of |g_l|^2.

| task | rho | uniform | grad | inverse | greedy (dW spectrum) | kfac-greedy | grad minus uniform | grad minus greedy | kfac-greedy minus greedy |
|---|---|---|---|---|---|---|---|---|---|
| digits10 (full 0.963) | **0.05** | 0.584 | 0.531 | 0.552 | 0.553 | **0.640** | **-5.3 [-10.3, -0.7]** | -2.2 [-7.0, +3.0] | +8.8 [+1.6, +16.0] |
| | 0.1 | 0.854 | 0.858 | 0.837 | 0.890 | **0.895** | +0.5 [-2.0, +3.4] | -3.2 [-5.3, -1.6] | +0.5 [-1.3, +2.2] |
| planted (full 0.882) | **0.05** | 0.598 | 0.620 | 0.535 | 0.655 | **0.823** | **+2.3 [-3.3, +7.8]** | -3.5 [-6.3, -1.3] | +16.8 [+12.8, +21.0] |
| | 0.1 | 0.678 | 0.794 | 0.591 | 0.838 | **0.885** | +11.6 [+6.9, +16.8] | -4.4 [-7.3, -1.9] | +4.7 [+2.3, +7.5] |
| global (full 0.887) | **0.05** | 0.640 | 0.756 | 0.596 | 0.736 | **0.879** | **+11.6 [+4.1, +18.0]** | +2.0 [-1.2, +6.8] | +14.3 [+8.8, +19.9] |
| | 0.1 | 0.766 | 0.889 | 0.706 | 0.854 | **0.894** | +12.3 [+12.0, +12.5] | +3.5 [+1.2, +6.2] | +4.0 [+1.8, +6.5] |

Mean ranks per layer at rho 0.05 (input layer first, output layer last), e.g. planted:
uniform [1, 3, 3, 3, 3, 1]; grad [10.3, 2.7, 1, 1, 1, 1]; greedy [7.8, 4.1, 1, 1, 1.1, 1];
kfac-greedy [6.0, 4.1, 1.9, 1.5, 1.0, 1.0]. Digits10: grad gives the 64 x 10 output layer 4.9
(uniform 1), greedy 4.2, kfac-greedy 4.0.

**H6d (primary, rho = 0.05): FAILS on digits10, UNCLEAR on planted, WORKS on global.** Secondary
(rho 0.1): UNCLEAR, WORKS, WORKS. Inverse allocation is below `grad` in 5 of 6 cells, but this does
not establish the direction of the owner's idea (review): at the primary rho on digits10 `grad` is the
worst arm of all (2.1 below inverse), and the inverse allocator leaves up to 17% of its budget unused
(it does not hand a capped layer's share to the others), so part of its deficit is an artefact. A
per-layer scalar from gradients loses to the greedy split by the update's own spectrum on digits10 and
planted. **Using the recorded gradients as a metric (kfac-greedy) has the highest mean in all six
cells**; against the runner-up the paired difference WORKS in 3 of 6 cells and is UNCLEAR in the other 3
(review: digits10 rho 0.05 +5.6 [-1.1, +14.8], digits10 rho 0.1 +0.5 [-1.3, +2.2], global rho 0.1
+0.49 [+0.25, +0.73]). At rho = 0.1 it is level with the uncompressed net on planted (0.885 vs 0.882) and
global (0.894 vs 0.887) with about 19% of the weight values, and on digits10 reaches 0.895 vs 0.963.
(review) E6d's budget is 1 stored value above E6a's on the binary tasks (the 1 x 64 output layer is not
capped); this does not change any comparison.
Arms were not picked on test: all five are reported, and the kfac-greedy arm was pre-registered.

## E6e. E6b with restarts of collapsed experts

Rule (training data only): a net whose accuracy on its own training shard is below 0.6 is retrained
from a new seed, up to 3 times. LRs re-picked on val with tuning seeds (planted experts 4 x 4 now pick
0.03; every other pick is the same as in E6b).

| task | single16 | experts 4 x 4 (equal params) | experts 4 x 16 (4 x params) | 4x4 minus single | 4x16 minus single | nets restarted (single / 4x4 / 4x16) |
|---|---|---|---|---|---|---|
| planted | 0.895 | **0.918** | 0.908 | **+2.3 [+1.4, +3.1] 9/10** | +1.3 [+0.6, +2.1] | 0 / 6 of 40 / 0 |
| global | 0.923 | 0.776 | 0.861 | -14.8 [-15.5, -14.1] 0/10 | -6.3 [-6.5, -6.0] | 0 / 0 / 0 |
| digits2 | 0.971 | 0.934 | 0.947 | -3.6 [-4.6, -2.7] 0/10 | -2.4 [-3.3, -1.6] | 0 / 0 / 0 |

**H6e: WORKS on planted, FAILS on global and digits2.** E6b's own verdicts stand as measured (UNCLEAR,
FAILS, FAILS). Where the data really has separate sub-populations and a router can find them (planted,
router agreement 0.999), splitting a fixed parameter budget into routed experts beats one net of the same
size (and here even 4 experts of 4 x the size). Where the rule is shared across regions (global) or the
regions are not clean (digits2), splitting costs accuracy at any size tried. Tiny experts need a
collapse check.
(review) Two caveats and a confirmation. E6e changed two things at once (the restart rule and planted's
re-picked lr, 0.01 -> 0.03), and the rule was designed after seeing E6b's test scores on the same seeds
0-9. The reviewer separated them: lr 0.03 without restarts gives -3.9 against the single net; lr 0.01
with restarts gives +2.7 [+2.2, +3.1] 10/10; and E6e's recipe on **fresh seeds 10-19** gives
+2.9 [+1.9, +3.9] 10/10 (12 of 40 expert nets restarted there), so the WORKS verdict holds on seeds that
played no part in designing it. Restarted nets train up to 4 x longer, and the record does not show
whether a net that used all restarts still failed. The "seed 0 direct check" quoted in E6b was an inline
session check with no saved script or record.

## E6f. Is post-hoc compression worth it here? Train small from the start

Budget = E6a's uniform rho = 0.1 budget (digits10 3914 weight values, planted / global 3304; the full
5 x [64] net has 20,992 / 17,728). `small-dense` = 5 hidden layers of width 23 (digits10) or 26
(planted, global); `lora-scratch` = frozen seeded W_0 + trainable rank-r U V from the start. Recipes on
val with tuning seeds (small-dense: 0.03/2000, 0.03/4000, 0.1/2000; lora-scratch: 0.01/4000,
0.01/4000, 0.03/4000 for digits10, planted, global).

| task | full 5 x 64 | small-dense | lora-scratch | post-hoc seed+lr-dW (E6a) | post-hoc kfac-greedy (E6d) | kfac-greedy minus small-dense | lora-scratch minus small-dense |
|---|---|---|---|---|---|---|---|
| digits10 | 0.963 | **0.953** | 0.946 | 0.854 | 0.895 | -5.8 [-7.8, -3.7] 1/10 | -0.7 [-1.4, -0.0] 2/10 |
| planted | 0.882 | **0.898** | 0.871 | 0.678 | 0.885 | -1.3 [-2.1, -0.7] 0/10 | -2.7 [-4.5, -1.4] 0/10 |
| global | 0.887 | **0.901** | 0.866 | 0.766 | 0.894 | -0.7 [-1.2, -0.2] 1/10 | -3.6 [-4.3, -2.7] 0/10 |

**H6f: FAILS on all three tasks** (as expected beforehand). On these small, easy tasks a net that is
small from the start is better than any post-hoc compression of a big one, and on planted and global it
is even better than the big net. So E6a-E6d answer "which post-hoc compression keeps the most", which
matters when a small model cannot simply be retrained (a large pretrained model, a fixed architecture);
they do not show that compressing beats training small. Training the low-rank update from the start
(lora-scratch) was worse than the small dense net too.
(review) The small dense net has slightly fewer stored values and far fewer biases than the other arms;
both work against the reported direction, so H6f's FAILS stands. The lora-scratch recipe was picked at
the corner of its grid (lowest lr, most steps) on two tasks, so it may be under-tuned.

## Summary of E6

| test | question | verdict (primary) |
|---|---|---|
| E6a | seed + low-rank update vs low-rank weights, equal storage | WORKS on 3/3 tasks (rho 0.1); FAILS on global at rho >= 0.2 |
| E6b | 4 routed experts at equal parameters vs one net | UNCLEAR planted, FAILS global and digits2 |
| E6c | compress in the K-FAC metric of recorded statistics vs plain SVD | WORKS digits10 and global, UNCLEAR planted (rho 0.1); gradient side alone WORKS in 3 of 9 cells |
| E6d | rank budget by recorded gradient energy vs uniform | FAILS digits10, UNCLEAR planted, WORKS global (rho 0.05); kfac-greedy has the best mean in 6/6 cells, clearly better than the runner-up in 3/6 |
| E6e | E6b with restarts of collapsed experts | WORKS planted (+2.3; fresh seeds 10-19: +2.9), FAILS global and digits2 |
| E6f | best post-hoc compression vs a small net trained from scratch | FAILS 3/3 |
