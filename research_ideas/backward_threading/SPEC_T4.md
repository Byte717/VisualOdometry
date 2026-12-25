# SPEC T4: follow-up on backward threading (exploratory pre-registration)

2026-12-24. Written after T1-T3 had produced results (`RESULT_T1.md`, `RESULT_T2.md`, `RESULT_T3.md`) and
after the literature review (`LITERATURE.md`), and before any T4 run. **Everything in T4 is exploratory:** the
questions were chosen after seeing T1-T3. The hypotheses, marks and selection rules below are fixed now, so
that T4's own numbers cannot shape them. Section 0 of `SPEC.md` applies unchanged:
- selection is on val, with tuning seeds 100-102;
- final runs use seeds 0-9, and test is read once per (method, seed);
- paired bootstrap over seeds (`common.paired_ci`);
- marks: WORKS if mean >= +0.5 and CI lower > 0; FAILS if CI upper < +0.5; UNCLEAR otherwise; a zero-shot
  cell HURTS if its mean drop >= 0.5 and the CI lower bound of the drop is > 0.

Code goes in `code/t4*_*.py`. Records go in `results/t4*_*.jsonl`. `tcommon.py`, `common.py` and every
T1-T3 file stay unchanged. Reuse the T1-T3 libraries (`t1_lib.py`, `t2_lib.py`, `t3_pointer.py`,
`t3_extrap.py`, `t3_stack.py`) by import, not by copying.

Why T4. The literature review (section 8) suggests four controls that T1-T3 did not run:
- damped or averaged zero-shot loops;
- a matched-noise control;
- checking whether a trained loop "switched itself off";
- running more passes than the net was trained with (overthinking).

T3 found one clear positive: loops extrapolate to more hops on pointer chasing. But T3 never compared
backward-path variants there. The owner's variation question ("add some new layers on the backward path:
does that work better?") is therefore untested in the one setting where loops matter.

## T4a: zero-shot loops with the published fixes, and a matched-noise control (no training)

Nets: the cached T1 bases (`results/t1_nets/`), `mlp64` and `res64`, tasks planted, global, digits2 and
digits10. Bases are trained at each task's picked base recipe, as in T1: final seeds 0-9 and tuning seeds
100-102. Pairs (i, j) and variants are T1's zero-shot set: `rep` and `add` (alpha = 1), the 6 pairs with
in(i) = out(j), and T in {2, 3, 4, 8}.

Let z_1 be layer j's output after the normal pass, and u be layer i's input. Write B for layers i..j and
c(u, z) for the variant's feedback (`rep`: z; `add`: u + z). Three ways to loop:
- **damped**, with step eta in {1, 0.5, 0.25, 0.1}: z_{t+1} = (1 - eta) z_t + eta B(c(u, z_t)) for
  t = 1..T-1, and z_T goes on to layer j + 1. eta = 1 is T1's plain loop (built-in check: it must equal
  T1's recorded zero-shot accuracies exactly). This is Chen et al.'s damped step.
- **averaged**: run the plain loop and pass zbar = (1/T) sum_{t=1..T} z_t on to layer j + 1 (Lys et al.'s
  uniform average).
- **matched noise**: z_noise = z_1 + |z_T - z_1| xi / |xi|, per example, with z_T from the plain loop
  (eta = 1) and xi ~ N(0, I) drawn with `torch.Generator().manual_seed(110000 + seed)`. This is a random
  move of the same size as the loop's move (Lys et al.'s control).

Also record, per cell, the mean |z_t| for t = 1..T on test, so that any explosion (Jastrzebski et al.) is
visible.

Hypotheses (T4a; predictions from the literature):
- **HT9 (primary T4a)**: the best zero-shot loop picked on val beats the untouched base on test. Pick it
  per (arch, task) on val, over the tuning-seed bases, from every damped and averaged cell (variant, pair,
  T, eta or avg). Use mean val gain over the base. Ties go to smaller T, then larger eta, then the earlier
  pair in T1's order. Difference: picked-loop test minus base test, paired over final seeds 0-9.
  Prediction: FAILS or UNCLEAR on `mlp64`; on `res64` at most a small gain (UNCLEAR or a WORKS below
  +1 point).
- **HT10**: at the same (variant, pair, T), damped eta = 0.25 HURTS less than eta = 1 in at least 75% of
  the cells where eta = 1 HURTS (paired over seeds). Prediction: holds on both archs.
- **HT11**: the plain loop (eta = 1) HURTS less than matched noise, paired over seeds, in more than half
  of the cells where either HURTS. Lys et al. found that noise hurts more. Prediction: holds on `res64`; no
  prediction on `mlp64`.

## T4b: did the trained loop switch itself off? (diagnosis of T1 and T2)

Rebuild with the T1 and T2 code, deterministically, the picked `ft-loop` and `lo-loop` finals of T1 and the
picked `sc-loop` finals of T2. Use mlp64, all four tasks, seeds 0-9, and each arm's recorded configuration
and recipe. Built-in check: every rebuilt net's test accuracy must equal its recorded row exactly. If one
does not, record it and do not use that net.

For each rebuilt looped net, at its trained T, measure:
- test accuracy with the loop cut (T = 1), and at T_train - 1, T_train + 1 and T_train + 3;
- the fixed-point ratio |z_2 - z_1| / |z_1| on test, as in `t1_lib.fixed_point_ratio`;
- the path size: alpha for `add`; |F|_F for `lin`; |G2|_F and |G1|_F for `mlp`; also the mean ratio
  |c(u, z) - u| / |u| on test, i.e. how much the feedback changes layer i's input.

Hypotheses (T4b):
- **HT12**: in T1, cutting the loop changes accuracy by little. Difference: test at T = 1 minus test at
  T_train, for the `ft-loop` picks with a path (`add`, `lin`, `mlp`), paired over seeds. Prediction: FAILS
  (|mean| < 0.5); that is, the loop was nearly switched off. `rep` picks are reported but not marked,
  because `rep` cannot switch off.
- **HT13**: in T2, cutting the loop hurts. Prediction: the drop (T_train minus T = 1) WORKS on every task.
  This means the from-scratch loops really use their passes.

## T4c: which backward path extrapolates on pointer chasing (the owner's variation question)

Data, arms and streams are those of T3's extrapolation part (`t3_extrap.py`):
- n = 6; the input carries a one-hot of K; training draws K uniformly from {1, 2, 3};
- the training stream seed is 70000 + s; val for K in {1, 2, 3} uses seed 90000 + 100 s + K;
- test uses seed 80000 + 100 s + K, now for K in {1, ..., 8} (Kmax = 8 already allows this);
- width 64, 5 hidden layers, c = 0, so a loop runs T = K passes.

Arms: `ex-loop` with the pair fixed at (i, j) = (2, 3) for all four variants, `rep`, `add`, `lin` and `mlp`.
The fixed pair removes the pair as a confound. The path is zero-initialised for `lin` and `mlp`; `add`
starts at alpha0 = 1, as in T3. Each variant gets its own recipe, picked on mean val over K <= 3 and the
tuning seeds, on T3's optimiser grid `OPT_GRID` x `STEPS_GRID`. Ties go to fewer steps, then the smaller
lr, then SGD before Adam. T3's `ex-plain-param` finals are reused as a reference and not rerun.

Primary metric: per seed, the mean test accuracy over the unseen K in {4, 5, 6}. Secondary: K = 7 and 8,
reported per K.

Hypotheses (T4c):
- **HT14 (primary T4c)**: input injection is needed to extrapolate. Difference: `add` - `rep`.
  Prediction: WORKS (Bansal et al.).
- **HT15 (the owner's variation)**: new layers on the backward path extrapolate better than the plain
  injected loop. Differences: `mlp` - `add` and `lin` - `add`. No direction predicted.
- **HT16 (overthinking)**: more passes than hops hurt. Difference, per variant: test at T = K + 2 minus
  test at T = K, averaged over K in {1, 2, 3}. Prediction: FAILS (accuracy falls) for every variant.
  Also report T = K - 1, K + 1 and K + 4 per K. Descriptive: the per-pass change |z_{t+1} - z_t| / |z_t| on
  test, for t up to K + 4. Does it fall toward 0 (path independence) or stay large?

Secondary (cut first if the budget runs short), **T4d**: a harder in-distribution pointer task, n = 8 and
K = 6, no K input, width 64. It asks whether a loop learns more per parameter when a plain net runs out of
depth.
- Arms: loop at (2, 3), T = 6, for each of the 4 variants (path zero-initialised for `lin` and `mlp`;
  alpha0 = 1 for `add`), and plain nets with 5 hidden layers (`plain-same`), the loop's parameters
  (`plain-param`, as in T3) and the MACs of the best loop (`plain-flop`).
- Streams and data seeds are as in T3 item 1 (`t3_pointer.py`), with n = 8.
- Recipes are picked on val with the tuning seeds, on T3's grid.
- Difference: best loop variant (picked on val) - `plain-param`. Prediction: WORKS.

## Budget and order
Run T4a first (inference only, minutes). Then T4b: rebuilding is cheap; each run is seconds. Then T4c, and
T4d last. At most 2 processes at a time, as in SPEC section 0. If the total heads past about 4 hours, cut
T4d first, then the K = 7 and 8 columns.
