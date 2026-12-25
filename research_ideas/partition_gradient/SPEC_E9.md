# SPEC E9: equal bytes with every pipeline's weight decay tuned, the small dense rival included

Pre-registered 2026-12-24, before any E9 run, after reading E8's results (`RESULT_E8a.md`, `RESULT_E8b.md`).
No literature was searched. No novelty claim is made.

## Why E9
E8 left one unfair comparison standing.
- E8a: on digits10 the best compressed net picked on val was strong weight decay plus compressing W directly,
  with no seed. It beat E7's default (no decay, keep the seed) by +5.7 points at 10% of the values.
- E7b and E8b compared the seed-based arms against a small dense net trained from scratch, but neither side got
  weight decay in its search, and both used E7b's byte accounting, which leaves biases out.
E9 is the consolidated test: at equal stored bytes, with **every** pipeline searching weight decay, bit width
and arm on val, which is the best way to end up with a small net on each task? And does keeping the seed still
help once decay is tuned?

## 0. Shared rules
As `SPEC_E8.md` section 0 (CPU only, frozen `common.py`, tasks digits10 / planted / global, 5 x 64 MLPs and
their recipes, tuning seeds 100-102 for every choice on val, final seeds 0-9, marks WORKS / FAILS / UNCLEAR /
HURTS). Records append-only through `common.Recorder`, prefix `e9`.

## 1. Byte accounting
- **all-bytes (primary)**: every stored byte counts, biases included as fp32 (4 bytes per bias value), in every
  arm and in the small dense rivals. Seed 8 bytes. Low-rank component at b bits: ceil(m b / 8) +
  ceil(n b / 8) + 8 (as E8b). One byte per layer for its rank r_l (metadata, counted here).
- **weights (secondary)**: E7b's accounting (biases and metadata not counted), for comparison with E7b / E8b.
- Budget = floor(beta x 4 x sum_l m_l n_l) bytes of the dense 5 x 64 net's weights (E7b's definition, so the
  budgets equal E8b's). beta in {1/32, 0.05, 0.1}; **primary beta = 0.05**.

## 2. Pipelines (compressing a trained 5 x 64 net)
Base nets: SGD momentum 0.9, coupled L2 decay lambda, the task recipe's lr and steps, trained with
`e7a_sweep.train_record_wd` (K-FAC moments over the last 30% of steps). lambda in {0, 1e-3, 1e-2, 3e-2}.
Arms, all with E7b's greedy allocation by sigma^2 per byte at the arm's bit width, then the E8b refit
(quantise U, refit V in the K-FAC metric, quantise V), b in {3, 4, 8}:
- `W-q`: K-FAC truncation of W itself (no seed).
- `seed-q`: W_0 + truncation of W - W_0.
- `seedA-q`: a_T W_0 + truncation of W - a_T W_0 (a_T from the recipe, E8a's recurrence).
A configuration is (lambda, arm, b): 4 x 3 x 3 = 36 per task and beta. Biases stored in fp32.

## 3. Small dense rivals (trained from scratch)
- `small`: 5 hidden layers of equal width w, the largest w whose bytes fit the budget in the accounting used
  (all-bytes: weights + biases in fp32). Search lr {0.01, 0.03, 0.1} x steps {2000, 4000, 8000} x
  lambda {0, 1e-3, 1e-2, 3e-2} (coupled L2, SGD momentum 0.9, batch 64).
- `small-q8`: the largest equal width whose int8 weights (per-row fp32 scales, 4 bytes per row) plus fp32
  biases fit; trained in fp32 with the same search, then quantised.
- Rival steps: the grid above already reaches 2 x the base recipe's steps; no extra recovery steps are given to
  any arm (no arm in E9 is fine-tuned after compression).

## 4. Selection (val, tuning seeds only)
Per task and beta, in each accounting:
- best compression pipeline: the (lambda, arm, b) with the highest mean val over tuning seeds;
- best seed-using pipeline: the same among arms `seed-q` and `seedA-q`;
- best no-seed pipeline: the same among `W-q`;
- best small rival: the (kind in {small, small-q8}, lr, steps, lambda) with the highest mean val.
Ties go to: smaller lambda, then fewer bytes, then the earlier item in the order written above.

## 5. Hypotheses (final seeds, test, paired by seed)
- **HE9 (primary)**: best compression pipeline - best small rival, all-bytes, beta = 0.05. Prediction: WORKS on
  digits10, FAILS on planted and global.
- **HE10**: best seed-using pipeline - best no-seed pipeline, all-bytes, beta = 0.05. Prediction: UNCLEAR on
  digits10, FAILS on planted and global (once decay is tuned, the seed adds little).
- **HE11**: best small rival with the lambda search - best small rival restricted to lambda = 0 (E7b's search
  space), all-bytes, beta = 0.05. Prediction: UNCLEAR on every task.
- Secondary: HE9 and HE10 at beta 1/32 and 0.1 and in the weights accounting; the picked (lambda, arm, b) and
  (kind, lr, steps, lambda) per cell; dense 5 x 64 accuracy per lambda; a table of every pipeline's mean test
  accuracy at its own best (lambda, b) (descriptive).

## 6. Built-in checks
1. At lambda = 0, `seed-q` with b = 4 or 8 in the weights accounting reproduces E8b's `q4-refit` / `q8-refit`
   ranks and test accuracy for every final seed at beta 0.05 (same nets, same code path).
2. At lambda in {0, 1e-3, 1e-2, 3e-2}, dense test accuracy equals E8a's / E7a's rows for every final seed.
3. Byte functions unit-tested on hand-computed cases (including the bias and rank-metadata bytes); every row
   asserts bytes <= budget.
4. The `small` rival at lambda = 0 reproduces E7b's `small-dense` rows where the configuration coincides
   (weights accounting), for at least the picked configuration of each task at beta 0.05.

## What would change the plan
- If HE9 FAILS on digits10 too, then on these tasks a small dense net is at least as good as every post-hoc
  compression at equal bytes, and the seed + low-rank direction has no small-scale case left except
  extrapolating to real models. That would be the final word from this test bed.
