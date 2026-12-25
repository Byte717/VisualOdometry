# SPEC T5: can a loop be trained so that extra passes do no harm? (one bounded test)

Pre-registered 2026-12-24, before any T5 run, after T4 (`RESULT_T4cd.md`). Exploratory: the question was chosen
after seeing T4. The pass mark below was suggested by the team-lead session and is fixed here before any run.
No literature was searched for T5.

## Why T5
T4c: with input injection a loop trained on K = 1-3 hops and run with T = K passes extrapolates to K = 4-6
(`lin` 96.78%, `mlp` 85.94%, `add` 69.06% mean accuracy over K = 4-6). But two passes more than the number of hops
cost 57-72 points (HT16), and the per-pass change never falls toward 0: no loop settles to a fixed point. A loop
that has to be told exactly how many passes to run cannot "think longer at test time", which is the efficiency
the owner asked about. T5 asks whether training with extra passes fixes this without losing the extrapolation.

My prediction, with the reason: the hold will be learned, but extrapolation will be lost. To stop after K hops
the loop has to read K, and K enters as a one-hot whose bits for K >= 4 are never on in training, so for unseen
K the stopping rule is untrained. If so, with this input encoding "hold after K" and "extrapolate in K" conflict.

## 0. Rules
`SPEC.md` section 0 and `SPEC_T4.md`'s opening rules apply. Code `code/t5_*.py`, records `results/t5_*.jsonl`.
Reuse T3/T4c code by import (`t3_extrap.py`, `t3_stack.py`, `t4cd_*.py`); edit none of it.

## 1. Setup (identical to T4c except the training loss)
- Pointer chasing, n = 6, K one-hot input (Kmax = 8), training K uniform in {1, 2, 3}, training stream seed
  70000 + s, test sets 80000 + 100 s + K for K = 1..8, width 64, 5 hidden layers, loop at (i, j) = (2, 3).
- Variants `add` (alpha0 = 1), `lin` and `mlp` (zero-initialised paths), each at **its T4c-picked recipe**
  (`add` SGD 0.01 / 20,000; `lin` SGD 0.03 / 5,000; `mlp` SGD 0.01 / 5,000). No new recipe search (T4c showed
  that val at K <= 3 cannot rank recipes for extrapolation).
- Training schemes (the label is always pi^K(s), the node after K hops):
  - `multiT`: run K + 4 passes; loss = mean of the cross-entropies of the read-outs after passes K, K + 1, ...,
    K + 4 (the layers after j applied to each z_t).
  - `randT`: draw e uniformly from {0, 1, 2, 3, 4} per training example (generator seed 71000 + s); run K + e
    passes; loss at the last pass only.
- Final seeds 0-9. No choice is made, so tuning seeds are not used.

## 2. Measurements (test)
acc(K, T) for K = 1..8 and T = K - 1 .. K + 4; P = mean of acc(K, K) over K = 4, 5, 6; hold
H = mean over K = 1, 2, 3 of acc(K, K + 2) - acc(K, K); the per-pass change |z_{t+1} - z_t| / |z_t| up to
t = K + 4. The T4c rows of the same variant, recipe and seed are the reference (same stream, same init).

## 3. Pass mark (per variant and scheme; seeds 0-9)
- (i) hold: mean H >= -5 points;
- (ii) extrapolation kept: mean P >= 0.9 x the variant's T4c P (`add` 62.15, `lin` 87.10, `mlp` 77.35);
- **PASS** if both. Report H and P - P_T4c with `common.paired_ci` (paired by seed with T4c).
- **HT17 (primary)**: at least one (variant, scheme) PASSes. Prediction: no (fails on (ii)).
- If nothing passes, T5 stops there: no further variants are tried.

## 4. Exploratory (labelled; run in the same budget, not a rescue)
- `scalarK`: the same two schemes for `lin` and `mlp` with K / 8 appended as one extra input (the one-hot kept).
  A scalar can, in principle, support a count-down that extends past K = 3. No prediction.

## 5. Budget
At most 2 processes; about 3 hours. Cut `scalarK` first.
