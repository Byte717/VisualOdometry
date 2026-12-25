# Report: threading a later layer back into an earlier one

2026-12-24. The owner's idea 2, as the owner meant it: take a trained network, pick layers i < j, and feed layer j's
output back into layer i, so the block i..j runs again before the rest of the network. Questions: what does the loop
do to accuracy, to efficiency, and to how much the model can learn? Variation: add new layers on the backward path
from j to i.

## The answer in one paragraph
**What happens if you thread j back to i?** In three regimes, nothing good.
- **On a trained net with no training,** the loop damages it: plain feedback pushes it to near chance, and even
  damped or averaged loops never help (0 of 1,920 settings gain).
- **Fine-tuned,** it gains nothing over plain fine-tuning; the new feedback path just stays at its zero start.
- **Trained from scratch,** it gives no reliable gain per parameter or per FLOP on ordinary classification, and it
  memorises random labels worse than a plain net of the same size.
The one positive regime is a task that is itself iterative (pointer chasing). There a loop that re-feeds the
input every pass generalises to more steps than it was trained on: 69-97% on unseen hop counts, against 28-30%
for plain nets. Whether new backward-path layers help there is not settled: across near-tied training recipes
that validation cannot tell apart, one new layer ranges from +28 points better to 16 points worse than plain
re-feeding (better in 25 of 35 recipe pairs); two new layers are better in 30 of 35 pairs but not under an
equally faithful rerun of the protocol (-2.25, UNCLEAR). But the loop has to be told exactly how
many passes to run. When it is trained to hold its answer under extra passes, it settles, and then it no longer
extrapolates (30-33%). So on these tasks a loop can save parameters on an iterative task, but it cannot be used to
"think longer" at test time.

Status: T1-T5 are done. Each group was built by one agent and checked by an independent reviewer (two rounds where a
repair was needed). All are written up in `RESULT_T1.md` ... `RESULT_T5.md`, with the reviewers' corrections at the
end of each. Nothing here used the internet except the separate literature chat, which wrote `LITERATURE.md`; claims
taken from it are marked *(lit)*. Next stage: `PLAN_NEXT.md` recommends closing the track.

## 0. Setup and symbols
- Networks: MLPs with 5 hidden layers of width 64 (`mlp64`), ReLU; also width 32 (`mlp32`), a residual version
  (`res64`) and a small CNN. Tasks: `planted` and `global` (synthetic, 20 inputs, binary), `digits2` and `digits10`
  (sklearn's 8 x 8 digits), and pointer chasing (below).
- Thread (i, j): u = the input of layer i, B = layers i..j. Pass 1: z_1 = B(u). Pass t >= 2:
  z_t = B(c(u, z_{t-1})). After T passes the rest of the net runs on z_T. T = 1 is the plain net.
- Feedback rules c: `rep` c = z (the literal idea: j's output replaces i's input); `add` c = u + alpha z (the input
  is re-fed every pass); `lin` c = u + F z (one new linear layer on the backward path); `mlp`
  c = u + G2 relu(G1 z + c1) + c2 (two new layers). `lin` and `mlp` are the owner's variation.
- Cost: a loop adds (T - 1)(j - i + 1 + p) layer evaluations per example, p = 0 (rep, add), 1 (lin), 2 (mlp).
- Every comparison: choices on val with tuning seeds 100-102; final seeds 0-9; test read once; paired difference d
  in accuracy points (loop minus control), mean [95% bootstrap CI] wins/10. WORKS: mean >= +0.5 and CI lower > 0.
  FAILS: CI upper < +0.5. UNCLEAR: otherwise. HURTS (zero-shot): the drop is >= 0.5 with CI lower > 0. Anything that
  WORKS was rerun on fresh seeds 10-19.
- Controls: plain fine-tuning, an adapter, a compute-matched deeper net and an untrained loop path (for a trained
  net); plain nets with the same parameters, the same compute per example and the same training compute (from
  scratch); matched-noise and damped / averaged loops (zero-shot).

## 1. What was run
| group | question | file |
|---|---|---|
| T1 | a loop added to a trained net: zero-shot, fine-tuned, loop-only | `RESULT_T1.md` |
| T2 | loops trained from scratch vs plain nets at equal parameters, compute per example and training compute; efficiency frontier; capacity on random labels | `RESULT_T2.md` |
| T3 | pointer chasing, extrapolation to more hops, a small CNN | `RESULT_T3.md` |
| T4ab | zero-shot loops with damping, averaging and a matched-noise control; did a trained loop switch off? | `RESULT_T4ab.md` |
| T4cd | which backward path extrapolates on pointer chasing; a harder pointer task | `RESULT_T4cd.md` |
| T5 | can a loop be trained so that extra passes do no harm? | `RESULT_T5.md` |

Pre-registrations: `SPEC.md` (T1-T3), `SPEC_T4.md`, `SPEC_T5.md`, each written before its runs. T4 and T5 are
exploratory: their questions were chosen after seeing earlier results.

## 2. Results

### 2.1 A loop added to a trained net (T1, T4ab; mlp64 unless stated)
- **Zero-shot:** `rep` pushes the net close to chance (drops of 32-52 points on planted, global, digits2; 83-87 on
  digits10). `add` costs 1.4-3.4 points on planted and global and 14-81 on digits. 48 of 48 rep/add cells HURT on
  planted, digits2 and digits10, 36 of 48 on global. The residual net is hurt less on digits only.
- **Damped and averaged loops** (z_{t+1} = (1 - eta) z_t + eta B(c(u, z_t)), or the mean of z_1..z_T): damping cuts
  the damage in 96-97% of the cells where the plain loop hurts, but no damped or averaged cell gains (0 of 1,920); the best loop picked on val is below
  the base on planted and global on both architectures (HT9 FAILS 8 of 8). *(lit: small gains were reported for
  damped loops in the middle of large residual language models; not seen here.)*
- **Loop vs random move of the same size:** on res64 the loop hurts less than noise (156 of 192 cells, pooled); on
  mlp64 noise hurts less than the loop (167 of 181).
- **Fine-tuned** (pre-registered, seeds 0-9): loop minus plain fine-tuning +0.00 / -0.56 / +0.03 / -0.06 (planted,
  global, digits2, digits10): FAILS on all four. Training only the loop on a frozen net vs only an adapter: FAILS on
  all four. Learned vs untrained loop path: FAILS (digits2), UNCLEAR (digits10), untested on planted and global (the
  picked loop was `rep`, so the control was the same model). The same on mlp32 and res64 (8 of 8 FAIL).
- **Why:** the fine-tuned loops never switched on. The digits nets already fit their training data, so the zero-
  started path got gradients of about 1e-4 and stayed near 0; cutting the loop changes accuracy by 0.03 points (T4b).

### 2.2 Loops trained from scratch (T2, mlp64)
| loop minus control | planted | global | digits2 | digits10 |
|---|---|---|---|---|
| equal parameters (primary) | +1.82 WORKS; fresh -2.83 UNCLEAR | +0.62 WORKS; fresh +0.19 UNCLEAR | +0.22 UNCLEAR | -0.36 FAILS |
| equal compute per example | +2.55 WORKS; fresh -2.76 UNCLEAR | +0.27 UNCLEAR | -0.17 FAILS | +0.14 FAILS |
| equal training compute | +3.16 WORKS; fresh -1.96 UNCLEAR | +0.84 WORKS; fresh +0.66 WORKS | +0.14 UNCLEAR | -0.28 FAILS |

- The only win that held on fresh seeds (global, equal training compute) comes mostly from the control: the plain
  net trained longer overfits. Against the equal-parameter net on those seeds the loop is +0.19 (UNCLEAR).
- These loops do use their passes: cutting them to one pass drops accuracy by 28, 64, 70 and 2 points (T4b).
- **Efficiency:** the picked loops cost 1.7-2.8 x the MACs of their base. On the accuracy-vs-MACs frontier of plain
  nets, 9 of 12 loop points lie below it; the best is above it by +0.25 points (a tie). At the plain net's learning
  rate, 131 of 1,152 loop runs diverged.
- **How much it can learn** (random labels, mlp32): at 4,000 examples the loop memorises 92.7% against 96.2% for a
  plain net with the same parameters (-3.44 [-4.94, -1.93]). *(lit: memorisation tracks unique parameters.)*

### 2.3 Pointer chasing: a task that needs iteration (T3, T4cd, T5)
Input: a random map on n = 6 nodes and a start node; output: the node after K hops. Majority-class rate about 17%.
- **Equal parameters, trained and tested at the same K** (T3, primary): K = 3 WORKS (+0.65, fresh +0.80; the loop
  reaches 100.00%); K = 2 FAILS (every net about 100%); K = 4 not determined by the protocol (the recorded pick loses
  by 2.26; equally faithful reruns that pick a near-tied configuration win by about 1 point; none holds on fresh seeds).
- **Extrapolation** (T3, T4c): trained on K = 1-3 with K given as input, run with T = K passes, tested on unseen
  K = 4-6 (P = mean accuracy over K = 4-6):

| arm | P |
|---|---|
| `rep` loop (no re-feeding) | 19.6% |
| `add` loop (input re-fed) | 69.1% |
| `lin` loop (one new backward layer) | 96.8% |
| `mlp` loop (two new backward layers) | 85.9% |
| plain nets (5, 7, 12 layers; T3) | 27.5-30.1% |

  - Re-feeding the input is needed: `add` - `rep` +49.5 WORKS, and +47 to +75 in every implementation checked.
  - **The owner's variation:** at the recorded picks, `lin` - `add` is +27.7 and `mlp` - `add` +16.9 (both WORKS).
    Neither is determined by the protocol. Validation at K <= 3 is at 100% for many recipes, so it cannot pick the
    recipe that extrapolates best (near-tied recipes range over 62-98%). Under an unstacked rerun `mlp` - `add` is
    -2.25 (UNCLEAR); `lin` keeps its pick only by 1-19 val answers, and at the next recipe `lin` - `add` is -16.05
    (FAILS). Over 35 pairs of near-tied recipes, `lin` beats `add` in 25 and `mlp` beats `add` in 30.
  - Caveat: K is a one-hot input and its bits for K >= 4 are never on in training, so plain nets have no trained
    route to more hops; their failure is partly by construction.
- **Overthinking** (T4c): two passes more than the number of hops cost 47-72 points (57-72 at the recorded picks); one pass more drops the
  injected loops to 0-2%. The per-pass change never falls toward 0: no loop settles to a fixed point.
- **Training for a hold** (T5, prediction: fails): with a loss at passes K..K+4, or at a random K + e, the loops
  settle (two extra passes cost 0-1 point), but P falls to 30-33% in all 6 arms (pass mark 62-87%): 0 of 6 pass.
  The `add` loop switched its feedback off. The loops learn to stop by reading K, and the K inputs above 3 are never
  trained, so they cannot stop correctly at an unseen K. This also holds at T4c's best-extrapolating recipes.
- **Harder pointer task, no K input** (T4d, secondary): the `mlp` loop beats the equal-parameter plain net by +1.41,
  but the pick of the best loop is a near-tie; with `lin` picked (an unstacked rerun) the mark is FAILS. Not
  determined by the protocol.
- **Small CNN on digits10** (T3, exploratory): every zero-shot loop HURTS (30 of 30 cells); fine-tuning with a loop
  vs plain fine-tuning FAILS; loop from scratch vs a CNN with equal parameters UNCLEAR.

### 2.4 Reliability
- Every RESULT number was recomputed by its reviewer from the JSONL records and samples were rerun bit for bit
  (for example T3 round 2: 1,245 checks, 418 of 418 rows; T5: 885 checks, 6,720 of 6,720 rows). I recomputed
  headline numbers myself (T2 planted +1.82 and global +0.62; T3 K = 4 unstacked +1.01; T5 `lin` P 30.66%).
- A recurring hazard: near-tied picks on val decided by float rounding. It changed the stated conclusion four times
  (T3 K = 4, T4c `mlp` - `add` and `lin` - `add`, T4d). Each RESULT now says which marks are not determined by the protocol.

## 3. The owner's three questions
- **Accuracy:** no gain on ordinary tasks in any regime; a clear gain only on an iterative task, and only with the
  input re-fed every pass.
- **Efficiency:** more compute per example (1.7-2.8 x) for no accuracy gain on ordinary tasks; on the iterative task
  the loop extrapolates where plain nets cannot, but cannot spend extra passes usefully (T4c, T5).
- **How much it can learn:** less, not more: loops memorise random labels worse than plain nets of equal size.
- **Variation (new backward-path layers):** on a trained net they change nothing. On the iterative task they help
  in most near-tied training recipes (one layer: 25 of 35 recipe pairs; two layers: 30 of 35), by up to 28 points,
  but at some recipes they lose by up to 16, and validation cannot tell which recipe you have. So: often better,
  not reliably better.

## 4. Literature context *(lit; from `LITERATURE.md`, written by the separate chat)*
- The mechanism (re-running a block with tied weights) and converting a trained net into a looped one are published.
  No novelty is claimed here.
- Looping a trained net without training hurts in almost every published case; damped or averaged loops in the
  middle of large residual nets gain 0-2.6 points. Our small nets show the damage but not the gain.
- With training, published loops win per parameter and on reasoning or iterative tasks, not per FLOP on ordinary
  classification. Our results agree, except that our small MLPs showed no reliable win per parameter either.
- Re-feeding the input each pass is known to be what lets loops handle harder inputs at test time (Bansal et al.
  2022, which `THEORY.md` section 6 wrongly credits to Schwarzschild et al. 2021).

## 5. Negative results (kept)
- No loop on a trained net beat plain fine-tuning, an adapter or a deeper net (4 tasks, 3 architectures, and a CNN).
- Zero-shot loops hurt in almost every cell; damping and averaging reduce the damage but never produce a gain.
- From-scratch wins at equal parameters did not replicate on fresh seeds.
- Loops memorise random labels worse than plain nets with the same parameters.
- Loops diverge more often at a plain net's learning rate.
- Loops that extrapolate cannot run extra passes; loops trained to hold cannot extrapolate (T5, 0 of 6).

## 6. Limits
- Small MLPs and one small CNN, sklearn digits, synthetic and pointer tasks, CPU only. Statements about large loops
  come only from the literature.
- Pointer chasing is a task built to need iteration; it is a positive control, not evidence about ordinary data.
  Its one-hot K input handicaps plain nets and blocks stopping at unseen K.
- Several marks depend on near-tied picks that float rounding decides; they are labelled in each RESULT.

## 7. Next stage
`PLAN_NEXT.md` recommends closing the threading track. It gives a minimal depth-refinement test with odds, for the
owner to decide: a tied loop matching an untied refinement stack at fewer parameters (about even), extra passes
helping (under 20%, given T5), and a raw depth-error gain above a few percent (very low, because the team's depth
archive finds most raw error is one scale per photo, which a loop on frozen features cannot fix).

## 8. Files
- Pre-registration: `SPEC.md`, `SPEC_T4.md`, `SPEC_T5.md`. Theory: `THEORY.md`. Literature: `LITERATURE.md`.
- Results: `RESULT_T1.md` ... `RESULT_T5.md`; records `results/t*_*.jsonl`; analysis scripts `code/t*_analyze.py`;
  figures `figures/` (each with its CSV).
- Reviews: `verify/T1_r1`, `T2_r1`, `T2_r2`, `T3_r1`, `T3_r2`, `T4ab_r1`, `T4cd_r1`, `T4cd_r2`, `T5_r1`.

**Owner decision, 2026-12-24: the threading line is closed.** The owner chose to close it; the minimal depth
test in `PLAN_NEXT.md` was not run. Reopen only if the owner asks.
