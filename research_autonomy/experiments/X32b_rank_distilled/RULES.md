# X32b: does Fisher-guided rank allocation beat uniform, inverse and random once every arm is distilled equally? (MoGe-2 ViT-L, −25.0 % of the encoder module)

Rules written 2026-12-25, before any X32b number exists. The brief and the approvals are in `BRIEF.md`. The recipe is `DISTILL_RECIPE_v3.md`, and these rules use it as written. The reference code is `code/x32b.py`, which imports `code/x32.py` and `code/x35.py`, verbatim copies of X32's and X35's frozen code.

**Why X32b.** X32 was UNINFORMATIVE: at a −24.8 % cut with no training, uniform rank was 6.7× the full model's error, and every arm was wrecked. The owner's test (is the gradient signal a good guide to where rank goes?) could therefore not be read. X32b reads the same marks after every arm is distilled by one recipe, at one size, on one schedule.

## 1. Model and photos (fixed before any number)
- **Model:** `microsoft/moge-2-vitl`, sha256 3eefd4ab…cd5, fp32 with TF32 off, 3600 tokens. MoGe-2 reads blocks (5, 11, 17, 23) (gate G0b).
- **Photos:** `sample.json` is X32's, sha256 47679ab0…fd18, checked by the job.
  - **Held-out:** 200 KITTI photos from the 21 drives of 2011-09-26.
  - **Training pool:** the 165 photos of the 7 calibration drives, with mirrors and no truth (`DISTILL_RECIPE_v3.md`).
  - **Probe:** the first 20 of the 64 calibration photos.
  - No held-out photo is used for training, the probe or any choice.

## 2. Signal (reused, not recomputed)
The Fisher score per block is X32 run1's `fisher.json`, sha256 b8caf9fd…1404, checked by the job. Its known properties:
- the highest-scoring blocks are 23, 22, 9, 17 and 18; the lowest are 2, 0, 5, 1 and 7;
- split-half Spearman 0.975;
- Spearman with block index 0.89.

## 3. Arms (one parameter count, residuals included)
- **Count.**
  - Every arm removes at least 25.0 % of the encoder module, counting its residuals. P* = backbone − ⌈0.25 × 308,567,040⌉ = 304,368,640 − 77,141,760 = 227,226,880.
  - What the 96 matrices may cost: P* − non-matrix parameters (2,378,752) − residuals (24·31·16,384 = 12,189,696) = 212,658,432.
  - Each matrix is either dense (m·n) or a rank-r SVD truncation costing r(m+n). Ranks are floored, then single units are added by largest remainder up to the budget (X32's `ranks_from_fracs`).
  - Gate G2: every arm is ≤ P*, and within 0.05 % of the backbone of it. The selftest finds 227,226,624 for all six: −25.0001 % of the encoder module, −25.345 % of the backbone, −23.648 % of the whole model. The job prints all three.
- **Allocation (X32's rules on the new budget):**

| arm | what | kept fraction per block |
|---|---|---|
| **A** | rank in proportion to the score: f_b = min(1, λ·s_b), λ by bisection | blocks 9 and 15–23 dense, 0–7 at 0.07–0.41 |
| C | the same fraction for every block | 0.7042 (qkv rank 540–541) |
| D | A's fractions in reverse score order ("inverse") | 0–8 and 11 dense, 22–23 at 0.09 and 0.07 |
| E0–E2 | A's fractions in X32's 3 seeded random orders | |
| F | control: the full model (every matrix dense) plus the same residuals | the do-no-harm gate only; not compressed |

- **One departure from X32, for the reason given in the recipe:** the residual is on all 96 matrices in every arm.

## 4. Distillation (`DISTILL_RECIPE_v3.md`)
- **Order (changed at review, point 1, so that the six trained arms fit the time):**
  1. The full model is evaluated, then F trains 50 steps for its gate.
  2. C, A, D, E0, E1 and E2 are each built from the frozen SVD of the pretrained matrices, trained N = 1300 steps, and evaluated on the 200 held-out photos ("after") only if their gate passed.
  3. Last, while time remains, each untrained arm is rebuilt and evaluated ("before", description only).
- **Once a gate fails:**
  - If F fails, the family is not read (§5). The arms then run only their own 50 gate steps, to report which ones the recipe harms. Nothing is evaluated after training, and the untrained evaluations are skipped.
  - If an arm fails, the arms after it also run only their 50 gate steps.
- **Trained tensors** are saved on the cluster (sha256 in plan.json). They are not committed to the repository.
- **The originals** are checked bit-identical after each arm.

## 5. Metrics and verdict
- **Metrics (X32 §4):**
  - per held-out photo, for U and K: AbsRel and mean |ln scale|, raw metric depth, no alignment;
  - a non-finite or ≤ 0 prediction is set to 1e-3 m and counted;
  - each arm's number is the mean over the 200 photos;
  - intervals are paired, drive-clustered, 10,000 redraws, seed 20261225, percentile 95 %.
- **Primary:** AbsRel_K after distillation. U goes through the same computation, as description.
- **Conditions (X32 §5 for its A family, on the after numbers):**
  1. A beats C: 1 − A/C ≥ 0.10, and that ratio's interval lies above 0.
  2. The inverse is worse than uniform: the interval of D − C lies above 0.
  3. A is beyond the noise of random: A is below every E seed, and the interval of A − mean(E) lies below 0.
- **Informative floor (X32 §5), after distillation:** the family is UNINFORMATIVE if either
  - C is wrecked (AbsRel_K ≥ 3 × full's, or more than 1 % of its K pixels non-finite or ≤ 0), or
  - A and all three E seeds are ≥ 3 × full's.
- **Marks:**
  - **PASS:** informative, and 1, 2 and 3 all hold.
  - **KILL:** informative, and the interval of A − mean(E) includes 0 or lies above it.
  - **UNINFORMATIVE:** the floor above.
  - **NEITHER:** anything else; the write-up then says the effect is not shown.
  - PASS and KILL cannot both hold.
- **The gate comes first:**
  - **NOT READ: RECIPE HARMS:** F or any of the six arms fails its do-no-harm gate. No mark is given.
  - **NOT DECIDED:** otherwise, if the full model or an arm is missing or incomplete, or a passing arm skipped more than 2 % of its steps (skipped plus non-finite).
- **Why F blocks (review point 2).** The lead's rule names "the full model and every arm". F is also the only gate that can see harm: a wrecked arm almost surely lowers its own probe in 50 steps even if the recipe also moves its good parts. Such harm would also bias condition 1. A, D and E keep 40 matrices dense, each with a residual trained on what is close to a perfect start, and C keeps none.
- **Why one failed arm leaves no mark (review point 3).** Conditions 1–3 and the floor need all six arms. An arm that is not read leaves the family without a mark.
- **Description only, never the mark:**
  - the before (no-training) numbers;
  - recovery, (before − after)/(before − full), with its interval;
  - D − mean(E) (X32's concentration point);
  - "little loss": an after number whose interval of X/full has an upper bound ≤ 1.10;
  - the owner-literal pair "A beats C by ≥ 10 %" and "D worse than C" by means;
  - the probe values; distance to the teacher; the bad-pixel fraction;
  - the reference rows below.
- **Reference rows (description; X34 at a427779, same photos and protocol, no training):**
  - X34's W-F width pruning, AbsRel_K 0.0881, at −24.8 % of the backbone;
  - MoGe-2 ViT-B as released, 0.1425 (104.7 M parameters).
  - These rows put X32b's numbers next to the best compression found so far. They are not in the mark.

## 6. Gates (in the job; a failure stops the run)
- **G0:** the sha256 values of `sample.json`, x32.py (377f11dd…), x35.py (7552274f…) and X32's fisher.json; the weights' sha256 (x32's loader); refuses an output folder that already holds records. `job.sbatch` also checks the frozen sha256 of every code file.
- **G0b:** taps (5, 11, 17, 23).
- **G0d:** 165 training and 200 held-out photos.
- **G1 / G1u:** the written-out K and U depths equal `infer()`'s on probe photo 1, max relative difference ≤ 1e-4.
- **G2:** each arm's count, both by formula and by counting the parameters and factor buffers the encoder can reach, is ≤ P* and within 0.05 % of the backbone of it; F's count equals its formula. The pretrained tensors that train are exactly the 10 named tensors of each block.
- **G1b:** the student with every matrix dense and a zero residual reproduces the full model's K and U depth on probe photo 1, max relative difference ≤ 1e-5.
- **During the run:**
  - the originals are bit-identical after each arm;
  - the run stops before an arm if elapsed time + 1.2 × the longest arm so far would pass the hard stop (the untrained evaluations use their own longest time);
  - records are flushed after every photo, and the training log every 50 steps.
- **Selftest (CPU, before the freeze):** `code/selftest.py`, 50 checks, all pass. They cover:
  - the budget and the six arms' counts;
  - the student module on real DINOv2 blocks: identity, full-rank equality, counting, groups, and a dense layer with zero residual bit-identical to the original (added after smoke 1's G1b stop, §7);
  - the U-mode solver and implicit gradient against an exact solve and finite differences;
  - loss, gate, order and schedule;
  - a toy end-to-end distillation, a toy failed gate and the F control;
  - every verdict branch, including F's gate and the order gate-before-completeness.

## 7. Compute, storage, records
- **Compute:** ilab3 Slurm, one RTX 4500 Ada (24 GB). Total ≤ 1.2 GPU h:
  - **smoke run** (`smoke.sbatch`, limit 12 min) before the freeze. It covers gates G0–G2, F's 50 gate steps and 20 steps of arm C on 8 pool photos, and records timings and memory only. It loads no held-out photo and shows no loss, probe value or gate outcome. Its log goes in `review/SMOKE.md`.
  - **main run** (`job.sbatch`): Slurm limit = 72 min − the smoke's elapsed minutes, rounded down, and program hard stop 4 min under that. The values written in `job.sbatch` at the freeze are the frozen ones.
  - **As run:** two smokes (`review/SMOKE.md`). Smoke 1 (0:43) stopped at G1b: 1.7e-5 > 1e-5, a fp32 rounding difference from adding the bias outside the fused product. The fix is bit-identical and has a regression test; the limit is unchanged. Smoke 2 (1:37) passed every gate, G1b 0.0. Both count: 72 − 2.33 → **Slurm limit 69 min, hard stop 65 min**.
- **Storage:** records.jsonl, train.jsonl, plan.json, marks.json, logs, and six trained-tensor files of about 50 MB each, on the cluster only. Under 1 GB in total, and under the 5 GB cap.
- **Login name (team rule §11, lead's fixes of 2026-12-25):**
  - Every remote output is scrubbed with `perl -pe 's/(?<![A-Za-z0-9])va\d{3}(?!\d)/\$USER/g'` before it enters the repository. Unlike `\b`, this also catches the name when an underscore follows it.
  - At each commit, `git grep -lIE '(^|[^A-Za-z0-9])va[0-9]{3}([^0-9]|$)'` must list none of X32b's files.
- **Blocked actions stay blocked** (team rule §12). No VO-Depth file is edited. Nothing is pushed.

## 8. Review and recount
- **Review:** one fresh reviewer reads the rules, the recipe and the code before the freeze (`review/REVIEW.md`). Fixes are logged there.
- **Blind recount of pass/kill only:** after the run, a separate agent with its own code, reading only records.jsonl and plan.json, recomputes:
  - the gate reading;
  - the floor;
  - conditions 1–3;
  - the A − mean(E) interval;
  - the mark.

## 9. Limits stated before the result
- **Depth (X32 §5).** The Fisher score tracks block index (ρ 0.89). A pass may show depth-guided allocation, not something finer.
- **Taps.** A keeps the taps 17 and 23 dense, with 11 at 0.64 and 5 at 0.12. D keeps 5 and 11 dense, with 17 at 0.24 and 23 at 0.07.
- **Concentration.** A, D and E share one concentrated profile, while C spreads the cut. Condition 2 mixes "wrong ranking" with "concentrated vs spread"; D − mean(E) separates them.
- **The residual takes part of the budget.** 12.2 M parameters go to trained residuals, so the untrained arms keep less rank than X32's (C: 0.704 against 0.750). The before numbers are therefore not X32's numbers.
- **Training.** One seed per arm. The recipe is untuned: q, the learning rates, N and τ were fixed before any loss was seen.
- **KITTI only.** Distilling on KITTI drives flatters a KITTI test.
- **No planted positive control.** X35's control showed v2 could recover a representable gap; v3 has none of its own. The F gate and the per-arm gates only check that training does no harm.
- **Do-no-harm gate.** It reads the training objective on photos in the pool, not held-out error.
- **The held-out photos are not fresh (review point 7).**
  - X32, X34 and X35 have already read these 200 photos.
  - X34's held-out finding (v2 made good arms worse) is part of why v3 exists.
  - The recipe is the same for every arm, so this exposure does not favour one arm over another. It does make the after numbers of every arm optimistic as estimates of new data.
