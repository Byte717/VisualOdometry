# X32c: does Fisher-guided rank allocation beat uniform, inverse and random once every arm is distilled with recipe v4? (MoGe-2 ViT-L, −25.0 % of the encoder module)

Rules written 2026-12-25, before any X32c number exists. The brief and approvals are in `BRIEF.md`.

**Why X32c.**
- X32 was UNINFORMATIVE: untrained, every arm was wrecked.
- X32b (823def9, b9d3faf) was NOT READ: RECIPE HARMS. Recipe v3 moved the full-model control F from probe 0 to 0.0191 in 50 steps.
- The F-only diagnosis (`../X32b_rank_distilled/addendum_F_diag/`, f51c811 and 509f189) located the harm in v3's residual at 3e-4. Training only the small pretrained tensors at 3e-5, variant (ii), left F at 0.000021.
- By the lead's rule, written before the diagnosis, that is v4. X32c reads X32b's marks with v4, under X32b's gates, at X32b's size.

**What changes from X32b, and nothing else:**
- Recipe v4 replaces v3.
- There is no residual (§3).
- The budget is ≤ 1.0 GPU h.
- The code is `code/x32c.py`: X32b's frozen `x32b.py` (06a95678…) with the residual rank Q set to 0 and the labels changed. `review/DIFF.txt` holds the whole diff. x32.py, x35.py, analyze.py and sample.json are as in X32b (analyze.py only relabelled).

## 1. Model and photos (as X32b)
- **Model:** `microsoft/moge-2-vitl`, sha256 3eefd4ab…cd5, fp32 with TF32 off, 3600 tokens, taps (5, 11, 17, 23) (gate G0b).
- **Photos:** `sample.json` is X32's, sha256 47679ab0…fd18.
  - **Held-out:** 200 KITTI photos from the 21 drives of 2011-09-26.
  - **Training pool:** the 165 photos of the 7 calibration drives, with mirrors and no truth.
  - **Probe:** the first 20 of the 64 calibration photos.
  - No held-out photo is used for training, the probe or any choice.

## 2. Signal (reused, not recomputed)
X32 run1's `fisher.json`, sha256 b8caf9fd…1404. Its known properties:
- the highest-scoring blocks are 23, 22, 9, 17 and 18; the lowest are 2, 0, 5, 1 and 7;
- split-half Spearman 0.975;
- Spearman with block index 0.89.

## 3. Arms (one parameter count; no residual)
- **Count.**
  - Every arm removes at least 25.0 % of the encoder module: P* = 304,368,640 − ⌈0.25 × 308,567,040⌉ = 227,226,880, as X32b.
  - The 96 matrices may cost P* − non-matrix parameters (2,378,752) = 224,848,128. There is no residual: v4 does not train one, so B would stay 0 and the residual would be inert.
  - Each matrix is dense or a rank-r SVD truncation costing r(m+n). Ranks are floored, then filled by largest remainder (X32's `ranks_from_fracs`).
- **G2:** every arm ≤ P*, within 0.05 % of the backbone of it. Computed before the run:
  - C: 227,226,624, which is −25.0001 % of the encoder module;
  - A, D, E0–E2: 227,225,600, which is −25.0004 % of the encoder module;
  - all: −25.345 % of the backbone, −23.648 % of the whole model.
- **Allocation (X32's rules on this budget):**

| arm | what | kept fraction per block |
|---|---|---|
| **A** | rank in proportion to the score: f_b = min(1, λ·s_b) | blocks 9, 10, 12 and 14–23 dense; lowest 0.083; taps 5/11/17/23 at 0.14/0.75/1/1 |
| C | the same fraction for every block | 0.745 (qkv rank 571–572); X32 had 0.7497 at −24.8 % of the backbone |
| D | A's fractions in reverse score order | blocks 0–8 and 10–13 dense; taps at 1/1/0.28/0.08 |
| E0–E2 | A's fractions in X32's 3 seeded random orders | |
| F | control: the full model, every matrix dense | the do-no-harm gate only; not compressed |

## 4. Distillation (recipe v4)
- **Recipe v4** is `../X32b_rank_distilled/DISTILL_RECIPE_v3.md` with one change: the residual is gone, so only the norms, biases and LayerScales train, at 3e-5. These are the 10 tensors of each block, 368,640 numbers per model.
- **Unchanged from v3:**
  - teacher, pool, order (`train_order(165, 1300)`), N = 1300 steps;
  - x35's schedule (50-step warm-up, then cosine); AdamW (0.9, 0.999), ε 1e-8, no decay; clip 1.0; batch 1; bf16 autocast;
  - the loss on both heads with equal weights, implicit K and U shift;
  - the probe (fp32, 20 photos) and the do-no-harm gate.
- **In code:** with Q = 0, X32b's `distil_v3` runs v4 unchanged. Its "new" group holds only empty tensors, so it changes nothing. The selftest checks that it equals the diagnosis's variant (ii) bit for bit on the CPU toy model.
  - On the GPU the gradient-norm reduction runs over 432 tensor entries instead of 240, so the last bit may differ while the clip is active.
  - train.jsonl's `lr_new` column logs 3e-4 × the schedule factor for the empty group; read it as the schedule.
- **Order (as X32b):**
  1. The full model is evaluated; then F trains 50 steps for its gate.
  2. C, A, D, E0, E1 and E2 each train 1300 steps and are evaluated on the 200 held-out photos ("after") only if their gate passed.
  3. Last, while time remains, each untrained arm is evaluated ("before", description only).
- **Once a gate fails:**
  - If F fails, the family is not read, and the arms run only their 50 gate steps.
  - If an arm fails, the arms after it also run only their 50 gate steps.
- **Trained tensors** are saved on the cluster only. **The originals** are checked bit-identical after each arm.

## 4b. Post-hoc description arm A_iii (the lead, after the diagnosis; never in the mark)
- **The lead's words:** "One optional description arm, only if it fits the cap after the verdict arms: A trained with (iii) (residual at 3e-5, which also passed the F gate at .00077). Label it 'post hoc, description'."
- **What it is:** X32b's arm A, with its q = 31 residual inside the same budget P* (227,226,624 parameters, the same as X32b's arms), trained with the diagnosis's variant (iii): residual and small tensors both at 3e-5. Everything else is as v4.
- **When it runs:** last, after the verdict arms and the untrained evaluations. Only if no gate has failed, and only if elapsed + 1.2 × the longest arm fits the hard stop. Its after-evaluation runs only if its own do-no-harm gate (probe(50) ≤ probe(0)) passes.
- **Never part of the gate reading or the mark.** analyze.py builds both from C, A, D and E0–E2 only (selftest).
- **What it can show:** next to the verdict arm A, whether a residual trained at a safe rate recovers more than v4's small tensors alone, at an equal parameter count. One arm, one seed, chosen after the diagnosis, so it is description only.

## 5. Metrics and verdict (as X32b §5, unchanged)
- **Metrics:**
  - per held-out photo, for U and K: AbsRel and mean |ln scale|, raw metric depth, no alignment;
  - a non-finite or ≤ 0 prediction is set to 1e-3 m and counted;
  - each arm's number is the mean over the 200 photos;
  - intervals are paired, drive-clustered, 10,000 redraws, seed 20261225, percentile 95 %.
- **Primary:** AbsRel_K after distillation. U goes through the same computation, as description.
- **Conditions:**
  1. A beats C: 1 − A/C ≥ 0.10, and that ratio's interval lies above 0.
  2. The interval of D − C lies above 0.
  3. A is below every E seed, and the interval of A − mean(E) lies below 0.
- **Informative floor:** UNINFORMATIVE if C is ≥ 3 × full's AbsRel_K or has more than 1 % bad K pixels, or if A and all three E seeds are ≥ 3 × full's.
- **Marks:**
  - **PASS:** informative, and 1, 2 and 3 all hold.
  - **KILL:** informative, and the interval of A − mean(E) includes 0 or lies above it.
  - **UNINFORMATIVE:** the floor above.
  - **NEITHER:** anything else.
- **The gate comes first:**
  - **NOT READ: RECIPE HARMS:** F or any arm fails its do-no-harm gate.
  - **NOT DECIDED:** otherwise, an arm is missing or incomplete, or a passing arm skipped more than 2 % of its steps.
- **Description only, never the mark:**
  - the before numbers; recovery and its interval; D − mean(E);
  - "little loss"; the owner-literal pair; the probes; the bad-pixel fraction;
  - reference rows: X34's W-F AbsRel_K 0.0881 at −24.8 % of the backbone, and MoGe-2 ViT-B 0.1425.

## 6. Gates (in the job; as X32b)
- **G0:** sha256 of sample.json, x32.py, x35.py and fisher.json, and of the weights; refuses an output folder that already holds records. `job.sbatch` also checks the frozen sha256 of every code file.
- **G0b:** taps. **G0d:** 165 training and 200 held-out photos.
- **G1 / G1u:** written-out K and U equal `infer()`'s, ≤ 1e-4.
- **G2:** counts as §3; F's count equals its formula; the training tensors are exactly the 10 named tensors of each block.
- **G1b:** the dense student reproduces the full model, ≤ 1e-5.
- **During the run:** originals bit-identical after each arm; the hard-stop rule (elapsed + 1.2 × the longest arm so far); records flushed after every photo.
- **Selftest (CPU, before the freeze):** `code/selftest.py`, 60 checks, all pass: X32b's checks ported to Q = 0, plus:
  - the dense Q = 0 student is bit-identical to the original blocks;
  - AdamW with the empty residual group is a no-op on it;
  - X32c's loop equals the diagnosis's variant (ii) bit for bit on the toy model;
  - A_iii's count, and that `lr_new` reaches the optimizer;
  - A_iii never moves the mark.

## 7. Compute, storage, records
- **Compute:** ilab3 Slurm, one RTX 4500 Ada. Total ≤ 1.0 GPU h:
  - **smoke run** (`smoke.sbatch`, limit 12 min) before the freeze, as X32b: gates, F's 50 steps and 20 steps of C on 8 pool photos; times and memory only, no loss, probe or gate outcome. Its log goes in `review/SMOKE.md`.
  - **main run** (`job.sbatch`): Slurm limit = 60 min − the smoke's elapsed minutes, rounded down; program hard stop 4 min under that. The values in `job.sbatch` at the freeze are the frozen ones.
  - **As run:** one smoke, 1:34, every gate passed (`review/SMOKE.md`). **Slurm limit 58 min, hard stop 54 min.** The measured 0.164 s a step projects the six verdict arms to finish near 36 min.
- **Storage:** records, logs, six trained-tensor files of about 1.5 MB each (small tensors only) and about 50 MB for A_iii, on the cluster only. Under 1 GB in total.
- **Order of use within the hard stop:**
  1. the verdict arms;
  2. the untrained evaluations;
  3. A_iii.
- Per-arm time from X32b's 50 gate steps: 0.16–0.17 s per step, so about 5.2 min an arm with probes and the after-evaluation. The six verdict arms should finish near 38 min, the untrained evaluations near 45 and A_iii near 50, under a hard stop of about 54 (set from the smoke).
- **Login name:** every remote output goes through `perl -pe 's/(?<![A-Za-z0-9])va\d{3}(?!\d)/\$USER/g'`. Before each commit, `git grep -lIE '(^|[^A-Za-z0-9])va[0-9]{3}([^0-9]|$)'` lists none of these files.
- **Blocked actions stay blocked.** No VO-Depth file is edited. Nothing is pushed.

## 8. Review and recount (as X32b)
- **Before the freeze:** one reviewer reads the rules and code (`review/REVIEW.md`).
- **After the run:** a separate agent with its own code, reading only records.jsonl and plan.json, recomputes the gate reading, the floor, conditions 1–3, the A − mean(E) interval and the mark.

## 9. Limits stated before the result
- **v4 is weak by design.** It trains 368,640 numbers per model, about 0.12 % of the backbone: the norms, biases and LayerScales. The cut matrices themselves never train. Untrained, X32 left uniform rank at 6.7 × the full model's error. If 1300 steps of v4 cannot undo most of that, the floor marks X32c UNINFORMATIVE. That would be the rules working, not a bug.
- **F's gate is nearly known in advance:** the diagnosis's variant (ii) gave 0.000021 on the same steps. F stays as the run's own control, and GPU kernels may differ slightly between runs.
- **As X32b:**
  - the Fisher score tracks block index (ρ 0.89), so a pass may show depth-guided allocation;
  - the taps (A keeps 17 and 23 dense, D keeps 5 and 11 dense);
  - A, D and E share one concentrated profile, while C spreads the cut; D − mean(E) separates the two;
  - one seed per arm; KITTI only; no planted positive control; the gate reads the training objective on pool photos.
- **The held-out photos are not fresh.** X32, X32b's full-model evaluation, X34 and X35 have read them. The recipe is the same for every arm, so this favours no arm, but it makes every after number optimistic.
- **What each mark would and would not say (review point 6).**
  - UNINFORMATIVE would say only that v4, training norms, biases and LayerScales, cannot bring the cut arms within 3× of the full model in 1300 steps. It would say nothing for or against Fisher allocation, and nothing about recipes that train the matrices or a residual. (iii) also passed F's gate (0.00077) and is untested here, apart from A_iii.
  - A PASS or KILL is about allocation with only this light recalibration. That is close to X32's untrained comparison, and it may not transfer to stronger distillation.
  - The arms' gate reads step 50 only, not later drift.
- **A_iii is post hoc.** It was chosen after the diagnosis's result, it is one arm with one seed, and its parameters split differently from A's (12.19 M go to the residual). It is description only.
- **The before numbers are X32's allocation at this slightly larger cut** (−25.345 % of the backbone against X32's −24.8 %). They are not X32's numbers.
