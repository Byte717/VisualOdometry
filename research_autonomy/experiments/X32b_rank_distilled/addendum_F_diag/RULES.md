# X32b addendum: which part of recipe v3 harms the full model? (F-only diagnosis)

Rules written 2026-12-25, before any diagnosis number exists. X32b (823def9, b9d3faf) found **NOT READ: RECIPE HARMS**: the full-model control F moved from probe 0 to 0.0191 in 50 steps of recipe v3, against a limit of 1e-3. The code is `code/diag.py`. It imports X32b's frozen `x32b.py` (sha256 06a95678…) and checks it.

## 0. Approval (team lead, 2026-12-25; the owner's "Yes, lead decides all")
> **Yes to the F-only diagnosis** (≤ 3 GPU min, calibration photos only, no held-out). Use the full model as student and run 50 steps for each variant: (i) residual only; (ii) old small tensors only; (iii) residual at 3e-5; (iv) warm-up or a larger Adam ε; plus (v) fp32 for the best of those, to test your bf16-noise hypothesis.
> **Decision rule, written before you look:** v4 is the first variant whose F probe after 50 steps is ≤ 1e-3, the same limit. If one passes: write X32c (the rank family with v4, rules first, the same gates and marks as X32b, ≤ 1.0 GPU h) and freeze. I'll also queue X34c (W-F + v4) with the X34 session. If none passes: report "no do-no-harm recipe found at batch 1 within this budget", and the distillation line closes.
> Commit the diagnosis as an addendum to X32b.

## 1. What is fixed (as X32b's F gate)
- **Student:** F, the full MoGe-2 ViT-L as in X32b: every matrix dense, with the rank-31 residual on all 96 matrices (A seeded as X32b, B = 0) and the same 10 small pretrained tensors per block. G1b checks that it starts equal to the teacher.
- **Training steps:** X32b's order (`train_order(165, 1300)`). Only its first 50 items are used. The schedule is `lr_factor` over 1300 steps, so the 50 steps are exactly X32b's F gate steps.
  - Recipe v3's loss: both heads, equal weights, implicit K and U shift.
  - AdamW, betas (0.9, 0.999), no weight decay; clip 1.0; batch 1.
  - Everything not named in §2 is unchanged.
- **The 50 steps lie entirely inside v3's warm-up.** `lr_factor` gives lr·(t+1)/50 for t < 50 (self-tested).
- **Probe:** recipe v3's probe, fp32 with TF32 off, on X32b's 20 probe photos, read once after step 50.
  - The step-0 probe is not run: F starts at 0 by construction (G1b is exact; X32b measured 0.000000).
- **Photos:** only the ≤ 50 pool photos that the 50 order items use, plus the 20 probe photos. These are calibration drives with their truth deleted. No held-out photo is loaded.

## 2. Variants (run in this order, which is also the decision order)
| | trains | lr residual (A, B) | lr small tensors | Adam ε | precision |
|---|---|---|---|---|---|
| v3 (X32b, reference) | both | 3e-4 | 3e-5 | 1e-8 | bf16 autocast |
| **(i)** residual only | A, B | 3e-4 | frozen | 1e-8 | bf16 |
| **(ii)** small tensors only | norms, biases, LayerScales | frozen (B stays 0) | 3e-5 | 1e-8 | bf16 |
| **(iii)** residual at 3e-5 | both | 3e-5 | 3e-5 | 1e-8 | bf16 |
| **(iv)** larger Adam ε | both | 3e-4 | 3e-5 | **1e-4** | bf16 |
| **(v1)** one fp32 step | as the best of (i)–(iv) | | | | fp32; 1 step, no probe |
| **(v)** fp32 | as the best of (i)–(iv) | | | | fp32 (autocast off, TF32 off) |

- **(iv) is the larger-ε variant, not a warm-up.** v3 already warms up over exactly the 50 gate steps (§1), so a longer warm-up would only lower the learning rate inside the window. (iii) tests that already.
- **Why ε = 1e-4.** An order-of-magnitude estimate made before the run, one value, not tuned. Adam's step is about lr·g/(|g| + ε).
  - The arms' gradients are clipped to total norm 1 over 12.56 M trainable numbers (A and B 12,189,696; small tensors 368,640): about 2.8e-4 per number at RMS size. The clip is active: X32b's arms logged pre-clip norms of 2.3–8.5 at step 50.
  - F's step-1 gradient comes only from the bf16 discrepancy. Its loss is near the floor (4e-5, against the arms' ~2), so the estimate is about 1e-5 per number or less.
  - ε = 1e-4 shrinks F's noise steps about 10× or more. An arm element of RMS size still gets most of its normalised step. Gradients are heavy-tailed, though, so smaller elements are damped more.
  - The run records each group's step-1 gradient RMS, taken before clipping, so this estimate can be checked afterwards.
- **"Best" for (v):** the lowest step-50 F probe among the variants of (i)–(iv) that ran. Ties go to the earlier one.
- **(v1), then (v).**
  - (v1) is one fp32 step of the best variant, with no probe, about 2 s. It always runs if 15 s remain. Its step-1 loss and gradient RMS are the hypothesis itself: if both are exactly 0, AdamW takes no step, as the selftest shows.
  - The full 50-step (v) runs only if its estimate fits: the bf16 probe time + 50 × (v1)'s measured fp32 step.
  - The reviewer estimated that fp32 with TF32 off costs about 1 s a step, so (v) may not fit the 3-min cap. Then (v1) is the hypothesis check. (v) cannot be v4 in any case (§3).

## 3. Decision (the lead's rule, applied by `diag.py`'s `decide`)
- **v4** is the first variant, in the order (i), (ii), (iii), (iv), whose F probe after 50 steps is ≤ 1e-3. NaN fails.
- **(v) cannot be v4.** The lead's answer, given before any run, was A: "(v) in fp32 is vacuous for F, so it runs as a hypothesis check only and can't become v4. If (i)–(iv) all fail, the line closes." The frozen constant is `V_CAN_BE_V4 = False` in diag.py. The lead also confirmed "(iv) with ε = 1e-4 is fine, since the warm-up already covers the gate window".
- **An earlier variant that did not run** (time or memory) before any pass leaves the decision **NOT DECIDED**. "The first that passes" is then unknown.
- **If v4 exists:** write X32c rules (the rank family with v4, the same gates and marks as X32b, ≤ 1.0 GPU h) and freeze. The lead queues X34c.
- **If none passes:** "no do-no-harm recipe found at batch 1 within this budget", and the distillation line closes.

## 4. What each comparison can show (stated before the run)
- **(v) is vacuous as a gate for F.** In fp32 the student equals the teacher bit for bit, so the training loss and every gradient are exactly 0. AdamW with no weight decay then does not move. The selftest shows this in exact arithmetic: step-1 loss 0, gradient RMS 0, probe after 50 steps 0.
  - This assumes bit-exact GPU kernels, and no valid teacher depth below the soft log's 0.1 m, where the soft log differs from ln.
  - X32b's F had probe(0) = 0.000000, and logged a fraction of 0.0 of its student depths below 0.1 m during training (`below_eps_frac`).
  - So (v) ≈ 0 is expected. It is consistent with the bf16 discrepancy being what drives the harm, but it says nothing about how the recipe treats an imperfect start.
  - If (v) is clearly above 0, GPU fp32 training is not exact here, and that will be reported.
- **(i) against (ii)** says which group carries the harm at v3's rates. Both may.
- **(iii) and (iv)** against X32b's v3 (0.0191) say whether a 10× smaller residual rate, or a damped Adam normalisation, is enough.
- All of this is the F control only. A passing variant leaves a perfect model alone for 50 steps. It does not show that the variant distils the arms well; X32c would test that.

## 5. Gates (in the job; a failure stops it)
- **G0:** sha256 of sample.json, x32b.py (X32b's frozen 06a95678…), x32.py and x35.py.
- **G0d:** 165 pool photos.
- **G1b:** dense student with zero residual against the full model, K and U depth on probe photo 1, max relative difference ≤ 1e-5.
- **During the run:**
  - each variant's frozen groups are unchanged after its 50 steps (recorded);
  - the original weights are bit-identical after each variant (assert);
  - one result line per variant is flushed to diag.jsonl.
- **Selftest (CPU, before the freeze):** `code/diag_selftest.py`, 19 checks, all pass. One covers the one-step (v1) path. They cover:
  - with v3's settings, `distil_diag` equals X32b's frozen `distil_v3` bit for bit;
  - each variant trains only its groups, and its learning rates and ε reach the optimizer;
  - the exact-arithmetic F (§4);
  - `best_of`, and the decision including NOT DECIDED and NaN.

## 6. Compute, storage, records
- **One Slurm job** on ilab3, one RTX 4500 Ada, `-t 00:03:00`: the lead's cap of 3 GPU min, enforced by Slurm. There is no smoke run, since the budget has none. The loop is distil_v3's, checked bit-identical on CPU.
- **Program hard stop: 168 s from the job's start.** The sbatch script passes its own start time, so the preamble and imports count (review point 4).
  - A variant starts only if elapsed + 1.2 × its estimate ≤ 168 s.
  - The estimate is the longest bf16 variant so far (30 s before any). For (v), it is the probe time + 50 × (v1)'s fp32 step.
- **Projection:**
  - preamble and imports about 15 s, setup about 47 s;
  - each bf16 variant about 17 s (X32b: F's 50 steps 8.8 s, probe 6.7 s);
  - (i)–(iv) done near 130 s, (v1) a few seconds after;
  - (v) runs only if it fits.
- **If Slurm ends the job early,** the variants finished so far are in diag.jsonl, one flushed line each. The decision needs only (i)–(iv).
- **Storage:** run.out.txt, diag.jsonl, diag.json. No tensors are saved.
- **Login name:** every remote output goes through `perl -pe 's/(?<![A-Za-z0-9])va\d{3}(?!\d)/\$USER/g'`. Before each commit, `git grep -lIE '(^|[^A-Za-z0-9])va[0-9]{3}([^0-9]|$)'` lists none of these files.

## 7. Review and recount
- **Before the freeze:** one reviewer reads these rules and the code.
- **After the run:** a separate agent with its own code, reading only diag.jsonl and these rules, recomputes each variant's pass or fail, the best of (i)–(iv) and the decision.

## 8. Limits stated before the result
- One seed. The 50-step window only: a variant that passes at step 50 may still drift later. X32b's gate also reads only step 50.
- The probe uses pool photos, not held-out ones.
- F only (§4).
- ε is set by estimate, not search.
- If (ii) is v4, the recipe trains no residual. The arms could then adapt only their norms, biases and LayerScales.

## 9. Review (pre-freeze, one reviewer): freeze yes
Points taken over:
- the clock is anchored to the job start, with the hard stop at 168 s;
- the one-step fp32 check (v1) is added, because the full 50-step (v) may not fit 3 min;
- the trainable count is 12.56 M, not 14.6 M;
- heavy-tailed gradients are noted;
- the clip evidence is cited;
- the soft-log and kernel conditions are stated for the exact zero;
- the step-1 RMS is stated as pre-clip;
- diag_frozen.sha256 is created at the freeze;
- `V_CAN_BE_V4 = False` (the lead's answer A).

The reviewer checked that the loop equals distil_v3, that the data and index handling are right, that no held-out photo is touched, that the gates are equivalent, and that `decide` matches the lead's rule. Selftest after the changes: 19 of 19.
