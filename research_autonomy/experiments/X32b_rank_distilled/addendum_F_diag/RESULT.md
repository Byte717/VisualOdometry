# X32b addendum result: v4 = variant (ii), small tensors only

**Decision (the lead's rule, frozen at f51c811 before any number):** v4 = **(ii)**. The full model trained 50 steps with only its norms, biases and LayerScales at 3e-5 ends with an F probe of **0.000021**, against the limit 1e-3. (i) failed before it, so (ii) is the first variant that passes. (iii) also passes; (i) and (iv) fail.

Run: Slurm 2110932, ilab3, RTX 4500 Ada, 2:44 elapsed (cap 3 min), exit 0. The job's `sha256sum -c` of the frozen code passed (diag.py 7d507003…, X32b's x32b.py 06a95678…). G1b 0.0. No held-out photo was loaded: 48 pool photos for the 50 order items, plus the 20 probe photos.

## Results (F = the full model as student; 50 steps of X32b's order and schedule; probe = v3 loss in fp32 on the 20 probe photos)

| variant | trains | F probe after 50 steps | ≤ 1e-3 | residual √Σ‖BA‖²_F | small tensors moved (relative) | peak GiB |
|---|---|---|---|---|---|---|
| v3 (X32b, reference) | residual 3e-4, small 3e-5 | 0.019107 | fails | 2.96 | not recorded | |
| **(i)** residual only | residual 3e-4 | **0.025455** | **fails** | 2.74 | 0 (frozen, unchanged) | 10.06 |
| **(ii)** small tensors only | small 3e-5 | **0.000021** | **passes** | 0 (frozen, B = 0) | 0.0069 % | 9.31 |
| **(iii)** residual at 3e-5 | residual 3e-5, small 3e-5 | **0.000770** | **passes** | 0.28 | 0.0070 % | 10.40 |
| **(iv)** Adam ε 1e-4 | residual 3e-4, small 3e-5 | **0.015577** | **fails** | 0.70 | 0.0025 % | 10.40 |
| (v1), (v) fp32 of (ii) | | not run (time) | | | | |

- Each variant ran 50 steps, with no skipped or non-finite step. The frozen groups were bit-unchanged in every variant, and the original weights were unchanged after each.
- **Step 1, the same start in every variant:**
  - bf16 training loss 2.34e-5 (fp32: exactly 0, by G1b);
  - gradient RMS before clipping: B 8.9e-6, small tensors 2.6e-5;
  - total norm 0.016–0.028.
- **(v1) and (v) did not run.** The variants took 22–24 s each, not the projected 17 s, and loading took 57 s, not 47 s. At 160 s of the 168-s hard stop, (v1) needed 15 s and (v) 57 s. The bf16-noise hypothesis therefore has no fp32 test here. (v) could not be v4 in any case (the lead's answer A).

## Recount (blind)

A separate agent wrote its own code (`recount/recount.py`, output `recount/recount.out.txt`). It read only RULES.md and diag.jsonl, and none of diag.py's output. It found:
- **(i)** 0.0254546 fails; **(ii)** 2.10666e-05 passes; **(iii)** 0.000770085 passes; **(iv)** 0.0155774 fails. All four agree with the stored gate values.
- **Settings:** all match RULES §2. Each ran 50 steps, with none skipped and none non-finite.
- **Frozen groups unchanged:** (i) froze 240 small tensors; (ii) froze 192 A and B tensors, and its residual norm stayed 0.
- **Best of (i)–(iv):** (ii). (v), which is (ii) in fp32, was not run, for time.
- **(v1):** diag.jsonl has no line when (v1) is skipped, so the recount could not see it. Only run.out.txt records "variant (v1): not run (time)".
- **Decision: v4 = (ii)**, the first variant that passes. (i) ran and failed before it, so the result is not NOT DECIDED. It agrees with diag.py's decision.

## Reading (pre-stated in RULES §4; observed, one seed, 50 steps)
- **The harm comes from the residual at 3e-4.**
  - Residual only, (i), fails at 0.0255, at least as badly as v3.
  - The small tensors alone, (ii), move the model by 0.000021, about a 0.5 % RMS log error. That is at the level of the bf16 floor X34 measured (4e-5).
- **A 10× smaller residual rate is just enough:** (iii) is at 0.00077, 77 % of the limit.
- **Damping Adam's normalisation is not enough:** (iv), ε = 1e-4, cut the residual by 4× (0.70 against 2.96), but the probe stayed at 0.0156.
- **The ε estimate made before the run held:** F's step-1 B gradient RMS was 8.9e-6, against "about 1e-5 or less". The probe is very sensitive to the residual's size, though: 0.28 gives 0.00077, and 0.70 gives 0.0156.
- **(i) against v3:** residual only gave a higher probe than v3 with both groups (0.0255 against 0.0191), with a slightly smaller residual. Two single runs; no claim.
- **The bf16-noise reading is consistent but untested.**
  - At a perfect start the only training signal is the bf16 discrepancy: loss 2.34e-5 in bf16, against exactly 0 in fp32.
  - The fp32 check that would show the harm vanishing did not run.

## What v4 = (ii) means for X32c (stated for the lead; not a result)
- **v4 trains 368,640 numbers per model:** the 10 small tensors of each block, 15,360 per block, about 0.12 % of the backbone. The residual stays at B = 0 and is inert.
- **Faithful reading of "the rank family with v4":** X32c has no residual. Its 12.19 M parameters go back to rank, at X32b's size (−25.0 % of the encoder module). The arms are then X32's allocation rules on a matrix budget of P* − non-matrix parameters.
- **Expectation, not a claim:** with so few trainable numbers, the arms may recover little. X32 left uniform rank at 6.7× the full model's error. If so, X32c's frozen floor marks it UNINFORMATIVE again. That is the gate working, not a failure of the code.
