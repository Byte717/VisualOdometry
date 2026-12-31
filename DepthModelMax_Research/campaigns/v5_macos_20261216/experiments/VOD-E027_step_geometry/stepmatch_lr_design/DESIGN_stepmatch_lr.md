# Step-matched learning rates for closed-form tied factors

Design only. Keep Amendment 30's **`4e-6` unconfirmed** tied-factor rate for E030 if it is registered and run. Keep the frozen HYB221 read as the control. A per-matrix schedule needs its own review and comparison; it is not the registered E030 choice.

## Why use the matrix rather than the factor norm?

For a logical weight matrix \(m\), the adapter adds \(B_m A_m\) to the frozen weight. Write \(A_0\) and \(B_0\) for the actual factors at `u0000`, \(X\) for the matrix input, and \(C_m = \mathbb E[XX^\top]\) for the **uncentered** input second moment. A small update changes the output by approximately

\[
\Delta y = (\Delta B\,A_0 + B_0\,\Delta A)X .
\]

Under the approximation from [`amp.py`](../amp.py)—independent, zero-mean element steps with RMS equal to the learning rate—the expected squared change is \(\eta_B^2 Q_B + \eta_A^2 Q_A\), where:

- \(Q_B = d_{\text{out}}\,\mathrm{Tr}(A_0 C_m A_0^\top)\), the response when the optimizer changes **B**.
- \(Q_A = \|B_0\|_F^2\,\mathrm{Tr}(C_m)\), the response when it changes **A**.
- \(F_m = d_{\text{out}} r\,\mathrm{Tr}(C_m)/(3 d_{\text{in}})\), the response coefficient for a fresh adapter of the same shape and rank \(r\), with zero `B` and uniformly initialized `A` on \([-1/\sqrt{d_{\text{in}}},1/\sqrt{d_{\text{in}}}]\).

Compute \(R_m=(Q_A+Q_B)/F_m\), then use **`lr_m = lr / sqrt(R_m)`** as the common base rate for both tied factors. Here `lr` is the base rate for the matched fresh adapter. If the adapter applies an extra scale to the product, include its square in each response; it cancels in the ratio only when the fresh and tied products use the same scale.

Changing A and B at different rates can allocate a predeclared share of the output-step budget to each: for shares \(s_A+s_B=1\), the two multipliers are \(\sqrt{s_A F_m/Q_A}\) and \(\sqrt{s_B F_m/Q_B}\). The zero-\(Q\) side needs an explicit policy (for instance, retain the ordinary fresh-adapter rate for zero-initialized B's A factor); it cannot be assigned a positive first-order output budget. Start with the common multiplier. Separate rates introduce a new choice and can change the balance between the factors even when the combined output step is matched.

## Build-time inputs and optimizer wiring

1. After constructing the tied student and before the first optimizer step, match its `u0000` factor pairs with the recorded training input second moment for the corresponding block and matrix. Check factor shapes, adapter rank, input coordinate system, and whether a block uses a projection or a width splice. Use float64 contractions. If an optimizer tensor is shared across applications, sum the corresponding response terms and fresh references over those applications in the same weighting before forming its ratio; put the parameter in exactly one optimizer group.
2. Keep the train-only statistics and initial factors immutable. Record their hashes, per-matrix dimensions, rank, trace, both response terms, fresh reference, ratio and multiplier. Missing or incompatible moments, nonfinite contractions and nonpositive fresh references need a declared refusal or fallback. Do not use moments from a different coordinate system or silently substitute a multiplier for an unsupported matrix. The untied teacher's moments are a proxy for the student's inputs; record that approximation, especially for width-spliced matrices.
3. Build stable AdamW groups in named-parameter order. Give the two factors of each tied matrix their matched group base rate while preserving the existing decay policy, betas and epsilon. Leave fresh adapters and trainable vectors on their declared rates. Apply the existing warm-up multiplier to **each group's base rate** at optimizer-update time, after gradient accumulation. The E031 recipe used a warm-up of `50` updates. Use stable group IDs and checkpoint the group map, base rates, schedule step, and optimizer state; resume must reconstruct the same mapping and rates before restoring state.
4. Treat the ratios as a first-step proxy. Adam's normalized updates are not independent or isotropic; gradient clipping, weight decay, the omitted \(\Delta B\,\Delta A\) term, changing inputs, and changing factors can alter realized displacement. Log observed first steps and milestone displacement separately from predicted amplification.

## What E031 changes

The historical [`amp_out.txt`](../amp_out.txt) is a **train-side initialization diagnostic**. The tied b1 per-matrix \(\sqrt R\) ranged from `1.98` to `170.25` (median `7.02`); it had a different scope from the displacement calculation and included `fc2`. Across `qkv/proj/fc1` with b1's training moments, [`dwc_out.txt`](../dwc_out.txt) recorded `3.8037` for original tied b1 and `0.6758` for the width b2 run. E031's [`dwc.txt`](../../VOD-E031_logs/dwc.txt) recorded `0.9117` for `u0000→u0250` with the same matrix classes. The late mean training loss was below the early mean, so **H31c was supported**. This shows that a single reduced rate can correct aggregate displacement; it says nothing about matching every matrix.

The registered development result was different. On `dev_select` (104 frames, 26 groups; 1200 tokens; common mask; U raw AbsRel; family-mean paired log ratio in lp = `100 × ln(ratio)`; 10,000 group-bootstrap draws and one-sided 95% bounds), H31a was `−0.6432862401194607 [−3.239358860355989, +1.7065327388298645]` lp, inconclusive. H31b beat the old high-rate heal, but the smaller rate did not establish improvement over the frozen model. [Amendment 30](../../VOD-PREREG.md) therefore takes the **otherwise** branch; the aggregate result does not warrant substituting a per-matrix implementation or freezing the ties. See the [verdicts](../../VOD-E031_logs/h31_verdicts.json) and [paired U/K/Kc and U-oracle evidence](../../VOD-E031_analysis/comparisons.csv).

## Tests required before a separate registration

- Compare the contractions with explicit output changes on small synthetic matrices. Verify the A-only and B-only sensitivities, the fresh-reference limit, and behavior with axis permutations, zero or rank-deficient moments, and different ranks or adapter scales.
- Verify no parameter is assigned twice, including shared factors. Compare the synthetic group's update to a manual AdamW step and test warm-up start, boundary, and resumed continuity. Include a regression check that all no-option or ordinary fresh-adapter paths reproduce their existing schedules.
- Before training, prove the existing frozen student and both teacher controls reproduce the registered rows. Verify that parameter group metadata has no effect on the export and recount deployed parameters after merging.
- In a separate controlled comparison, compare the single reduced rate and the per-matrix rate on matched train data, seeds, budgets, and reads. Measure realized per-matrix steps and train loss, then test against the frozen model with the preregistered U/K/Kc and oracle protocol. Use the fresh independent cohort for any parity claim.
