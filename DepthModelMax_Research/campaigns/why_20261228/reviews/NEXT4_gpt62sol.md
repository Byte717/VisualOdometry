# Checkpoint 4 decision

**Keep the remaining queue in order.** Use all photos: ARKit drove the raw gain and Hypersim's 1.9% regression is inside the 2% limit.
Finish running `detail12_moge5_all`; keep `moge_s_all` → `reference_fit_all` → `detail12_moge5_rel_all` → copy seed 1 + rescore.
The .2106 vs .2172 comparison uses the old-pool copy and earns no match claim. Adopt `rel` only if it beats matched `moge5` by ≥.003 dev raw,
shifts signed log-size bias ≥.05 toward zero on ARKit views under 1 m, and worsens neither farther ARKit nor Hypersim raw by >2%.
Leave split loss, no-padding, and the unconditional 16k run dropped. Retire the old size constant: its 360 rooms are now training rooms.

## After 10:30 — one RTX 4080, serial; times are estimates
1. **5 min — choose on dev.** Rank the eligible 22.9M Detail12 recipes by mean unknown-camera raw AbsRel across ARKit and Hypersim; tie goes to the simpler loss.
   Compare against the 35.1M copy's lower-raw dev readout on equal photos and steps. Report both splits' raw/shape/size, ARKit near/far, and
   scene-paired 95% intervals. Use RGB-only predictions throughout (no labelled camera, depth, or scale at inference).
2. **32 min plain / 65 min MoGe5 or rel — repeat the winner at 8k, seed 1.** If MoGe5 wins, also repeat plain (+32 min);
   if rel wins, repeat MoGe5 (+65 min). This tests whether the loss gain and the comparison with the queued copy seed 1 replicate.
3. **~8 min, if proceeding to 16k — time larger microbatches.** On the selected recipe and copy, compare micro 2 vs 4/8 at fixed batch 8 (6:2).
   Measure end-to-end step time and peak memory; use a faster setting only if loss and gradient weighting are equivalent.
4. **64 min plain / 130 min MoGe5 or rel — one fresh 16k seed-0 pilot.** Run the winner if 8k screens as a match or its gain over its
   control replicates (≥5% raw with both splits better, or ≥8% shape on both with mean raw no worse). Otherwise pilot plain only if its
   8k raw is no more than 5% above the copy's; if neither gate opens, stop. This tests whether extra training is the better investment.
   At 8k, expected draws per photo fell from 7.2→2.0 ARKit and 6.7→2.4 Hypersim; 16k doubles exposure and still falls short of the old rates.
   Keep the pool, batch mix and augmentations fixed. Start from fresh DINOv2-S with a new run name and a cosine schedule planned for 16k.
5. **238 min — 16k copy seed 0 + rescore** only if the pilot cuts mean raw ≥5% vs its own 8k run with both splits better, or screens
   as a match vs the 8k copy. This settles parity at equal budget; the mixed-budget comparison is only a spending gate.
   If equal-budget seed 0 screens as a match, repeat both at seed 1 (**302 min plain / 368 min MoGe5 or rel**, including copy rescore).
6. **~15 min — confirmation veto, only after freezing a dev verdict.** Require both seeds at the same budget to support the verdict:
   the paired raw difference (ours minus copy) must have a 95% upper bound <0 to beat or <+.011 to match.
   Choose the supported recipe and budget on dev; freeze them, the readouts and scoring before opening the 40 ARKit rooms and 20 Hypersim scenes.
   Veto if confirmation disagrees with the frozen verdict (raw gap ≥0 for a beat or ≥+.011 for a match); do not pick a fallback after a veto.
   Recommend full-scale training only for a dev-qualified recipe that survives confirmation.

**Biggest risk:** The copy gains more from the enlarged pool and longer training, erasing Detail12's apparent lead over the old-pool copy.
