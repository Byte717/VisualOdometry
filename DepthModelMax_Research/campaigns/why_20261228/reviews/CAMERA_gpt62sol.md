# Checkpoint 5 decision

**Yes: run blur first.** It tests the observed shortcut without changing the model or inference cost. It leaves the grey-border cue and the zoom resize in place.
- In `data.py`, before `augment`, independently select 50% of training RGBs and draw `s ~ Uniform(.4, 1)`; shrink to `(round(s*W), round(s*H))` with `INTER_AREA`, then restore with `INTER_LINEAR`. Leave depth, K, masks and loss alone.
- Use a separate deterministic RNG keyed by seed, step and batch slot. Control: the unblurred 05:10 winner (`detail12_all` or `detail12_moge5_all`), paired at 8k with identical initialization, frames, zooms and other draws.
- Adopt only if both seeds keep mean clean RGB-only dev raw AbsRel within 1% relative of control, neither source worsens >2%, and Test C's .6 blur gives mean per-image |Δ log(fx/W)| <.03 on both sources.
- Also require no increase in log-focal MAE or paired crop-response MAE on held-out, pad-free 1.5×/1.65× dev crops. Match bandwidth between full and cropped views, use a different resampler from training, and compute the ideal response from the actual crop K. Report given-K raw for diagnosis; NYU/DIODE never choose.
- **Cheaper:** replay the saved Detail12 field using a fixed training-median log(fx/W) instead of the guess; `candidates.py` adds that scalar to log depth. Score clean and tele dev on the same metrics. A copy-like .9 prior would still miss DIODE's 1.29 by −.36 log.
- **Stronger next if tele still fails:** train with pad-free crops spanning longer focal lengths, resampling each ROI through an independently sampled intermediate resolution below the smallest ROI, then back to VGA. Transform K with the crop/resize and keep depth values; compare against blur-only with a disjoint focal band on dev. Crops cannot supply wider rays; grey padding gives no evidence of wide-lens transfer.

## Serial queue from 07:10 (minutes are estimates)
1. **07:10, ~10 min:** finish the all-pool copy fit and score both readouts on dev; pin the lower-raw readout and run the frozen-field and crop checks. Move `rel` out of this queue: its near-range scale hypothesis can wait.
2. **~07:20, 32/65 min:** 8k blur seed 0 on the 05:10 winner (plain/MoGe5). Score against the existing seed-0 control before spending on replication.
3. **32/65 min:** run our unblurred seed 1. If blur passed seed 0, add its paired seed 1 (**+32/65 min**); keep blur only if it passes again.
4. **118 min per seed + ~5–10 min fit/rescore each:** if blur is kept, run `moge_s_all` with identical blur at seeds 0 and 1; otherwise run the queued unblurred copy seed 1. Compare equal pools, augmentation and steps at each seed.
5. **64/130 min:** one fresh 16k seed-0 pilot with a 16k schedule if 8k screens as a match (mean dev raw gap <+.011) or the gain replicates (≥5% mean raw with both splits better, or ≥8% shape on both with mean raw no worse); otherwise pilot plain only if within 5% of copy raw. Defer 24k.
6. **236 min + fit:** match the pilot's 16k budget and augmentation on the copy if the pilot improves mean raw ≥5% with both splits better or screens as a match to the 8k copy. That mixed-budget check only authorizes the run. If matched 16k seed 0 qualifies, repeat both at seed 1 (**300/366 min + fit**).
7. **~15 min:** before full-scale training, freeze recipe, budget and readout on dev. Require both seeds' scene-paired 95% upper raw-gap bounds <+.011 to match or <0 to beat; the untouched ARKit/Hypersim confirmation split can veto at the same gap thresholds, with no fallback after a veto.

**Earlier conclusions:** Keep the all-photo decision and the matched-dev shape evidence; the NYU given-K gap identifies focal-scale transfer as a bottleneck and earns no RGB-only parity claim.
