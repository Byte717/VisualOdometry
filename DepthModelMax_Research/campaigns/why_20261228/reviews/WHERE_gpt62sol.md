# Next — 29 December
## Fix B: adopt if 8b passes
- Seeds 0–1, last weights and uncentred: raw .21037 → .19034 (−9.5%; ARKit .2298 → .2101, Hypersim .1909 → .1706).
  Shape .10642 → .10738 (+0.9%), given-camera raw .19518 → .19108. Size .1455 → .1372, but seed 0 worsens by .004.
- The raw gains are .0111 and .0289. Seed 2 needs raw ≤ about .2134 plus the other guards: both split means better,
  pooled shape and given-camera raw within +2%, and |margin shift| < .02 in each seed. Seed 2 and the margin result
  are absent here. The training focal mean (+.049 → −.002) supports the bias explanation; it cannot certify the gate.
- `gate_still.py:decide` implements the registered means. `margin_change` can hide cancellation across photos/scenes;
  every-third sampling can alias ordered frames, and `train.py:predictor` shrinks a 3px border on images wider than 640.
  Reproduce the registered test; also report split/scene signed shifts and median/p90 absolute shifts at model-input width,
  using common interior masks and a reflected-border control. Report seed deltas and room/scene intervals; Hypersim has five scenes.
- `saved_scores` checks completion only. Check last-weight configs, seeds, pool hash, paired IDs/masks and code diff.
  `data.py:Stream.__call__` pairs photo and geometry draws; still views keep flips, jitter and blur. Blur uses the global RNG
  (different architectures advance it differently), and `train.py:main` does not restore RNG state on resume.
- DIODE seeds 0–1: raw .279 → .314 (.298 → .333 scene-weighted, three scenes), size .335 → .393, shape .082 → .082.
  Removing ~+.05 focal bias may remove compensation for the narrow lens (earlier focal error ≈ −.35 log). The CSV
  size is unsigned, and `train.py:score` skips DIODE K because the calibration is doubtful. Verify signed size and focal
  by scene with validated intrinsics and consistent depth convention. NYU improves; iBims slips. All three are diagnostic.
- Keep centring separate (it hurts still seed 0’s raw); use last weights for decisions. Stage 6 remains level, not proven within 5%.

## Where the gap is
Shape .107 vs released ViT-S .065 is a .042 gap: ARKit ~.091/.074, Hypersim ~.124/.056 (about 80% of the gap).
Depth Pro is at .030 on Hypersim. Check release raster/token settings and masks; similar raw hides the shape gap.
1. **Data variety and label quality.** The copy on the same photos and steps also lands at .106. Moving to 30,879 photos
   (407 rooms + 113 scenes) took MoGe5 shape .118 → .109; the plain recipe’s raw gain was mostly ARKit size.
2. **Losses.** On all photos, MoGe terms took shape .121 → .109 with the same network. Most of that lever is already in;
   differences remain in supervision density, label-dependent terms and the separate normal head. Normal gradients were too strong on our points.
3. **Resolution.** Both train at ~1,200 tokens on VGA and use stride-2 MoGe losses; the upstream token range goes to 3,600.
4. **Steps.** 8k × 8 is only ~2 draws/photo on average. The queued 16k pair is the direct test.
5. **Encoder.** Released ViT-S shows this backbone can do better; released B/L and the old B raw screen justify a capacity probe.
6. **Decoder.** The copy spends 351 vs 89 GFLOP for nearly the same shape; edges were only ~⅓ of the small seed-0 copy gap.
7. **Augmentation.** Blur and still views move shape little. For size, rank camera/scene coverage and shortcuts first.
   Mean absolute per-photo log size is .161/.113 vs released S .206/.112. Pre-fix errors correlated .85 with the copy; given-K raw is .191.
   Frozen encoder/head probes and loss analysis show little leverage; decoder/resolution rank lower for size, steps are untested.

## Next 24–48 h after the current queue
**Move the paused study back now, before auto-resume.** Preserve all 47 jobs (~18 h); quarter data, eight blocks and grey
borders limit transfer. Rebase loop/JEPA later; defer focal/ray branches, decoder rewrites and size/normal-loss screens.
- ≤1 h GPU for the gate audit. Add diagnostics to `gate_still.py:margin_change`, validate configs/finite scores in
  `saved_scores`, and deduplicate `follow_up` on retry. Keep 8b’s thresholds: use `--still 0.5` on pass; otherwise omit it.
- Apply 7b to the queued 16k seeds 0/1: ≥8% shape gain on both sets with mean raw no worse vs matched 8k.
  On pass, fresh 16k `detail12_moge5_blur` seed 2 and `moge_s_blur` seeds 0–2 (both readouts), ~15 h; else keep 8k.
- Then run these 8k screens in order via `remote.train_more`, each seeds 0/1, batch 8 (6/2), micro 2, same blur/still recipe.
  In `train.py:main` and `variants_twelve.py:Soft.loss`/`soften`, key blur by seed/step/batch slot; replay the S control.
  - `s1200_full`: `detail12_moge5_blur`, all photos (2 h).
  - `s1200_wide`, `s1200_narrow`: `data.py:Stream.__init__`/`manifest`, fixed 12k ARKit + 3.3k Hypersim each;
    all groups vs ~half, match focal bins within source (4.5 h for both).
  - `s1800_full`: `candidates.py:DetailDepth.forward`, 1,800-token grid, same raster and losses (4–5 h).
  - `b1200_full`: `candidates.py:_Prefix` and `DetailDepth` constructors/reshapes, width 768, 12 heads, same taps/grid;
    load the local ViT-B pretrain strictly in `train.py:main` (6–8 h).
- Preregister ≥8% shape gain on both sets and mean raw no worse. Compare wide/narrow for variety, full/wide for count,
  token/B against full S. Profile VRAM first; defer arms above 16 GB or their time cap. B is diagnostic.
- Spend ≤5 h on seed 2 and control for the largest passing shape gain (≤41 h total); reapply both thresholds across three pairs.
  Keep the compact baseline unless tokens win below 35.1 M / 351 GFLOP; schedule equal-token copy parity next at the chosen length.
  For parity vs the copy’s lower readout per seed: upper paired 95% room/scene bound <+.011 (match), <0 (beat), each seed <+.011.
  Show fixed readouts too. Require three seed pairs for raw/size claims; open confirmation once as a veto on a qualifying verdict.

## Ask the owner
Approve 30k calibrated real + 10k sharp rendered frames (≥200 new rooms, ≥50 new scenes, close-ups and wide/narrow lenses).
Cap at ~40 GB and 6–12 local GPU h for matched 16k triplets. Target −.009 shape (prior pool gain) and −.01 log-size. No paid compute.
