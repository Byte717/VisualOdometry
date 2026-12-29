# Checkpoint 6 — next runs

**Verdict: level on raw depth, no match yet.** At 22.9 M / 89 GFLOP, ours is −0.0006 raw vs the 35.1 M / 351 GFLOP fitted bar, but the upper bound is +0.012; shape is 3% worse, mostly at discontinuities.

## Serial queue and claim
1. Finish `detail12_moge5_blur_all` seed 0 and apply the camera gate below. Move the queued plain `detail12_metric_all` behind the seed work.
2. Run `detail12_moge5_all` seed 1 (~74 min). If blur passed seed 0, run `detail12_moge5_blur_all` seed 1 (~75 min) against that control; keep blur only if it passes again.
3. If blur stays, run `moge_s_blur_all` seed 0 then seed 1 (~125 min each, same `Soft` recipe). Otherwise reuse `moge_s_all` seed 0 and run its seed 1 (~120 min).
4. After each new copy run, fit/rescore (~5–10 min): take the lower clean dev raw of its own and fitted RGB-only readouts. Match photos, batch stream, augmentation recipe and 8k schedule by seed; freeze readout choices on dev.
5. Score unknown-camera raw AbsRel (equal ARKit/Hypersim weight), plus shape and size by source. Bootstrap paired ARKit rooms and Hypersim scenes within source; report each seed separately. Both dev 95% upper bounds must be <+.011 to match or <0 to beat.
   The existing clean seed 0 misses the match bound, so clean seed 1 can establish stability but cannot turn that pair into a match. Keep the registered raw verdict separate from the shape gap.
6. After the seeds, finish the camera branch, then screen edges. If no 8k pair qualifies, take the lowest two-seed mean dev raw among retained recipes with both point gaps <+.011 for one fresh 16k seed-0 pilot (~150–160 min).
   Run the copy at matched 16k (~240–250 min + fit) only if the pilot cuts raw ≥5% vs its 8k self with both sources better, or its point gap to the 8k bar is <+.011. Only the matched pair counts; repeat both at seed 1 if matched seed 0 clears the bound.
7. On dev, choose the strongest qualifying verdict, then lowest two-seed mean raw. Freeze recipe, budget and readouts before opening confirmation; a point gap at or above the claimed bound in either seed vetoes it. No retuning or runner-up after a veto. Advance to full-scale only on a surviving verdict.

## Close the edge gap after the seeds
Use the retained MoGe5 recipe as control at 8k, same seed, data and augmentation. Keep the same C6 edge/flat masks: gaps are .015 ARKit and .025 Hypersim at edges, vs .003/.002 on flats.
1. **Loss first (~75–80 min/seed, 22.9 M):** in `Detail12Moge5.parts`, add 0.5× a full-resolution one-pixel log-depth gradient residual. Use `c._robust` on horizontal/vertical differences of `field − log(depth)`.
   Average over valid endpoint pairs with `|Δ log(depth)| ≥ log(1.1)`, per rendered image and then across images with such pairs (zero if none). Keep the existing stride-2 3D edge term and leave soft LiDAR supervision alone.
2. **If that misses, free the convex head (~75–80 min/seed, +528 weights):** from `DetailDepth.head`’s 32-channel features, add a zero-initialized 1×1 32→16 projection; pixel-shuffle ×4 and add to the convex log-depth map before `_canonical`.
   This lets subpixels exceed the coarse 3×3 range while `_field` still gives the scene head control of mean log-depth. Keep the retained recipe’s loss; do not stack the two changes.
Promote only if edge error drops ≥.0075 ARKit and ≥.0125 Hypersim, shape improves on both, neither flat error rises >2%, and mean clean raw does not rise (neither source >2% worse).
Repeat a passing screen at seed 1 against its paired control; require the same gate again, then apply the copy verdict rules. These are edge-screen thresholds; the registered 8% shape-gain bar still applies to that claim.

## Camera
**Blur gate:** against same-seed `detail12_moge5_all`, clean dev raw and shape each ≤2% worse, unseen Gaussian blur moves predicted log size by <.03 (two-source mean), and Gaussian-blurred raw is lower.
**Pass:** use the paired blur queue above. Also check focal error and response to pad-free 1.5×/1.65× dev crops with bandwidth matched; use transformed K only to score and given-K runs only to diagnose.
**Fail:** keep the clean seed comparison. Run the queued `detail12_metric_all` (~32 min) vs plain `detail12_all` under the same three gates. If it passes, repeat the single `_log_z → field` change on clean MoGe5 (~74 min/seed).
   Gate that port against clean MoGe5; keep it only if both seeds pass, and reuse the clean copy pair for verdicts. This tests direct metric depth without letting a focal error resize the prediction.
**Skip point prediction and focal recovery this round.** Our training-only unprojection uses labelled K; unprojecting with guessed K at inference just gives the solver that guess back. The copy’s learned points still miss DIODE’s longer focal lengths.
All verdict scores are RGB-only, with no ground-truth depth, scale or K at inference. NYU, iBims and DIODE are diagnostics only.

**Biggest weakness:** ARKit/Hypersim confirmation holds out rooms and buildings, so it cannot establish robustness to a new camera distribution.
