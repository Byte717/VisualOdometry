# Review of B–E

**B’s proposed zoom leaks the label.** Below 1×, the width and height of the flat rectangle in
`data.py` reveal the rounded resize factors; its position also reveals the padding offset.
Colour jitter leaves the rectangle flat. At fixed-focal Hypersim, the rectangle plus the source
prior gives essentially exact `fx`; on ARKit a camera prior gets you much of the way. Masking
padded depth does nothing to hide RGB from the camera head. Above 1× the border disappears, but
resampling, blur and crop composition can still reveal zoom. The existing baseline leaks too.

## B — Test focal diversity, not the padding recipe
- Keep the original `detail_depth` as a reference. Compare **clean narrow vs clean wide** focal
  distributions with matched scenes, source mix, output pipeline, offsets and colour jitter.
  Keep original vs clean narrow as a separate recipe comparison. Sample *final* `fx/W` in
  overlapping bins within each source where possible; report actual support, especially at short focal.
- Use wider native captures with calibrated, aligned depth and crop fully inside their support
  (a VGA crop can only raise effective focal). For short focals beyond that support, use real
  wider lenses or re-render the same Hypersim rooms and poses at varied intrinsics. Render or
  sample directly onto a common output grid with consistent antialiasing; randomize any extra
  blur/resampling independently of focal. Keep an identical scene/source mix in the narrow arm.
- Transform K with the actual pixel-centre mapping: resize adds `(s-1)/2` to the scaled centre,
  then subtract crop origin; mirror with `W-1-cx` (`candidates.py` uses `(W-1)/2`). Match depth
  and validity sampling to the RGB geometry; don't scale planar Z for a focal-only change.
  Check off-centre crops against the head's ±0.4W centre bound, which 2× crops can exceed.

## Focal test — Make shortcuts fail by design
- Primary test: held-out rooms and calibrated real cameras, paired native captures at the same
  optical centre and orientation across focals, plus held-out native renders at crossed scene ×
  pose × focal settings. Keep final dimensions and processing common, with no padding, metadata
  or visible lens-specific borders. Cross device/pipeline with focal where possible; hold out
  devices and report real and rendered results separately. Verify pose/K and depth alignment.
- Include fixed-focal pairs with changed distance/framing and matched-framing pairs with changed
  focal and camera distance (match a reference plane; retain other depths). These probe whether
  the head simply reads apparent object size. Cross focal with nuisance blur/resampling, and test
  whether source-only, border-only or low-level resampling probes can predict the labels.
- Keep the centred crop test as an equivariance diagnostic: a same-centre focal change really is
  a crop in an ideal pinhole image, so a good crop ratio alone cannot identify the cue. Use paired
  log-ratio error, absolute focal error by bin/source, bias and tail errors; compare with constant
  and per-source priors. Single-image focal is ambiguous in some scenes; this design tests
  specific shortcuts and generalization, not a guarantee that every image determines focal.
- NYU's 519 px is below the listed native training focals, but within augmented support.
  Treat it as a native camera/domain transfer test, not evidence of focal extrapolation.

## C — Isolate the dedicated branch
- Compare C with B on the same clean batches and camera losses. Replace B's focal outputs only;
  keep canonical depth/scale, centre prediction and supervision fixed. Specify branch input,
  pretrained weights, gradient routes and how FoV becomes `fx,fy` in the output frame. Add a
  shared-encoder head control and compare at similar parameter or compute cost: a second ViT,
  changed feature resolution or changed supervision could explain any gain. Put both pretrained
  encoders in the encoder learning-rate group (the current grouping recognizes only `self.encoder`).
- Report raw metric AbsRel both with estimated K (primary) and with true K, alongside focal error,
  without per-image depth alignment. In `candidates.py`, predicted log focal adds to the free
  scene scale; they can cancel in metric depth. True-K evaluation probes the canonical field
  and need not improve AbsRel. Only `fx` enters DetailDepth's depth conversion.

## D/E — Separate recurrence from extra computation
- Put D, E and the 8-block reference on the same augmentation. In D, replay raw tokens through
  shared blocks 5–8; preserve taps 2/4/6 and use the gated output as the final tap and for pooling.
  Check exact step-zero outputs and gradients with stochastic layers controlled: at `g=0` the
  replay path gets no gradient through its output, but the gate can learn. Track the gate and
  compare trained D with replay disabled at inference; the language-model analogy is weak evidence.
- E is a 12-block untied, pretrained control: explicitly instantiate/load all 12 (the current
  loader drops blocks 9–12 and the default forward exits at 8). Use taps 2/4/6/12 to match D's
  decoder interface. D vs E compares tied/gated replay with extra pretrained weights, not tying
  alone; add an untied copy of blocks 5–8 with the same gate if making a weight-sharing claim.
- Pair seeds and frame/augmentation draws across arms. Report learning curves through 8k, scene-
  level uncertainty and per-set metrics; the one-seed 2k ranking is provisional. Report parameters,
  MPS peak memory, training time and inference latency; equal steps are not an equal-time budget.
