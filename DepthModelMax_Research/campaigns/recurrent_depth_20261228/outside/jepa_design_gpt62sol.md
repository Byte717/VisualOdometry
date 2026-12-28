# JEPA experiments — brief §§2A and 2D

## 2A · Masked latent prediction as encoder adaptation

**Test local adaptation of DINOv2-S.** The 6,649 ARKit and 2,400 Hypersim training frames contain correlated views of
relatively few scenes. They can test whether masked prediction improves transfer to depth on held-out scenes.
They cannot establish a competitive representation trained from scratch, a faithful video-scale V-JEPA 2.1
replication, or a foundation-model scaling trend. A frozen-encoder predictor is a useful smoke test, but cannot improve the encoder.

- Start after the queued runs. Reuse `detail_depth`'s first eight ViT-S/14 blocks (384 channels), pretrained weights,
  and unchanged downstream decoder and loss. Keep the 640×480 input stream, scene/visit splits, augmentation, batch
  of 8 (6 ARKit / 2 Hypersim), and depth evaluation masks. Use only training RGB in the JEPA branch.
- Start the JEPA branch at 18×24 patches (252×336 pixels); keep the regular depth pass at 30×40 patches.
  Resize first, then sample contiguous block masks covering ~60% of patches, independently of image content.
  Gather only visible patch embeddings with their original positions **before block 1**. Recompute any class token
  from that sequence; never pass in full-image CLS, pooled features, or `detail_depth`'s RGB skip.
- Copy the student into a stop-gradient, eval-mode EMA teacher that sees the full, same augmented image.
  Update it after each optimizer step with decay 0.996. Use a 2-block, width-128 predictor with positional
  queries for missing patches, attending to visible student tokens. Regress normalized 384-D teacher tokens
  patchwise with mean L1 at block 8. Check held-out loss against position-only prediction and monitor feature variance.
- If viable, test the V-JEPA 2.1 ideas separately: add visible-position prediction with separately averaged
  masked and visible losses (start 1:0.25), then add a block-4 target and predictor head with its own normalized
  loss. Report masked loss separately; visible-token copying or low latent variance can make the aggregate look good.

**Budget and controls.** On the 34 GB M5/MPS, the observed 8,000-step reference costs ~3 h (~1.35 s/step).
Use the estimated training FLOPs of that schedule as the per-arm ceiling; the timing is only a reference.
When runs are authorized, measure warmed-up throughput and peak memory first. Count teacher forward, student
forward/backward, predictor and depth head, including the extra masked pass in joint training; log EMA/update
overhead and synchronized wall time too (no assumption that equal FLOPs imply equal MPS time).

- Pilot ~1,000 JEPA updates. Transfer only the online encoder into a fresh depth model with a fresh optimizer.
  Compare DINO→depth and DINO→JEPA→depth first at identical depth updates, then at identical **total** FLOPs:
  give the supervised-only DINO→depth arm extra labelled updates from the same stream to spend the JEPA cost.
- Also compare DINO→joint depth + JEPA within the same FLOP ceiling. Keep the unmasked supervised pass separate;
  start with a fixed latent-loss weight set on training batches to keep encoder gradients below the depth gradients.
  Report a random-init supervised run at the same ceiling as the literal “from scratch” reference, separately
  from the primary DINO-init comparisons. It does not test whether scratch JEPA scales with more data.
- Keep AdamW, encoder/head LRs (1e-5 / 2e-4 for DINO arms), warmup 200 and cosine to 0.1 for depth, with the
  horizon set by each allocated run length. Report actual FLOPs, steps and labelled exposures, and plot curves
  against steps and FLOPs. Keep the deployed depth model identical across DINO arms; log training-only parameters.
- Use paired per-visit/scene comparisons on ARKit and Hypersim separately: raw AbsRel (estimated K first),
  scale-aligned AbsRel, and absolute log-scale error. Repeat a promising gain across seeds before escalation.
  Lower latent loss alone or a gain only versus the shorter supervised run does not justify escalation.

## 2D · Can same-view latent residuals correct geometry?

For homogeneous pixel $p=(u,v,1)^\top$, $P=ZK^{-1}p$ gives $\pi(KP)=(u,v)$ for every $Z>0$.
Same-camera reprojection has zero depth derivative, even for independent moves along each ray. An unknown scene's
appearance can be assigned along those rays to make different shapes render the same image. In particular
$P\mapsto aP$ preserves the image and every deterministic image latent, even with exact intrinsics.
Perspective, occlusions, texture and semantics can still support *learned* shape or size priors: geometry can
change how a predictor aggregates visible evidence, and a latent residual can rank plausibility under those priors.
There is no reason from projection alone for that residual to point toward the true shape or metric scale.

**Cheap falsification before any recurrent model.** Freeze the reference depth model and the DINOv2-S prefix.
Use a few fixed block masks per frame on the small grid; cache masked block-8 context and unmasked target latents.
Fit only a small cross-attention predictor on a train subset: target positions query visible features with ray
and candidate $P$ in the keys/values. Fit an equal-size RGB+position+ray predictor with the depth channels blank.
Start with oracle depth on valid visible patches as a best-case diagnostic; refit on frozen predictions for the practical test.

- Within each held-out frame fix RGB, K, tokens, mask, and evaluated positions. Sweep graded, smooth mean-zero
  log-depth distortions, moment-matched wrong shapes (e.g. shuffled between scenes), and pure global multipliers
  (e.g. 0.5–2×); also move real predictions toward and away from truth in centered log depth. Use a common
  support per comparison; never let geometry select which target patches count. Report oracle vs corrupted
  score gaps and within-frame rankings vs actual shape error; compare scale sweeps to actual log-scale error separately.
- **Leak controls:** resize before masking; re-encode each masked input, never slice full-image contextual tokens.
  No full-image CLS/skip, target RGB/features, or hidden-region depths in predictor inputs. Predicted conditioning
  depth must come from masked RGB too, including its RGB skip and global head. Hold K fixed within sweeps;
  use unaugmented frames to avoid `data.py`'s zoom borders. Do not feed LiDAR validity to the predictor; match
  support across hypotheses and check on dense Hypersim. Split by scene/visit before caching. Replace withheld
  pixels and verify all conditioning inputs are invariant; repeat with local-only target features to check that
  globally contextualized teacher targets are not being predicted chiefly from their visible-context component.
- Rank sensitivity is insufficient. From actual predictions take one pre-sized, clipped descent step on the latent
  loss over visible log depths (center the update on that support; freeze scale and predictor); compare depth error, with no
  update and matched random directions as controls. Fix step size on train-side validation; truth is for scoring only.
  Require paired scene-level ranking gains over the ray-only/shuffled controls and depth improvement after the
  step. If these fail, drop this refinement. If they pass, benchmark against a same-cost refiner with the same RGB access.

**Redesign: calibrated second view at training time only.** Join existing ARKit poses by frame ID (the current
batch in `base.py`/`data.py` has no pose). Use overlapping pairs with measurable translation, aligned RGB/K,
and verified pose convention. Predict $Z_a$ from RGB A alone; from A project to B via
$p_b=\pi(K_b(R_{ba}(Z_a K_a^{-1}p_a)+t_{ba}))$. Match frozen local features via differentiable sampling
in B (or predict B latents from A features); stop feature gradients, retain sampling gradients to $Z_a$.
Use verified intrinsics after resizing, robust visibility/occlusion filtering and coverage checks so depth cannot
win by projecting out of frame. With nonzero transverse translation in metres, scaling depth changes parallax;
pure rotation or negligible parallax does not constrain it. Check zero/shuffled translation and compare against
the same-pair photometric warp and compute-matched supervised training. The earlier one-seed photometric result
motivates this control, not a JEPA claim. Discard B and poses at inference; evaluate monocular `predict(image, K=None)`.
