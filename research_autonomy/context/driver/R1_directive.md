# Driver directive, round 1 (verbatim)

## 1. ASSESSMENT

**What I read.** I read the mission, both handoffs, the state files, evidence ledger, S12 report, `PREVIOUS_RESEARCH_REVIEW.md` and the first part of the PMCN and continuation reports. I recomputed nothing from raw records. The V6/V7 archive that review cites (`DepthModelMax_Research/archives/DepthModelMax_V6_V7_research_archive_20261218.tar.xz`) is not at that path on this Mac. Several numbers I rely on below are therefore reported but cannot be checked here.

**Supported by the project record**
- Per-image scale is the main term. The per-image oracle scalar takes composite AbsRel from .118 to .041 on exposed data.
- Known K gives only about −15% on the V6 ensemble, and about 75% of scale-error variance persists. Focal ambiguity is not the main cause.
- The most important old number is that 62–80% of scale-error variance lies **between views of the same scene**. Between scenes it is 19–28%, and between camera families 3–12%.
- Learned corrections mostly fitted the small family/camera term. Dataset identity was decodable at 0.98 from pooled tokens. That explains gains in-family and failure on held families.

**Not supported**
- *"Shared errors across models (about 0.84) mean a shared, fixable bias."* Good models that approximate the same posterior mean would also share errors, because each leaves the same residual `y − E[y|I]`. High correlation fits irreducible ambiguity equally well. The project has never separated the two cases.
- *"Regional oracle headroom is learnable."* It used ground truth from the same image.
- *"MoGe-2 is still the best baseline."* Project notes list MoGe-3, MetricAnything, Depth Pro 2 and MAGE, with MAGE reported at −24% vs MoGe-2. This needs measuring.

**First-principles view.** Write `e = log(predicted scale) − log(true scale) = family + scene + view + noise`.
- RGB cannot fix the part of `e` that the image does not determine.
- The view term is different. The scene's size is constant while the prediction moves, so other views of that scene carry evidence the single view's prediction missed.
- A target **centred within each scene** cannot be fitted by a dataset or camera offset that is constant within the scene, which is the shortcut that defeated earlier heads.
- Its label needs only an up-to-scale multi-view reconstruction. Ordinary video from many cameras could supply it without metric sensors.

This is a hypothesis. If the view term cannot be predicted from one RGB image, it is ambiguity and the idea dies.

**Prior overlap**
- V6 E0 audited consensus labels from frozen models. Coverage was 21%, the result was inconclusive, and the point estimates were unfavourable (+3.9% and +8.5%). I found no record of a model trained on scene-centred targets.
- Cross-view metric supervision is already classed as crowded (Depth Pro 2, Scale4D, StableDepth, EpiDistill). I make no novelty claim.

## 2. PROMPT: Round 1, "Is the scale error reducible, and where is the missing information?"

**Hypotheses**
- **H1:** most scale-error variance is view-level within a scene, including on families absent from MoGe-2's training table.
- **H2:** the view term is partly predictable from the single RGB image on held-out *families*.
- **H0 (rival):** the view term is posterior ambiguity. It averages out over views but cannot be predicted from one.

Write the protocol, splits, thresholds and analysis code, and commit them **before** scoring. The thresholds below are my engineering choices. Challenge them before scoring, not after.

### Block A: GPU baseline and frontier check (first; needed by B–D)
1. Reproduce MoGe-2 ViT-L in CUDA on already-exposed images. Compare per image with stored CPU/MPS results in the same regime (U, same tokens, raster and mask). Report median and maximum |ΔAbsRel|. Resolve any material mismatch before continuing.
2. Add the current RGB-only models whose weights are public and whose licence needs no new acceptance. Candidates are MoGe-3, FoundationGeo, MetricAnything, UniDepthV2, Depth Pro/Pro 2 and MAGE. Keep K-requiring models such as DA3-Metric in a separate K table. List anything gated for the user.

### Block B: multi-view diagnostic panel (data prep can run parallel to A)
- **Target:** at least 6 families, at least 3 of them absent by name from MoGe-2's training table, with both indoor and outdoor among those 3.
- **Per family:** aim for 30+ physical scenes or route blocks and 16–32 views each, spread over viewpoint and distance rather than adjacent frames. Report the real counts. A family with few sites is descriptive only.
- **Sources:** exposed families are fine, since this is diagnosis. Reuse the accepted sources (ARKitScenes, Argoverse 2, Taskonomy) and open ones. Take new families from the dataset review.
- **Never touch:**
  - V6 confirm/final groups and the nine ETH3D IDs.
  - The 50 frozen RealX3D/ZüriPano inputs and the 52 Holo360D crops. These stay unscored.
- **Splits:** by physical scene into FIT and DEV, with whole families rotated out. Set aside at least one unscored indoor and one unscored outdoor family for a later confirmation.
- **Storage:** datasets and weights go on node-local freespace, with compact per-image records copied back. State projected sizes before downloading.

### Block C: measurements without training (after A and B)
Per image, store the log-scale error `e`, aligned error, predicted and true mean log depth, predicted FoV, and scene/family/camera IDs.

- **C1. Variance split.** Nested random effects (family/scene/view) per model, with scene-bootstrap intervals. Report families seen and unseen by MoGe-2 separately.
- **C2. Shared versus model-specific.** Cross-model covariance of the *view* term. The model-specific part is what ensembling can remove.
- **C3. Calibration test.** Regress `e` on *predicted* log depth, then separately on *true* log depth. Only the first indicates a fixable error. A slope against truth is expected even from an optimal predictor, so do not report it as headroom.
- **C4. Consensus curve.** Error of the scene-median scale for N = 1, 2, 4, 8, 16 and 32 views, with nearby and diverse view sets separate.
  - *Oracle version:* the median of `e` across views.
  - *Label version:* up-to-scale geometry from a multi-view model. It must not receive metric poses, because metric translation leaks the answer. Report coverage and failures over all scenes.
- **C5. Information ladder.** Scale error for RGB, RGB+K, and unposed multi-view input. Add an open-weight vision-language model's distance/size estimates if one is easy to run. For each source, report held-family error reduction *beyond* MoGe-2's own prediction, plus error correlation with MoGe-2. C5 may run in parallel and may slip to round 2.

### Block D: predictability of the view term (the decisive test; after C1)
- **Target:** `c = e − median_scene(e)`, using ground-truth `e` first so that label noise is not a confound.
- **Inference:** one RGB image. Fix the correction's mean to zero on FIT, apply it to the raw prediction, and score *uncentred* raw AbsRel.
- **Arms:** leave-one-family-out, with matched images and updates where trained.
  1. No correction.
  2. FIT-constant offset.
  3. Prediction-only features (predicted depth statistics, FoV).
  4. Frozen MoGe-2 features → `c`.
  5. Frozen features → uncentred `e`, the old failing recipe.
  6. Frozen features → `c` shuffled within scene.
  7. Encoder tuning on `c` (last blocks or LoRA).
  8. Encoder tuning on `e`, otherwise identical to arm 7.
- **Seeds:** 3 for every trained arm.
- **Learning curve:** for arms 4 and 7, use about 1k, 3k and 10k+ images. Separately vary the number of *families* at a fixed image count. Report both held-scene/same-family and held-family results. A held-scene curve that flattens near zero supports H0.

**Metrics:** raw AbsRel (primary), |e|, held-family R² for `c`, aligned AbsRel, boundary F1 where labels are dense, and worst family. A pure scalar correction cannot change aligned error, so check that as a bug test. Use paired scene-bootstrap intervals and state U/K, tokens and mask beside every number.

### Decision rules
- **H1 passes** if the view term is ≥40% of scale-error variance in at least 3 families absent from MoGe-2's training table, *and* 16-view oracle consensus cuts mean |e| by ≥25% with the lower interval above 10%.
- **H2 passes** if arm 4 or 7 meets all of these on held families:
  - R² ≥ 0.10 with its interval above 0.
  - Raw AbsRel at least 3% better than arms 1, 2, 3 and 6.
  - No family more than 3% worse.
- **Scene-centring earns credit** only if arm 7 also beats arm 8.
- **H1 passes, H2 fails, curves flat:** record the view term as not recoverable from RGB at this scale, and drop single-image scale correction as a line. Curves still rising means inconclusive, not a pass.
- **H1 fails:** the old 62–80% figure does not generalize. Drop the multi-view-consensus idea.
- **A newer public model clearly beats MoGe-2 on the panel:** it becomes the baseline. Rerun C1–C4 and D on it before any method work.

### Parallelism and limits
- Parallel: A with B's data prep; C5 with D. C1–C4 need little compute once predictions are cached.
- Start with 1–2 GPUs through Slurm, with resumable jobs. Measure throughput on a small shard before sizing the rest.
- No new architecture and no large training this round.

### Report back
1. Parity result and the frontier-model table.
2. Panel manifest: families, scenes, views, exposure status, exclusions.
3. C1–C4 tables with intervals, and C5 if done.
4. Block D table with all arms, seeds, families and learning curves.
5. H1/H2 verdicts against the committed thresholds, and any deviation from protocol.
6. From the literature review, the closest work to "training single-image metric scale from scene-centred or pairwise cross-view scale differences, without metric labels". State exactly what it supervises and whether it needs metric poses.
7. Compute, storage, commit IDs, and anything needing the user.

## 3. QUEUE
1. **If H1 and H2 pass:** gauge-free training on unlabelled multi-camera video, supervising only *differences* in log scale between views of one scene. Compare against equal-compute ordinary fine-tuning and ground-truth-centred labels, and scale the number of cameras/domains rather than images.
2. **If H1 passes and H2 is weak:** restrict to views where wide-context views are informative and close-ups are not. Test whether scale evidence transfers to that subset.
3. **If C5 finds a source with weakly correlated errors:** test language/world-knowledge size priors as an added evidence source. Earlier explicit object rulers were noisier than the implicit scale and usable in only 3.7% of cases.
4. **If H0 holds:** predict a calibrated scale distribution with an AbsRel-optimal readout and abstention. Its value would be honest uncertainty, not a large accuracy gain.
5. **Camera/domain-count scaling law** for held-family scale error at fixed image count, useful whichever way H2 falls.
6. **Boundary loss under fine-tuning** (Booster F1 .570→.496), as a separate geometry-preservation problem once a scale method exists.

## 4. STOP?
**CONTINUE.** Nothing here meets the scientific standard yet, and I see no blocker that only the user can clear. Bring gated weights or datasets to the user only if the panel cannot reach three families absent from MoGe-2's training table without them.
