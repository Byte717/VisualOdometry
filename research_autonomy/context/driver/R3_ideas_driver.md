Interim idea list from the prompt driver, 2026-12-23, verbatim. Written before Gate 1 and Block D were scored.

# Interim: round 3 ideas, ranked

None of this uses Gate 1. I read the three files, `A_RESULT.md`, `G2_RESULT.md`, the R2 protocol and `a_dimed.json`. I ran no experiments. I will rule on Gate 2 with the full report.

**Labels**
- "Checked" means I saw it in your literature notes or in a search result today, not that I read the full paper.
- "Memory" is unverified.
- **Cost tiers:**
  - T0: CPU, saved results only.
  - T1: inference only on one 24 GB GPU.
  - T2: about the size of Block D (3 seeds, one GPU each).
  - T3: several T2 runs plus data work.
- I have no measured hours, so take them from your Block D throughput. Kill thresholds are my judgement.

## What the evidence says to aim at
- **Error is concentrated.** HAMMER (.176) and DIODE (.148) make up about 46% of the ensemble's macro error.
- **Better camera alone has a limited ceiling.** True K improves MetricAnything by about 8% (.115→.106). True focal cut ARKit label error by about 10%.
- **Pooling cannot remove bias the views share.** ARKit shows this. Shared error needs a source that does not learn size from the same images.
- **Correlation drives averaging gain:** −5.5 points per sd. Low correlation at similar accuracy is the useful design target.
- **The two-model control is an approximation.** It adds UniK3D's camera error to MetricAnything's size error. Gate 1 does the real focal swap, so do not close the camera question on Block A alone.

## Ranked list

### 1. Cue-restricted scale experts
- **Mechanism:** Train several scale branches that each see different evidence, then average them with the frozen ensemble. One sees only geometry and layout (depth, normals, rays, no colour). One sees native-resolution patches with their position hidden. One sees object regions without room layout.
- **Why:** It manufactures the low correlation that Block A found useful, instead of hoping separately built models have it.
- **Unlike past failures:** the target is decorrelated error, not a better single head. S7 averaged local estimates that shared one image-level bias.
- **Nearest:** negative correlation learning, multi-view co-training (memory).
- **Kill test (T2, one seed first):** train on Block D's data and score on exposed sets. Kill if no expert has both |e| within 1.4× MetricAnything's and within-set correlation below .4 with the ensemble. Also kill if adding the best one gains under 5% over the ensemble, leave-one-set-out.
- **Full cost:** T2–T3.
- **Main risk:** two training camera types may give experts too weak to help.

### 2. Metric wide-view captures, many virtual cameras
- **Mechanism:** Take wide or 360° images with physical scale and render many perspective crops with random focal, pitch, roll and framing. The same place then appears under many cameras, so camera type stops predicting scene size. Train only the scale branch.
- **Why:** MoGe-2 moved .061 under a small recentring-plus-masking change, and a published top/bottom crop test moved it 15.7%. MAGE's ablation says retraining a scale branch on real data already helps.
- **Nearest:** Depth Any Camera, DepthMaster, FoundationGeo's focal-diverse renders (checked). This is crowded. The possible difference is a controlled test that breaking the camera–size link improves *unseen-family scale*.
- **Kill test (T2):** Block D data, same steps, normal crops against randomized pitch, roll, focal and framing. Kill if the exposed macro gain is under 5%, or its interval includes 0 over 3 seeds. Existing narrow images limit this test, so a near miss is inconclusive.
- **Full cost:** T3. Holo360D and ZüriPano must stay out.

### 3. Imagined rulers
- **Mechanism:** Ask an image-editing model to add an adult, door or other standard object *without giving its size*. Measure its height in the frozen relative geometry, then get scale from the known size. Use several samples and abstain when they disagree.
- **Why:** The size judgement comes from a generative model trained on broad imagery, not from depth sensors. It may be less correlated, and it works where no ruler exists.
- **Nearest:** MAGE's real rulers, H-MoGe's real people, ContextDepth's outpainting (checked); virtual object insertion with size priors, arXiv 2012.02371 (checked). One search found no match for the whole idea, which is weak evidence of novelty.
- **Kill test (T1):** 100 exposed images across at least 4 sets, 4 samples each. Kill if usable coverage is below 50%, log-scale sd exceeds .30, correlation with ensemble error exceeds .5, or fixed-weight fusion gains under 5% on covered images.
- **Full cost:** T1, but slow per image. Editing-model licence and 24 GB fit need checking.
- **Main risk:** the editor may simply make the object look good. Tabletops need a different ruler, such as a mug or credit card.

### 4. True-size tabletop training
- **Mechanism:** Render objects with known real dimensions on varied surfaces, with random cameras, focal, blur and clutter. Train the scale branch on this mixed with real data.
- **Why:** HAMMER is the largest error block and its errors are highly shared (.78). That fits a gap common to all training mixes, though it could also be true ambiguity.
- **Nearest:** FoundationGeo renders and MAGE size labels (checked); product datasets with listed dimensions, such as Amazon Berkeley Objects (checked to exist, licence from memory).
- **Kill test (T2):** a small render set, tuned only on T-LESS. Kill if HAMMER improves under 10%, or any other exposed set worsens by more than 3%.
- **Full cost:** T2 plus rendering.
- **Main risk:** synthetic gains have repeatedly failed to transfer here.

### 5. Partial camera correction
- **Mechanism:** When a better focal estimate is available, apply only a fraction of the depth change it implies. The fraction is fitted across families, like the gain in a Kalman filter.
- **Why:** True K shifts MoGe-type models by about +.2 on HAMMER, so size and camera errors partly cancel. Full replacement breaks that.
- **Nearest:** the project's fixed camera rule (H14) and the reviewer's "cancelling errors" (checked). Low novelty.
- **Kill test (T0):** on DIMED, fit one gain leave-one-set-out using the ensemble's mean camera part. Kill if it gains under 3% over the frozen ensemble, or the fitted gain changes sign across folds.
- **Full cost:** T0–T1.

### 6. Predict metres per pixel, not depth
- **Mechanism:** Train the scale branch to predict lateral size per pixel, `Z/f`, and multiply by a separately estimated focal length. Digital zoom changes `f` but not what the content says about object size.
- **Why:** It gives each branch a target its evidence can support, and lets measured focal improve only its own factor.
- **Nearest:** canonical-camera and canonical inverse-depth methods, Metric3D and Depth Pro (checked in project review). Novelty is low to moderate.
- **Kill test (T0–T1):** on exposed predictions with saved focal, compare the spread of error in `ln(Z/f)` with that in `ln Z`. Kill if it is not at least 10% smaller in 4 of 7 sets.
- **Full cost:** T2.

### 7. Reliability-gated measured focal as labels
- **Mechanism:** Use video self-calibration only to train focal. Accept a clip only if motion is well conditioned, enough frames register, and split halves agree.
- **Why:** This is the part of Gate 2 that survived: 10.1% [3.5, 17.9] on ARKit after a post hoc filter.
- **Nearest:** AnyCalib, GeoCalib, ViPE (checked). Low novelty.
- **Kill test (T1):** new exposed video scenes with the filter frozen first. Kill if over 5% of accepted clips have focal error above 10%, or if acceptance is below 25%.
- **Full cost:** T2. The gain ceiling is about 8–12%.

### 8. Independent physical metres: inertial video
- **Mechanism:** Use visual-inertial recordings from many places as scale labels. Accelerometers measure metres without knowing what objects look like.
- **Why:** It attacks shared semantic bias directly. ARKitScenes already has this type of tracking, so the gain must come from new cameras and places.
- **Nearest:** Project Aria benchmarks and EgoDepth-Bench (checked). One search did not find the single-image scale-training use.
- **Kill test (paper audit first):** kill if open sources offer fewer than 200 independent sites without new licence acceptance. Then kill if label scale error exceeds 5%.
- **Full cost:** T3.

### 9. Zoom path selection
- **Mechanism:** Run each image at several digital zooms. Choose the region where predicted scale changes as geometry says it should, instead of trusting the native zoom.
- **Why:** A model's own inconsistency marks inputs outside its familiar camera range. Earlier work used consistency as a *training loss*; this uses it to *choose an operating point*.
- **Nearest:** "Zoom In, Scale Out" training-free correction, ContextDepth selection (checked).
- **Kill test (T1):** 7 zooms on about 700 exposed images. Kill if it gains under 5% over native, or fails to beat a plain average over zooms by 3%.
- **Full cost:** T1.

### 10. Framing average, with the cause separated
- **Mechanism:** Average log scale over small optical-axis shifts, crops and mask settings.
- **Why:** The .061 sensitivity may be removable jitter.
- **Nearest:** crop-equivariance averaging by Zhong et al. (search excerpt only).
- **Kill test (T1):** cross framing with masking for four models. Kill for the ensemble if the gain is under 3%.
- **Expectation:** it helps MoGe-2 more than the ensemble, since MetricAnything and FoundationGeo moved only about .01. If jitter is real, use averaged predictions as cleaner training labels.

### 11. Regularized focal/shift solve
- **Mechanism:** Replace MoGe's free least-squares solve with one that uses a consensus focal prior, weighted by how well the image constrains focal.
- **Why:** MoGe-2's KITTI bias is −.198 without K and about 0 with it.
- **Nearest:** standard regularized calibration (memory).
- **Kill test (T1):** kill if MetricAnything gains under 5%. A gain on MoGe-2 alone is only a repair.
- **Full cost:** T1.

### 12. Weights from each model's own stability
- **Mechanism:** Perturb the image, measure each model's scale variation, and weight models per image by it.
- **Why:** Equal weights ignore that different models fail on different images. S7's *learned* uncertainty was overconfident; this uses *measured* sensitivity.
- **Nearest:** test-time-augmentation uncertainty (memory).
- **Kill test (T1, shares runs with 9 and 10):** kill if within-set rank correlation between instability and |e| is below .2, or gain over equal weights is under 4%.

### 13. Comparisons, not distances, from a vision-language model
- **Mechanism:** Show the query beside reference images of known distance and ask only "which is farther?" Turn many answers into a scale estimate.
- **Why:** Ordering may be more reliable than naming metres.
- **Nearest:** UniMetric, ContextDepth, DepthLM (checked).
- **Kill test (T1):** 200 exposed images, references from other sets. Kill if sd exceeds .30 or correlation with ensemble error exceeds .5.
- **Full cost:** T1.

### 14. Sites, not frames
- **Mechanism:** Fixed frame budget spread over about 200, 2,000 or 20,000 places.
- **Why:** MAGE's 50× more frames added almost nothing. This is the reviewer's idea and mainly tells us what data to buy effort for.
- **Kill test (T2 per arm):** kill if the smallest-to-largest site gap is under 5%.
- **Full cost:** T3.

### 15. AbsRel-optimal readout
- **Mechanism:** For an uncertain log scale, the best AbsRel answer sits slightly nearer than the median. Shift each prediction using ensemble spread.
- **Why:** It is a decision-theory result already in the notes.
- **Kill test (T0–T1):** kill if raw AbsRel improves under 1.5%, leave-one-set-out. Expect about 2%, and |e| may worsen.

### 16. Push the average away from the shared prior
- **Mechanism:** Models that all shrink toward the same prior stay too close to it after averaging. Extrapolate slightly outward.
- **Nearest:** "Combining and Extremizing Real-Valued Forecasts", arXiv 1506.06405 (checked, search excerpt).
- **Kill test (T0):** regress truth on the ensemble's log depth within scene type. Kill if the slope interval includes 1 or the gain is under 3%.
- **Expectation:** probably dies. My rough calculation gives about a 1–3% ceiling, because depth varies far more than the error does.

### 17. Lens blur with an aperture prior
- **Mechanism:** Blur against relative depth reveals physical scale if aperture size is roughly known.
- **Why:** It is the most independent near-range cue, where shared error is worst.
- **Nearest:** single-image defocus with known settings, 2612.12140 (checked).
- **Kill test:** start with synthetic blur. The natural real test set is ZEDD, now part of Gate 1, so **do not touch it before Gate 1 is closed**. Kill if true-aperture recovery has sd above .20.
- **Full cost:** T1.

### 18. Imagined stereo
- **Mechanism:** Ask a generative view model to move the camera a known distance, then read scale from the parallax.
- **Why it is last:** it is probably circular. "Learn Your Scales" and MetaView take their metric scale from monocular metric depth (search excerpts).
- **Kill on paper** unless a model is found whose camera motion came from physical measurement.

## My bets
- **Main bet: 1.** It follows most directly from our own result, reuses Block D code, and has a quick kill. I would still call success less likely than not.
- **Practical bet: 2**, with **4** beside it for near range. These are more likely to improve accuracy, but their novelty is weaker.
- **Best high-novelty gamble: 3.** It is inference-only and can die on 100 images.
- **Long shots:** 8, 13, 17, 18.
- **Small but nearly free:** 5, 15, 16.

## Order I would test
1. **Today, no GPU:** 5, 15, 16, and 6 if focal predictions are saved.
2. **One shared inference sweep** over zoom, framing and masking: answers 9, 10, 11 and 12 together.
3. **One small pilot:** 3.
4. **After Block D is scored:** one-seed screen of 1, then 2. If Block D itself fails on exposed sets, fix that first, because 1, 2, 4, 6 and 14 all rely on it.

These tests share the same exposed sets, so some "wins" will be chance. Treat every pass as a ticket to a new pre-registered test, and count all ideas tried when reporting.

## I would not spend effort on
- **Averaging weights of MoGe-2 descendants.** Output averaging of that family gave .132, against .115 for its best member. The reviewer's test is cheap, but my expectation is low.
- **Learned per-dataset model weights.** They already lost to equal weights.
- **More pooling over views, dispersion weighting, or zoom-consistency losses.** Our evidence already points against them.

**Sources from today's searches:** [2012.02371](https://arxiv.org/pdf/2012.02371) · [1506.06405](https://arxiv.org/pdf/1506.06405) · [Depth Any Camera](https://arxiv.org/html/2501.02464) · [DepthMaster](https://arxiv.org/pdf/2606.12368) · [EgoDepth-Bench](https://arxiv.org/pdf/2611.30734) · [EFM3D](https://arxiv.org/pdf/2406.10224) · [Zoom In, Scale Out](https://arxiv.org/pdf/2611.17903) · [Learn Your Scales](https://arxiv.org/html/2503.15412v1) · [MetaView](https://arxiv.org/abs/2607.12000)
