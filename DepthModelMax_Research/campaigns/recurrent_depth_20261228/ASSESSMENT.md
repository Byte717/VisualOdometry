# Critical assessment of the proposed architecture, 2026-12-28

Written before any run of this study.  Outside reviews used: outside/*.md (GPT-6 jobs, unverified suggestions that I
checked) and LITERATURE.md.

## Short version
The architecture as drawn is not new and two of its parts are unlikely to work as drawn.  I would not spend GPU money on
it yet.  What is worth measuring cheaply: (1) focal diversity in training and how the camera enters the model, (2)
shared against separate weights at equal compute, (3) whether JEPA adaptation beats the same compute spent on labels.

## 1. Single-view geometry-conditioned JEPA refinement: rejected as a model, kept as a probe
For a pixel p, P = Z K^-1 p projects back to K P / Z = p for every Z > 0.  Scaling a whole scene leaves the image
unchanged, so no quantity computed from one image and its predicted geometry can tell which scale is right beyond what a
learned prior already knows.  The feature residual is a function of (image, K): it adds no information, at most an
inductive bias.  Likely failure modes: the predictor ignores geometry; contextual target features leak; descending the
residual moves depth to whatever makes features predictable.
Action: the cheapest refutation first (geometry_probe.py, oracle depth), with a kill rule registered in PREREG.md.
If a predictive geometric signal is wanted, the redesign is two views with metric ARKit poses at TRAINING time only:
parallax does depend on scale.  That is essentially pose-supervised depth, not new, but the earlier screen's photometric
warp took NYUv2 AbsRel from 0.262 to 0.186 (one seed, scarce labels, 3,000 steps).

## 2. Recurrence: a real question, a weak prior, not novel
A tied core that re-reads fixed evidence is a deeper network with shared weights.  In stereo, flow and multi-view work
iteration helps because each step looks up new correspondence evidence; a single image has none.  Metric3D v2 already
iterates canonical depth with a ConvGRU, MoGe-3 iterates residuals (global metrics flat), and at equal compute untied
blocks beat tied ones in the image study found.  Expected benefit: parameter efficiency, which matters for the small
models but much less for a production model with no size limit.
Worth measuring: tied against untied at identical compute, a same-size single-pass core, and error per iteration,
including global log-scale error, which no source shows improving with iteration.

## 3. Focal length: the separation is standard; our problem is the data
Measured on the first round (2,000 steps, one seed; experiments/FOCAL_* of the level field): centre-cropping a photo by
1.6 should raise the predicted focal length by 1.6 (blur equalised).  Depth Pro copy with its own focal ViT: 1.04;
conv heads on the image encoder: 1.02; our pooled-token heads: 1.06-1.13; released MoGe-2 ViT-S: 1.52.  Contributing
causes: training focal lengths are narrow (522-727 px at 640 wide, Hypersim a single 554), and zoom-out in the shared
augmentation leaves a flat border that gives the zoom factor away.  Depth Pro 2 trains its focal network on about 92 M
EXIF photos.  Architecture (rays, separate branch) is tested only on top of crop-only, wider zoom.
Focal length and scene scale stay separate quantities: knowing f does not fix the scale.

## 4. JEPA pretraining: run it, expect little
9,049 correlated indoor frames against DINOv2's 142 M images.  From-scratch arms are deferred: at this size they cannot
compete with the DINOv2 start and would mostly measure my learning-rate choices.  V-JEPA 2.1's dense loss hurt patch
features on the one ViT-S test found, so it is a separate arm, not the default.  The control gets the pretraining
compute as extra labelled steps.

## 5. What I changed in the proposal
- States: q_t and s_t are kept as outputs of the recurrent core, at 15 x 20 tokens; intermediate supervision is left out
  of the first round (decoding every step would change the compute comparison).
- Mask tokens are removed before the first block (no contextual leak), not replaced after encoding.
- No combinations (E5-E7) until single mechanisms pass; no billion-parameter encoders; no new downloads.
- Iteration count is fixed at 4 in training so the untied control matches compute exactly; 1-8 passes are evaluated
  afterwards.  Random iteration counts (which keep longer rollouts stable elsewhere) are a second-round option.

## What would justify GPU training
An idea has to beat its control by at least 5 % (relative) in raw AbsRel on both development sets, hold over three
paired seeds with a scene-level 95 % interval excluding zero, and not get worse in aligned AbsRel or boundaries.
Early-training-only gains do not count.  Nothing measured so far meets this.

## Update, 2026-12-28 13:00: the reference is well behind the MoGe copy
At 2,000 steps (one seed, screen only) the MoGe copy reaches 0.244 development raw AbsRel; our reference 0.323.  Its
aligned error is also much lower (0.124 against 0.175), so shape is part of the gap.  It costs 351 against 63 GFLOP and
35.1 against 15.8 M parameters.  Every mechanism in this study is added to the cheap reference, so a passing mechanism
would still have to close this gap; finding what causes it (encoder depth, loss, decoder size) now comes first.
Focal: the MoGe design trained on our data responds 1.006 to a 1.6 crop, against 1.52 for the released MoGe-2 ViT-S.
The design alone does not give the released model's response; its training data or augmentation must.
The 8,000-step MoGe run decides whether the gap lasts.
