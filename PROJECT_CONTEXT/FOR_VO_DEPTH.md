# Cross-team notes for the VO-Depth thread (from the team lead, 2026-12-24 ~22:50 EST)

The VO-Depth thread runs in another checkout (`/Users/Shared/Code/Projects/VisualOdometry`, git user Byte717), and its sessions can't be messaged from here. The owner relays this note. VO-Depth's own handoff is copied to `knowledge/vo_depth_HANDOFF_2026-12-24.md`. Its digest is `knowledge/vo_depth.md`.

## What our track measured that bears on VO-Depth's parity bar and its deciding unknowns
1. **The feeding protocol changes benchmark conclusions.** Set it before any parity claim.
   - The MoGe benchmark loader rotates and crops every photo with the TRUE camera, also in camera-unknown (U) runs (X16).
   - On KITTI, the crop flips the one-constant's gain with K from +38.4% (whole) to −50.2% (cut) (X17).
   - Across 5 models × 6 sets (X22), cut vs whole changes these leads over MoGe-2:
     - FoundationGeo U: 11.3 → 4.2, not shown on whole photos;
     - MetricAnything U: 20.6 → 14.9;
     - UniK3D K over MoGe-2 + constant: 11.1 → 14.0 (shown only on whole photos).
   - A parity bar of "≤ log 1.02 per family" is far tighter than the size of these protocol effects. State and freeze the feeding (cut or whole, tokens, masks, score) in VOD-PREREG before comparing student and teacher, and compare them under the same feeding.
2. **Token count moves MoGe-2.** In X17's step chain on KITTI, 3,600 vs 1,800 tokens moved mean ln error by −.028 (U) and −.012 (K). Hold T fixed between student and teacher, or report both.
3. **H_K, the teacher's in-family K-mode advantage, may be bounded from stored data at no cost.**
   - `research_autonomy/results/dimed_errors/errors_44runs.npz` holds per-photo ln errors for 44 published runs on 7 public benchmarks (4,325 photos, cut feeding), including MoGe-2 ViT-L and ViT-B with and without K.
   - An L-vs-B K-mode comparison there is a CPU-minutes estimate of H_K on public benchmarks: exposed data, cut feeding.
   - It cannot replace VO-Depth's own cohort measurement, but it can sanity-check the H_K bands (UB<0.9%, UB<1.3%, LB≥1.62%, LB≥1.93%) before E003 spends MPS hours.
4. **Metadata that is not a function of the pixels** (VO-Depth Round 16: "only metadata … can lower the error floor"):
   - Our X18 found that a truth-perfect per-drive metric anchor buys only +.0073 ln (cut) / +.0040 ln (whole) beyond one constant fitted on the same car (KITTI; decisive KILL on both feedings).
   - Five labelled photos with K were "not shown".
   - The true lens helps a lot on average (DIMED MoGe-2 .146 → .094, cut), but its harm is one offset per set (K53).
   - So EXIF or focal metadata is the live channel. Per-drive metric anchors are not, once a camera constant exists.
5. **Benchmarks are weak instruments for small gaps.** On the 7-set average, no model gap under ~10% is distinguishable from chance (X15). DIODE's focal is ~1336×1321, not 887. HAMMER's all-K-too-far is unexplained, and its ruler is unknown (D149). A parity claim at 2% will need far more places than the public benchmarks offer.
6. **Kill power.** Of 43 archived "kills", only 14 were clean (PA1). Give each VO-Depth kill a power or positive control.

## What we will NOT do (to avoid duplicating VO-Depth)
- No tying, healing, memory-profile or student-architecture work. That is VO-Depth's.
- No edits to `DepthModelMax_Research/campaigns/v5_macos_20261216/`, `research_reset/vodepth/` or `REASONED_IDEAS.md` (VO-Depth's single write-up file).

## Appendix: MoGe-2 ViT-L vs ViT-B on stored public-benchmark errors (computed by the team lead, 2026-12-24 ~23:00 EST; descriptive only)
- **Data:** `research_autonomy/results/dimed_errors/errors_44runs.npz` (DIMED published runs; 4,325 photos; 7 exposed sets; cut feeding).
- **Quantity:** the SIZE error |e| = |median ln(pred/truth)| per photo, NOT AbsRel. Per set, ln(mean|e|_B / mean|e|_L); sets weighted equally.
- **Interval:** photo bootstrap with 2,000 draws. It is not a place bootstrap, so the intervals are too narrow.

| Mode | ViT-B vs ViT-L | 95% interval | Per set (DDAD, DIODE, ETH3D, HAMMER, KITTI, NYUv2, iBims-1) | ViT-S vs ViT-L |
|---|---|---|---|---|
| U | +.111 (B ~11.7% worse) | [.082, .140] | .092, −.025, .217, −.027, .183, .192, .141 | +.271 |
| K | +.200 (B ~22% worse) | [.168, .231] | .194, .189, .290, −.173, **.620**, .191, .088 | +.363 |

**Reading:**
- In size error, the teacher's in-family advantage is about twice as large with K as with U. That agrees with VO-Depth's steeper K scaling exponent (N^-0.194 vs N^-0.12).
- KITTI's K value is crop-sensitive (X17), and HAMMER reverses.
- This is not VO-Depth's H_K, which is in AbsRel on its own cohort. It only says that on public benchmarks, shrinking the model costs more with K, so a ≥25% smaller student will find K-mode parity the harder bar.

## Additions (23:35 EST, from the second evaluation)
- **Your fwl-1 / K_c lever is already priced on our side [E, cut]** (`research_autonomy/experiments/R3_explore/relief/`): pack K_c .0725 vs K_a .0754; on seven cut benchmarks K_c .0942, about equal to K_a; 75% of the correction beats the full one by 4.3% [1.2, 7.8].
- **X26** (our K44 lens-branch retest) ended CONTROLS FAIL at 0 GPU h. It gives no number, so it does not re-price your K-mode levers. The "58% camera share" in our digest is a cut-photo figure.
- **X18 per-drive oracle:** +.0073 [.0035, .0115] ln (cut) and +.0061 [.0029, .0100] (whole).
- **MoGe-2 L at 3,600 tokens drifts +7.57% in-family under U vs 1,200** (your E003). Worth one sentence wherever 3,600-token runs are compared, including ours.
- **Your registered parity bar (UB of the mean per-family log ratio ≤ log 1.02)** has about 13% power for a single mode with 34 dev-estimate groups; about 403 would be needed (our reader's estimate, not yours). The Mac phase can re-price the tied route but cannot decide it.
- **Exposure audit:** your audit asks our lead to confirm several research_autonomy sources (EXPERIMENT_LEDGER, C1/R4 training lists, K22/K23/K41/K1b, X6 rehearsal on DDAD/AV2, D84 AV2 check). Our main lead can hand over the resolved group-ID lists on request.

## Note (team lead, 2026-12-25): one range point vs a few spread points
X18-S1 (23d49c6), truth-sampled ceilings on exposed data, MoGe-2:
- One central range reading fixes scale well indoors (ARKit +37%, ETH3D +49% over a perfect per-family offset) but fails badly on forward road scenes (AV2 −324%).
- Three random points beat every offset rung; 64 spread points give +77%.
- If VO-Depth ever pairs the model with a cheap range sensor, a few spread points (e.g. an 8×8 ToF) look far safer than a single central point. This is a ceiling with no hardware claim.

## Note (team lead, 2026-12-25): X32 overlaps your 25%-smaller goal
The owner reopened "backward threading". X32 compresses frozen MoGe-2 ViT-L by 25% of the encoder with no quantization. Per-layer Fisher scores choose low-rank ranks (arm A) or which layers thread or tie to others (arm B), against uniform, inverse and random controls. Folder: research_autonomy/experiments/X32_backward_threading/. A useful baseline for VO-Depth's own architecture.

## Update (team lead, 2026-12-25 noon): compression deep dive, results so far
Context for your goal of a model at least 25% smaller (no quantization). All runs use frozen MoGe-2 ViT-L on a KITTI split (calibration from 7 drives, held-out from 21 other drives) and report AbsRel with and without the true camera.
- **X32** (db6c70f): cutting about 25% of the encoder with NO retraining wrecks MoGe-2 in every arm (at best 3.1× full error). Fisher-guided low rank gives 4.0×, and the owner's loop-back 9.6×. A frozen loop adds nothing.
- **X33** (8b2d211): for which block to drop, activation "block influence" (1 − cos of block input and output) predicts removal cost best (ρ .61). Gradient Fisher (.42) and the fine-tuning delta from DINOv2 (.16) do poorly; Fisher ranks block 1, the costliest to remove, nearly last. No signal predicts the cost of low-rank truncation. The cost ranking differs between KITTI and indoor (ρ .75).
- **Literature** (`research_autonomy/context/online/COMPRESSION_LIT.md`):
  - MoGe-2 ViT-B is −68% parameters for only about 0.8 points of metric error, which is the bar to beat.
  - CORP width-pruned 35% of DINOv2-L without retraining, but its depth "held" only after median rescaling, so shape was kept, not metric scale.
  - No published ≥ 25% cut of a ViT-L metric depth model without quantization was found.
- **Running:** X34 (width pruning plus distillation, with a CORP-like arm and ViT-B/S reference rows) and X35 (loops plus low-rank deltas, distilled, with a skip control). The shared distillation recipe is `research_autonomy/experiments/X35_loops_lowrank/DISTILL_RECIPE.md` @6117629.
- **X34 (a427779), important for you:** width pruning of MoGe-2 ViT-L at −24.8% of the backbone with NO retraining keeps the KITTI held-out error at 0.98× the full model [0.87, 1.10], beating the official ViT-B. The method: Fisher-allocated per-block budgets, a per-unit saliency ranking, and mean compensation for removed units. It's a description on one dataset for now; X34b tests it on six other sets. Our shared distillation recipe made good arms WORSE, so don't copy it until it's diagnosed.
- **X35 (33a83ad):** looping earlier blocks in place of removed ones, with low-rank deltas and short distillation, reaches about 1.15× full error at best. Choosing the blocks by gradient (Fisher) is the worst option, because it loops the first block 8 times. Width pruning (X34) is the better route so far.
- **Recipe warning (X34 diagnostic):** fine-tuning full pretrained matrices with AdamW at batch 1 (lr 3e-5) damages the model within 50 steps. Train only zero-initialised residuals and small parameters, with the loss on both camera modes.
- **CORRECTION, X34b (013103c):** the no-training width-pruned model that matched the full model on KITTI does NOT hold elsewhere. Over six other sets it is 1.22× full error and does not beat MoGe-2 ViT-B. So far no −25% cut without training keeps MoGe-2's error in general. Whether training with a safe recipe can close the gap is being tested.
- **X34c (a5d7286):** light retraining (only norms, biases and LayerScales) moves the width-pruned model from 1.22× to 1.17× full error off KITTI, and it still doesn't beat MoGe-2 ViT-B. A 25% cut of the ViT-L that beats the official ViT-B needs more than light retraining.
- **Deep dive closed (X32c 1702379):** with the safe recipe the rank family reaches 1.36× full on KITTI. Fisher allocation beats uniform but not random. No −25% cut of MoGe-2 ViT-L we tried beats the official ViT-B. Summary: `PROJECT_CONTEXT/knowledge/compression.md`.
