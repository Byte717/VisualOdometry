## Round 18 (2026-12-24/25): Mac measurements and a reversal: the linear probe misled us, real depth metrics decide

All numbers below are MEASURED on the owner's Mac (Apple M5, MPS fp32, batch 1).
- **Registered plan:** `DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-PREREG.md`, amendments 1–27, each dated and hashed in events.jsonl. Raw rows are in results.csv.
- **Families:** ARKitScenes, Argoverse2 and Taskonomy. They are home-field and exposed, so every number is diagnostic, not a generalisation claim.
- **Cohort:** 104 dev_select images (26 groups) for reads and 132 train images for statistics and healing.
- **Statistics:** group bootstrap, 10k draws. Real-metric differences are in log-points (100 × natural-log ratio); the AbsRel ratio is e^(x/100).

### 18.1 The question this round answered

Can a trunk at least 25% smaller than MoGe-2 ViT-L be built from the big model's weights, by tying, width pruning or depth pruning, and keep its accuracy?

- Total cap: 248,176,158 parameters. Trunk cap: ≤ 221,021,839.
- We first measured with a cheap proxy, then with real depth metrics.
- **The proxy said yes. The real metrics said "not without training".**

### 18.2 Teacher facts (VOD-E003)

- **Working resolution.** T\* = 1,200 tokens. At its own default of 3,600 tokens the teacher is 7.6% *worse* (U).
- **ViT-B vs ViT-L.** MoGe-2 ViT-B is 11–14% worse than ViT-L in raw AbsRel (U).
- **Size slope.** α_U = 0.119, so size alone costs about +6.8% at 191M parameters.

### 18.3 The cheap proxy: a ridge probe on 4 trunk taps (P1d, "G")

G is the SI-log RMSE of a ridge regression from the trunk's taps (layers 6/12/18/24) to per-patch log depth, refit for every model. Lower is better.

| Row | Trunk params | G | Note |
|---|---|---|---|
| DINOv2-L, untied (L) | 304.4M | 0.2309 | reference |
| DINOv2-B (B) | — | 0.2385 | the L→B gap is 0.0076 |
| F9 tied r64, plain SVD init | 210.0M | 0.3780 | tap-4 cosine 0.07: collapse |
| F9 tied r64, **whitened** init (train statistics) | 210.0M | 0.2500 | about 138 plain heal updates' worth, for free |
| F9 tied **r101** whitened (T2) | 220.9M | 0.2416 | the rank lever beats r64 by 0.0084 [0.0059, 0.0109] |
| F8 r64 whitened (untie 15–16) | 220.5M | 0.2434 | |
| Depth-pruned D17 (greedy 7 drops) | 216.2M | 0.2598 | tap-4 cosine 0.335, yet G only +0.029 |
| **Width-pruned W1**: MLP 2401/4096 per block, FLAP + bias compensation | 221.0M | **0.2298** | **equal to L** (−0.0011 [−0.0046, +0.0026]) |
| Width k = 2048 | 203.7M (total 230.8M, −30%) | 0.2337 | inside the L→B gap |
| Width k = 1536 / 1024 | 178.5M / 153.3M | 0.2427 / 0.2716 | |
| Null predictor / random-init ViT-L | — | 0.4908 / 0.4876 | calibration |

**What it seemed to say.** Width pruning plus bias compensation, with no training, at parity with the full model at 25–30% fewer parameters.

**What the calibration rows show.**
- On the scale from "full model" (0) to "random network" (1), every compressed row falls between −0.4% and 16%. B sits at 3%.
- The probe refits a linear readout for every model, so it forgives any change a linear map can undo. It also sees only relative depth at patch resolution.

### 18.4 The real test: put the compressed trunk back into the teacher and measure depth (VOD-E014/E016)

**Method.**
- The same width plan was applied to MoGe-2 ViT-L's *own* backbone: statistics on train frames through its own encode path, selection on held-out train frames.
- Its frozen neck and heads were kept, and real metrics were measured on the 104 dev images.
- The unpruned ViT-L and ViT-B controls, re-run in the same invocation, reproduce E003 to 0.0 difference.

| Variant (U readout) | Raw AbsRel vs ViT-L, log-points (ratio) | vs ViT-B | δ1 |
|---|---|---|---|
| W2401 zero-shot | **+70** [+53, +88] (×2.02) | +56 (×1.76) | −13.4 pts |
| W2401 + closed-form tap re-alignment (TRA), folded into the projections, 0 extra parameters | **+56** [+33, +75] (×1.74) | +42 (×1.52) | −13.0 pts |

**TRA, and why it did not rescue W2401.**
- TRA fits a ridge map from student taps to teacher taps and folds it into the teacher's 1×1 projections and scale head, at zero extra parameters. The control (unpruned + TRA) is exactly unchanged.
- TRA halved the tap errors. Held-out relative MSE at tap 24 went 0.191 → 0.099, and CLS 0.64 → 0.18.
- The real metric moved only from +70 to +56 log-points (AbsRel ×2.02 → ×1.74).
- A frozen head is extremely sensitive: a residual tap error of 3–10% still costs about half again in AbsRel.
- One more lesson: ridge toward zero on the CLS map (48 tokens, 1,024 dimensions) wrecked the *unpruned* control (+21 log-points, ×1.23). The identity prior was the fix.

**Conclusions (MEASURED).**
1. The probe is too lenient to rank compression routes (registered use, Amendment 11).
2. No zero-shot route is close. Every route has to be healed or distilled, and routes must be compared by how *fast they recover* on real metrics.

### 18.5 Closed-form improvements to the tied route (VOD-E020, local objectives, DINOv2-L)

**PS-tie** (pair-specific whitening; new derivation in this round).

For a tied pair (a, b) with private low-rank deltas, the exact optimum over the shared matrix and the deltas uses a pair metric:

  P = C_a (C_a + C_b)⁻¹ C_b,  G* = trunc₂ᵣ(D P^½) P^−½,  W_s = [(W_a − Δ_a)C_a + (W_b − Δ_b)C_b](C_a + C_b)⁻¹

The current method instead uses the mean second moment C̄/2.
- The two agree when C_a = C_b.
- **Worked example:** C_a = diag(1, 0.01), C_b = diag(0.01, 1), F = I gives J_PS = 0.0198 vs J_meanC = 0.505.
- **Measured:** adjacent DINOv2 blocks have very different input statistics (‖C_a − C_b‖/‖C̄‖ = 0.58–1.86).
- **Gate:** the median held-out local error reduction is **45%** (36 items, r101). The bar was 5% and the prediction 5–30%.

**Water-filled ranks** (multiple-choice knapsack over 36 matrices at T2's exact bytes).
- A further **28%** local reduction under PS (15.9% under meanC).
- The allocation moves rank from early pairs to late pairs and unties two projections.

**Caveat.** These are local errors. A probe G or real-metric gain is not yet measured; that is E018.

### 18.6 Memory (VOD-E019)

The hypothesis "driver − allocated = attention-score heap" failed: the residual is 2.3–3.2× the prediction on 4/4 rows. Under the registered rule, claims use **allocated** memory only.

| Model | Forward allocated memory vs MoGe-2 ViT-L at 1,200 tokens |
|---|---|
| F9 r64 student | 0.70× |
| T22 r32 student | 0.59× |

### 18.7 Healing (VOD-E005, F9 r64, plain init, DINOv2-L, probe reads)

- **Progress:** G 0.378 (u0) → 0.251 (u100) → 0.248 (u250), with tap-4 cosine 0.877.
- **Truncated by plan;** rule 6 not decided.
- **Train−probe cosine gap** grew 0.008 → 0.021: over-fitting on 132 frames.
- **Fitted exchange rate:** excess ∝ u^−0.18. At that rate plain Mac healing can never reach closure, so the GPU plan needs whitened or PS initialisation and much more data.

### 18.8 The algorithms work on real metrics (VOD-E018, zero-shot, no training)

The same frozen-head harness, the same 104 dev frames and controls (they reproduce E003 to 0.0). Every trunk is 220.9–221.0M parameters, 27.4% below ViT-L's 304.4M.

| Row | U vs ViT-L, log-points [90% CI] | AbsRel ratio | vs ViT-B | K vs L | Kc vs L |
|---|---|---|---|---|---|
| W-bc (FLAP-uniform + bias) | +70.2 [53.2, 87.7] | ×2.02 | +56.5 | +65.9 | +61.1 |
| T-meanC (F9 r101, whitened) | +37.8 [28.6, 47.1] | ×1.46 | +24.1 | +42.6 | +44.5 |
| T-ps (PS-tie) | +18.0 [12.8, 23.1] | ×1.20 | +4.3 | +22.3 | +21.0 |
| T-psc (centred PS) | +16.6 [11.2, 22.3] | ×1.18 | +2.9 | +21.5 | +20.7 |
| W-ridge (OBS-global + Schur ridge) | +13.8 [4.8, 23.7] | ×1.15 | +0.1 [−8.7, +7.7] | +20.8 | +22.4 |
| **T-ps+wf (PS-tie + water-filled ranks)** | **+6.2 [0.5, 11.4]** | **×1.06** | **−7.5 [−18.1, +1.9]** | +12.4 | +14.8 |

**Paired effects of each algorithm (all supported):**
- Ridge compensation vs bias-only: −56.4 log-points.
- PS-tie vs the mean metric: −19.8 (PSc −21.2).
- Water-filled ranks on top of PS: −11.8 [−17.5, −7.0].

**Readings.**
1. The probe predictions held in direction but understated the size. On the probe, PS and water-filling were worth a few thousandths of G. On real depth they are worth 12–20 log-points each.
2. The local-objective gate (E020: 45% median error reduction) was the better predictor.
3. A 221M trunk built in closed form from ViT-L, with no training, is within ×1.06 of ViT-L's AbsRel and better than ViT-B by point estimate (CI includes 0).
4. The two routes fail differently:
   - W-ridge keeps shape better (oracle-scale AbsRel +9.2) but loses scale (raw +13.8).
   - T-ps+wf keeps scale (raw +6.2) but loses more shape (oracle +14.1).
   - A hybrid is the obvious next step (ALG-2).
5. The water-filled map was fitted on DINOv2-L statistics and transferred unchanged, so a map refit on the teacher's own statistics is untested headroom.

### 18.9 Healing the closed-form trunks made them worse (VOD-E017, E022a/a2)

**Method.** Distil the trunk toward the teacher's taps (L_heal: LayerNorm'd taps, mostly direction, CLS cosine at tap 4). LoRA (about 28M trainable) plus norms, biases and LayerScale; 250 updates of 4 frames over 132 train frames. Real AbsRel is read through the frozen teacher heads at u0, u100 and u250.

| Arm (U vs ViT-L, log-points) | u0 | u100 | u250 |
|---|---|---|---|
| Tied T-ps+wf, lr 2e-4 (E017) | **+6.2** | +38.5 | +23.0 |
| Tied T-ps+wf, lr 2e-5 (E022a) | **+6.2** | +8.3 | +9.0 |
| Width W-ridge, lr 2e-4 (E017) | **+13.8** | +21.4 | +19.3 |
| Width W-ridge, lr 2e-5 (E022a2) | **+13.8** | +20.1 | +21.7 |

**What this shows.**
- **Step size.** At lr 2e-4 the tied arm's training loss *rose* as the warm-up finished. A 10× smaller step removes most of that damage: −14.0 lp [−20.5, −7.9] at u250.
- **Objective.** Even at the small step, tap healing never beats the closed-form start. The width arm gets significantly worse (+7.9 [+0.6, +15.5]) while its tap error improves.
- **Where it breaks.** K and Kc, the readouts that use the true focal length, often improve while U, which uses the predicted focal, gets worse. The tap objective lets the focal/scale path drift, and the frozen head punishes that.
- **Consequence.** The closed-form trunk is a strong point that naive feature distillation walks away from. Any training must be (a) small-step and (b) scored on the outputs the heads produce, not on tap similarity.

### 18.10 Output-level healing (VOD-E022b): helps shape, not the unknown-focal metric

**Method.** As in 18.9, at lr 2e-5 for 250 updates, but with the *heads* objective. The student's outputs, read through the frozen teacher neck and heads, are matched to the unpruned teacher's outputs:
- points as L1 on (x/z, y/z, log z);
- the mask as KL;
- the metric scale as L1 in log;
- normals as 1 − cos.

The loss-weight rule sets the weights from the zero-shot terms. No GT is used.

| Arm, log-points vs ViT-L | u0 | u100 | u250 |
|---|---|---|---|
| b1 tied T-ps+wf, U | **+6.2** | +10.2 | +9.8 |
| b2 width W-ridge, U | +13.8 | +9.9 | +13.0 |

**What this shows (MEASURED).**
- **Tied arm.** The heads objective did not rescue it: u250 − u0 = +3.6 [−1.6, +7.8] in U, and parity was not reached.
- **Width arm, focal known.** Here healing works. In K, u250 − u0 = −11.8 [−19.3, −4.2]; in Kc, −13.2 [−20.1, −6.2]. In K the width arm ends 14.5 log-points better than ViT-B (point estimate).
- **Diagnosis (verified).** The U gap of the closed-form tied trunk is essentially *one scalar per image*. Swapping the teacher's own log-metric-scale output ℓ into the zero-shot tied rows brings U to +0.9 to +1.2. This uses teacher output, not GT, so it is a diagnostic only.
- **A defect in the loss-weight rule.** It took w_mask = 100 from a degenerate 4-frame Taskonomy batch, so the mask term was 68.5% of b1's loss.
- **Next steps (registered, Amendment 26):**
  - E027 caps the mask weight at 1 (b1 + `--mask-weight-max 1`), a falsifier for the mask-weight explanation;
  - E028 refits only the last layer of the scale head (a ridge to the teacher's ℓ, 132 train frames × 8 views, leave-one-group-out CV);
  - E021 re-fits only the heads on frozen trunks.

### 18.11 Block 0 is nearly free (VOD-E023, zero-shot)

- **TB0.** T-ps+wf with block 0's MLP width-pruned to keep 512 (W-ridge construction).
  - TB0 − T0 = **+0.08 [−0.45, +0.57]** log-points in U. That is non-inferior within the registered +2.0 margin (H23a supported).
  - Trunk 213,564,928, total 240,719,247: **−27.25%** vs MoGe-2 ViT-L, at the same accuracy as T0 (−25.03%).
- **TB0r.** The same, with the freed 7.3M parameters reinvested in ranks: +1.13 [−1.31, +3.83], inconclusive.
- **WL2.** The width arm with blocks 22–23 protected failed its train-side splice gate (rms 4.57 > 4.0 lp), so it was not read.
- **Use.** Block 0 at keep 512 is now a standing component of later tied candidates.

### 18.12 The composed hybrid MLP: the first zero-shot row inside noise of ViT-L in U and K (VOD-E024)

**Construction (HYB, no training).**
- Attention is tied with PS-tie and water-filled ranks, as in T0.
- Each tied pair's MLPs are *composed*: a shared up-projection, pair-specific low-rank corrections, and a ridge-refit fc2 on the teacher's fc2-input moments. The per-item ranks come from a multiple-choice knapsack over κ, r1 and fc2.
- Block 0 is width-pruned (the E023 credit).
- HYB221 is built at the parameter cap, HYBiso at the iso-quality target.

| Row | Total params (vs ViT-L 330.9M) | U vs L | K vs L | Kc vs L | U oracle vs L |
|---|---|---|---|---|---|
| T0 (T-ps+wf) | 248.06M (−25.03%) | +6.2 [+0.5, +11.4] | +12.4 | +14.8 | +14.1 |
| **HYB221** | **248.06M (−25.03%)** | **+1.8 [−4.2, +7.3]** | **+1.6 [−3.3, +5.5]** | +0.7 | +4.8 |
| HYBiso | 210.15M (−36.5%) | +15.5 | +24.3 | — | — |

**Paired, HYB221 − T0:**
- U −4.4 [−9.9, +1.2], inconclusive (H24a registered primary; no registered Use fires);
- oracle −9.3 [−14.0, −4.2];
- K −10.8 [−15.4, −6.5];
- Kc −14.0 [−18.3, −10.0].

HYB221 vs ViT-B: U −11.9 [−20.2, −4.6].

**Readings.**
1. The composed MLP removes most of T0's *shape* loss (oracle +14.1 → +4.8). With the true focal length, HYB221 is within noise of ViT-L.
2. The remaining U gap is mostly one family: ARKitScenes +13.5, Argoverse2 −7.5, Taskonomy −0.7. It is again a per-image scale problem, the target of E028.
3. HYBiso is about ViT-B quality at 36.5% fewer parameters than ViT-L.
4. **Exposure.** dev_select has been read many times, and the three families are MoGe-2 training data. This is *not* a parity claim. A parity claim needs the single adopted candidate to be read once on the confirmation cohort, which is GPU-side (P6) and needs owner approval.
5. **Follow-up (Amendment 27).** HYB221 is designated the lead, and the record discloses that it was chosen on non-primary dev readouts. E028 adds H28e (HYB221 + scale refit), co-primary with H28a. A heads-objective heal of HYB221 is planned as E030.

### 18.13 Mac engineering facts

- **MPS LayerNorm gradients** are wrong on torch 2.8.0 (relative L2 error 27). The CPU workaround costs about 35% of heal time.
- **MPS has no float64.** `.to('cpu', float64)` casts on the device first and fails. Move to CPU, then widen. Fixed in harness.mlp_errors, with a regression test.
- **Heal speed:** 14.6 s per update (4 samples, 1,200 tokens) with checkpointing. Without it the peak is over 12 GB.
- **Concurrency:**
  - Three concurrent MPS jobs tripped the swap guard.
  - Two concurrent heads-objective heals did too: swap +1,400 MiB at u107, then free memory 18% at u116.
  - The rule is now **one MPS job at a time**. Resumed runs reproduce exactly.

### 18.14 What this round changes in the plan

- **Best construction so far: HYB221**, closed form from the teacher's weights at −25.03% total parameters. TB0 (−27.25%) is the smaller option at T0 accuracy.
- **Shape is nearly solved in closed form. Metric scale under unknown focal is the remaining gap.**
  - A per-image scalar explains most of T0's U gap.
  - The cheapest fix to try is the scale path: a refit of the last scale-head layer (E028), then output-level healing with a sane mask weight (E027, then E030 on HYB221).
- **Healing lessons.** Small steps only (2e-5 not 2e-4). Score on the heads' outputs, not on taps. Never let a loss-weight rule be set by a degenerate batch.
- **GPU recipe implication.** Start from HYB221's closed form, not from a plain SVD init. Heal against the teacher's outputs with a capped mask weight and a protected scale path. Read once on a fresh confirmation cohort.
