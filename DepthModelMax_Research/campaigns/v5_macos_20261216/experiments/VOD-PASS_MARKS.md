sha256 of snapshot: 19726a40b4b47b90636d9b9223571aeb8ed83c8ffbf86612341758c2d9510161
source of truth: REASONED_IDEAS.md, Round 15

# PASS_MARKS.md (VO-Depth, P0.1)

Generated verbatim extract of DepthModelMax_Research/campaigns/v5_macos_20261216/historical_analysis/REASONED_IDEAS_snapshot_19726a40b4b47b90636d9b9223571aeb8ed83c8ffbf86612341758c2d9510161.md (Round 15 = l.3725-4672, sha256 d9d6f02d2b57c5c3578f7aa3332ec90056699b8c34013bbad9752d264b066364). Never edited on its own (l.3738). Registered REG choices: experiments/VOD-PREREG.md, sha256 caf4a7376a638daba0f7119d5ff07772f9e3886eaa91586267522a4ec0d8236c.

## §0. Mission, pass marks, size and memory gates, scope (l.3832-3892)

### 0. Mission, pass marks, size and memory gates, scope

**Mission.** Build VO-Depth in four steps:
1. Initialise it from DINOv2-L/14.
2. Compress it by relaxed weight tying, with an optional drop of 2 blocks.
3. Add our own decoder, camera/focal module and scale module.
4. Train it on the same public data families the established models use. Losses come from ground truth (GT), with MoGe-2 ViT-L as a frozen shape teacher. A mandatory teacher-free control (G-noT) runs alongside.

The goal is parity with MoGe-2 ViT-L under U and K. Beating it is a stretch goal.

**Primary estimand.**
- For each ranking family d: r_d = log(M_d(student) / M_d(teacher)), where M_d is mean raw AbsRel on dev-estimate.
- Δ = mean over d of r_d.
- Uncertainty: cluster bootstrap by group ID, 10,000 resamples, seed recorded. "Upper bound" means the one-sided 95% bound.
- **Primary comparison: student at T_off vs teacher at T_off.** Secondary: both at T\*. Only the primary comparison decides parity.

**Parity.** All of these must hold:
- upper bound of Δ ≤ log 1.02 = 0.0198 under U, and the same under K;
- exp(r_d) ≤ 1.10 for every ranking family, under U and under K.

Both models run on the same device, session and precision, with `apply_mask=False`, identical GT-valid pixels and identical K information.

**Beat.** Parity holds, and under both U and K the upper bound of Δ is below 0 against both:
- (i) the raw teacher;
- (ii) "teacher + constant": a per-family, per-U/K log-scale constant fitted on train-bucket labels.

Every beat statement is printed next to G-L.

**Worthwhile-method mark.** VO-Depth beats G-B and the released MoGe-2 ViT-B: upper bound of the log-ratio below 0, under U and K.

**Own-model statement.** Claims of originality are made from G-noT vs G3r (with and without the teacher). If G-noT reaches parity on its own, it is the licence-clean release candidate. A is reported next to R in every table.
- A student with A much tighter than the teacher's own seed-to-seed spread is "teacher-like".
- That spread is "not measured" unless it is measured.
- A never enters a decision rule.

**Field claim.** A claim against the wider field is allowed only through the P6 confirmation protocol, and only for models actually run under it. Every other model is "not measured". Published numbers appear only as a labelled reference column.

**Size gate (blocking, asserted in code for every build).**
- Unique parameters ≤ 0.75 × 330,901,544 = **248,176,158**, all heads included.
- Weight bytes at equal precision ≤ 0.75× the teacher (DERIVED from the parameter gate).

**Peak-memory pass mark** (pre-registered here). The pass mark is a peak of ≤ 0.85× the teacher on Mac MPS fp32 at T\*, batch 1, measured in the same session.
- If it fails, the report says "parameter-smaller; peak memory −X% (measured)" and makes no memory claim.
- GPU fp16 peak memory, GFLOPs (FlopCounterMode, as in COMPUTE_BUDGET.md:47) and latency (median of 50 runs after 5 warm-ups) are reported per device.
- "Cheaper" may be claimed only against ViT-L at 1200 tokens.

**Speed pass mark.** Latency at T\* ≤ 1.0× the teacher at T\* on the same device. This is reported as pass or fail.

**Exposure statement** (printed next to every dev number). MoGe-2 trained on all five families, with unknown splits. This favours the teacher and any student distilled from it. Dev numbers are not evidence of generalization.

**Out of scope:**
- quantization or low-bit weights (owner ruling);
- weight-sparsity pruning;
- copying or pruning MoGe-2 weights or modules;
- healing against MoGe-2 features;
- SLAM, flow, pose, video;
- foundation training from scratch;
- a separate focal encoder;
- X6 fresh sets and V6 locked buckets;
- generalization claims;
- Lambda, unless O-1 names it.

## T_off rule (glossary) (l.3760)

- **T_off**: the teacher's official evaluation token count. It is taken from the upstream all-benchmarks config, else 3600, and is fixed before P0.5.

## T_off rule (P0) (l.4250)

- Fetch T_off from upstream commit 74fbce05 (a tiny ledger entry). If that fails, T_off = 3600. Fix it before P0.5.

## P0.1 and its two amendments (l.4238-4241)

**P0.1 Pre-registration.** Extract this section's §0, all P1 and P5 rules, the T_off rule and the peak-memory mark into PASS_MARKS.md, and hash it into events.jsonl before any data are seen. Two amendments are recorded:
- drop the "V5 geo-mean" condition (that cohort was deleted in 24e1dfd);
- E020 and H001 are not used for decisions.


## P1 rules (l.4280-4304)

#### P1. Cheap Mac decisive tests (heuristics, never parity claims)

- Total cap 11 h; P1f alone has a 6 h cap.
- Results are checkpointed per configuration. Anything not reached is recorded "not run".

| Step | Question | Configurations | Data | Cost (SPEC) |
|---|---|---|---|---|
| P1a | Exactness | Full-rank tied T24 vs untied DINOv2-L, **float64 on CPU**, max\|Δ\| ≤ 1e-6 × RMS(tap) per tap | 8 images | minutes |
| P1b | Which 2 blocks to drop | Single-block skip of B1..B22, then greedy second drop | 120 images | ≈ 35 min |
| P1c | Zero-shot tying fidelity (diagnostic only) | T22 and T24 × {svd32, svd64}, plus F9-svd32 | 120 images | ≈ 5 min |
| P1d | Do tied features carry depth? | Ridge probe of mean-removed log-depth from 4 taps; untied L, the variants, untied B; group-wise 5-fold CV; G = SI-log RMSE, with group-bootstrap CIs on G(X) − G(L) and G(B) − G(L) | 240 images | ≈ 30 min |
| P1e | Is the anchor solve worth its parameters? | On **cached** fp16 untied-L taps (≈ 9.8 MB/frame, DERIVED; ≈ 2.9 GB for 300 frames of scratch), with GT shape: anchors vs an equal-size single-μ_s module, ≤ 3,000 steps each, identical cached tensors | train-bucket set; dev-select | ≈ 2 × 1 h |
| P1f | Can tying be healed? | Train LoRA, per-application biases, norms and LayerScale on L_heal; T22-r32 (or the P1 survivor); ≤ 3,000 updates of batch 1 × accumulation 4; per-application gradient checkpointing; only the DINOv2-L teacher loaded. Log s/update over the first 20 updates and re-plan (≈ 6.4 s/update gives ≈ 5.3 h, DERIVED); log the peak before update 10 and abort if it exceeds 12 GB | train-bucket set | ≤ 6 h |

**Rules** (pre-registered):
1. **Exactness.** P1a fails → stop.
2. **Drops.** Drop the 2 blocks with the lowest mean tap relative MSE. If either drop raises tap-4 relative MSE by more than 2× the median single-skip value, T24 becomes the default.
3. **Zero-shot results.** P1c and P1d zero-shot results are diagnostic only and never kill the route. They set the order in which variants are tried and the rank.
4. **Rank.** r = 64 if svd64 closes more than 30% more of the B→L probe gap than svd32; otherwise r = 32. If the CI of the B→L gap includes 0, the probe is "uninformative". Use tap-fidelity order instead and keep r = 32.
5. **Anchors.** Keep anchors if the upper bound of the paired group-bootstrap log-scale-error difference (anchors − single) is below 0. Otherwise the default becomes −anchors, and anchors become an arm. A non-significant result is not evidence either way. Report the training-set size and the anchor attention entropy.
6. **Healing kill (the only route kill).** It applies to a healed trunk that finished its planned budget, either P1f at 3,000 updates or GPU S0. That trunk must close at least 70% of the probe gap: (G(B) − G(healed)) / (G(B) − G(L)) ≥ 0.7.
   - If it fails, try the next milder variant (T22 → T24 → F9) once.
   - If all fail, the tied route stops; report this and ask the owner about a DINOv2-B-width design.
   - If P1f was truncated, not authorized, or the probe is uninformative, the result is "not decided; GPU S0 and G1 decide".
7. **Decision memo.** Write it (frozen spec JSON + sha256) before P2b.

## P5 rules (l.4410-4515)

#### P5. GPU training (after O-1 with a cap, the O-2 reply and preflight)

**Preconditions.**
- The device is named, and the cap is in **device-hours of that GPU type**.
- X6 checks are clear.
- LICENCES_ACCEPTED.json exists.
- Preflight passed.
- Power passed, or the owner registered a wider margin or a larger dev-estimate.

**Throughput anchor.** Planning anchor: C1 ran at 13.6 img/s at 1200 tokens on an RTX 4500 Ada (MEASURED, research_autonomy RESOURCE_LEDGER.md:11). C1 is a different model, so the G0 measurement replaces this figure. A 3090 has roughly 0.2–0.25× the bf16 throughput of an A100 (SPEC).

**Data.**
- Check the existing staged data on the host first. Write the ledger entry in research_autonomy RESOURCE_LEDGER.md / DATASET_PROVENANCE.md before any fetch.
- Pilot: `prepare_data.sh pilot 30000` (≈ 47 GB download, ≈ 15 GB prepared), byte cap 50 GB, abort at the cap.
- Each frame is filtered through the vod1 roles.
- Growing to ≥ 100k frames (≈ 157 GB download, ≈ 50 GB prepared; DERIVED, linear) needs an owner-approved cap, a per-host disk check, and prepare-then-delete-raw per group.
- Family weights: Hypersim .139, TartanAir .139, ARKit .239, Taskonomy .278, AV2 .206. These initial values come from a published recipe (cited); any change is chosen on dev-select only.
- ARKit and AV2 use `finite_depth_mask: only_known`.
- The Taskonomy > 3.0 GB building exclusion is stated.
- The train-frame count is reported beside every result.

**Camera augmentation.**
- K mode on p = 0.5 of samples, else U.
- In K mode, with p = 0.3, perturb log f_K by N(0, 0.15²) (SPEC).
  - Honest limit: this cannot teach the unknown cause of the RELLIS-3D harm.
- Crop/zoom k ∈ [1.25, 2], with an exact intrinsics update and the flip rule.

**S0 (heal).**
- Trunk only, L_heal, 0.3M samples at T\*.
- LR 2e-4 for LoRA and per-application parameters; 2e-5 for shared and boundary weights.
- **Gate to S1:** tap-4 cosine ≥ min(0.95, P1f healed value − 0.01), AND rule 6 holds on the S0 checkpoint. If P1f did not run, the bar is a fixed 0.95, and the record says "healing untested on Mac".

**S1.**
- S1a (first 10%): trunk frozen.
- S1b: all parameters.

L = L_gt + 1.0·L_shapeT + 0.5·L_scale + 0.2·L_focal + 0.1·L_featT + 0.1·L_zoom

- **L_gt** = mean |log D − log D_gt| + mean |ell − (log D_gt − mean log D_gt)| + 0.5 × multi-scale log-depth gradient L1. The gradient term applies to the synthetic families only.
- **L_shapeT** = mean |ell − ellT| + 0.5 × gradient L1 against ellT, over teacher mask > 0.5. It is set to 0 in G-noT.
- **L_scale.**
  - s_gt = mean_valid(log D_gt − ell) − α·log(f*/f_c), with every right-hand term detached.
  - L_scale = (s* − s_gt)² + 0.5·NLL(μ_s, var_s; s_gt) + 0.5·mean_k NLL(a_k, π_k; a_k^gt).
  - a_k^gt = the A_k-weighted mean of (log D_gt − α·log(f*/f_c)), detached.
  - The anchor term is dropped in −anchors.
- **L_focal** = Gaussian NLL of (μ_f, σ_f) against log f_n^gt.
- **L_featT** = L_heal on 25% of steps.
- **L_zoom** (25% of steps):
  - metric log-depth agreement on the overlap;
  - + (log f*_crop − log f*_full − log k)²;
  - + 0.1 × anchor agreement, for anchors with more than 50% of their attention mass inside the overlap (SPEC).

**Optimisation.**
- AdamW (0.9, 0.999); weight decay 0.01 on matrices only.
- Learning rates:

| Parameter group | LR |
|---|---|
| Shared and boundary trunk weights | 1e-5 |
| LoRA and per-application parameters | 1e-4 |
| Decoder, heads and camera | 2e-4 |

- 1k-step warm-up, then cosine to 0.1×.
- Clip 1.0; skip non-finite steps.
- bf16, with checkpointing per test 6.
- EMA 0.999; SWA after the plateau.
- Global batch 32.
- **G2 only:** random tokens in [T\*, T_off] for the last 20%, with the teacher at the same T. All other arms run at T\*.
- Atomic sha256 checkpoints every 2% of an arm and every 30 min.
- Monitor: every loss term, img/s, memory, R and A, τ_K, α, anchor entropy, tap-gate weights, hours vs cap.

**Arms** (same seed and data order unless stated):

| ID | Arm | Samples |
|---|---|---|
| G0 | Throughput calibration | 2 h |
| S0 | Heal | 0.3M |
| **G1** (decisive) | VO-Depth vs G-L | 0.3M each |
| G3r / G-L | G1 arms continued | to 0.6M |
| G-B | DINOv2-B trunk | 0.6M |
| **G-noT** (mandatory) | Frozen spec, L_shapeT = 0, L_featT kept | 0.6M |
| G3a | −anchors (or +anchors) | 0.6M |
| G3b | Known K as override, α ≡ 1 | 0.6M |
| G3c | −zoom/equivariance | 0.6M |
| G4 (optional) | G3r, seed 1 | 0.6M |
| G2 | Main: frozen spec, full recipe, seed 0, **from scratch** (not continued from G3r) | 2.4M |
| ctl | Teacher + train-bucket constant (CPU) | 0 |

**Compute** (planning, DERIVED, UNVERIFIED until G0).
- An S1 sample costs ≈ 6.1 TF: student 3.65 + teacher 1.08 + zoom 1.18 + L_featT 0.22.
- An S0 sample costs ≈ 4.14 TF.
- Optimistic throughput is 6 img/s per A100, which totals **≈ 355 A100-h**: G0 2, S0 9.3, G1 28.5, extensions 28.5, G-B 27.8, G-noT 27.8, G3a–c 83.3, G2 132.4, evaluations ≈ 15.
- **The planning value is 3 img/s**, since COMPUTE_BUDGET.md implies 0.6–2.2 img/s for the MoGe-2 recipe. At that value the total is **≈ 690 A100-h**. This figure goes into GPU_HOURS.md.
- The owner sets the real cap in device-hours. If the cap binds, cut in this order: G4 → G3c → G3b → G3a → the length of G2.
- G-L, G-B and G-noT always match G3r's sample count. Never exceed the cap.

**Kill and go rules.**
- **G0:** below 3 img/s → re-plan and ask the owner.
- **G1:** paired dev-select comparison, raw AbsRel, U and K, bootstrap by group ID. Kill the tied design if the upper bound of log(VO / G-L) exceeds log 1.03 under U or K, or any ranking family exceeds 1.10. Fallback: T24, then F9, each with one more 0.3M pilot if the cap allows.
- **Project kill:** G1 R vs the teacher above 1.25, or above 1.20 with less than 2% improvement over the last 25% of the pilot.
- **G2 interim** at 25%, 50% and 75%: stop if the log-sample fit projects R(100%) > 1.02 × (1 + e).
  - e = |log R_actual(G3r at 0.6M) − log R_projected from G1's 0.3M curve|, minimum 0.01.
  - e is computed before G2 starts.
- **Divergence:** restore the last checkpoint and halve the LRs once. A second divergence stops the arm.
- **Cap reached:** stop and checkpoint.
- **Frozen candidate** = G2 if it completes. Otherwise G3r, labelled "0.6M, G2 not run".
