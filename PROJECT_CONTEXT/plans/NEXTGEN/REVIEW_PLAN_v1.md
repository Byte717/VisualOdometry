# Adversarial review of NEXTGEN PLAN v1 (PCED), 2026-12-28

I read the plan in full and the other inputs where relevant. I ran and downloaded nothing. Numbers come from the cited files; "est." marks my own estimates. Unless stated otherwise: size error, U, whole photos (W), the six X37 sets [E].

**Verdict: go with changes.** The plan asks the team's open question §4#3 (is per-view scale learnable?), which is worth answering. Four things are wrong with it as written:
- the win condition is not honest and the final test has too little power for it;
- the arms cannot see effects of the expected size;
- the dev tier ranks on the regime where C1 failed;
- P1 builds the costliest part (a full DDP trainer) before the cheapest decisive test has run.

## Ranked changes (by effect on the expected outcome)
1. **Decide H1 first, cheaply (§4).**
   - Reuse C1's GPU-proven scale-branch code.
   - Replace its ground truth on 2,295 places with teacher-consensus scale on about 50k web photos.
   - Cost: about 40 GPU-h; the labels are reused later.
   - Stop if the slope on places it never saw stays near C1's .11. Training more weights on the same per-photo target cannot add information.
2. **Rewrite the win condition (§1).**
   - Evidence comes from the fresh test only.
   - Use an intersection-union test against each comparator, with a margin and a power analysis.
   - Add size-matched comparators: Depth Pro 2 S/B, UniK3D-B, UniDepthV2-B, MoGe-2 B/S.
   - Pre-register a fallback: non-inferiority to MetricAnything.
3. **Fix the dev tier (§3).**
   - Do not rank on held-out sites of training families (C1: slope .48 there, .11 elsewhere).
   - Rank on whole families that no teacher saw, plus one indoor fresh-on-disk set.
4. **Redesign the arms (§3).**
   - Drop H3 for scale.
   - Run H2 × H4 as a factorial on the same EXIF photos.
   - Use paired contrasts, at least 2 seeds, and a pre-computed minimum detectable effect.
   - Run H5 at matched optimiser steps.
5. **Fix storage (§4).** P4 at 1M photos needs about 3 TB against a 1.5 TB cap. Store scalars plus one fused map, and keep images at 1024 px.
6. **Ask about Depth Pro 2 now.** Without it as a teacher (the plan's default), the ceiling is .089, not .083. Re-derive the bar from that.

## 1. Win condition and fairness
- **Exposed sets.** RULES §3 says they "can reject or limit a claim, never establish it". The seven sets also chose the teachers and the constant, and X13 counted 193 logged looks at them. Recast claim (a) as a pre-registered limiting check: no comparator ahead with CI > 0.
- **Sets as the sample.** With 7 sets, a sign test needs 7 of 7 wins (p = .008); 6 of 7 gives .0625. That requires beating MetricAnything on DDAD, its own training set. Report win counts as description only.
- **Interval calibration.** Place-redraw intervals are too narrow (X29c: swap-null error 17.2% against 5%). Validate the claim's interval method against a swap null before the freeze.
- **Fresh test power.** SYNS plus New England gives about 85–117 outdoor places. A 5% gap needs 71–502 places (assumed spread) or 300–2,983 (measured spread) (dc§5#4). The target of ≲ .100 against .105 is exactly a 5% margin. Pre-register:
  - superiority over MoGe-2 L + constant and over every size-matched model;
  - non-inferiority, at margin δ set by the power analysis, to MetricAnything and to Depth Pro 2 H.
- **Indoor final.** Ask the owner early for Realsee3D. Homes are the student's main gap, and an outdoor-only final cannot support "beats the major models".
- **Feeding and tokens.** W as primary is defensible, because the cut leaks the true K through the loader's rotation (X16). But MetricAnything's lead over MoGe-2 + constant depends on feeding (X16, 191 photos uncropped: −10.2 [−25.6, 2.4]). Freeze each competitor at the makers' or X22 default, choose the student's tokens on dev only, and sweep tokens for all (X25 effects of about 3% are as large as the margin).
- **K track.** With K the ensemble is not shown to beat Depth Pro 2 H (.074 vs .071), so the student will lose there. The title must say "camera unknown".
- **Depth Pro 2 H.** Its U control failed on iBims-1. Repair it before P5, or exclude it from the claim by name.
- **Comparator list.** Freeze the list and a cutoff date. Models that need K (DA3METRIC, MetricAnything-DepthMap) go to the K track. Check OmniPoint and DAGE.
- **Teacher overlap.** MetricAnything trained on DDAD and Virtual KITTI, and the student inherits that. Report with and without DDAD and KITTI.
- **Missing controls:**
  - MoGe-2 B + a constant fitted on the pseudo-labels;
  - MetricAnything + constant;
  - an equal-log average of two public B models.
- **The "80%" does not follow from the plan's numbers.**
  - Reaching .100 keeps 59% of the ensemble's lead over MoGe-2 L.
  - From an estimated B start of .140–.143 (from .159/.141 cut and X34b's 1.149×), it closes 71% of the B-to-ensemble gap with Depth Pro 2 and **79%** without (.089).
  - The B start has never been measured on W in U. Measure it in P0.

## 2. Plausibility (my odds)
- **MetricAnything, the existence proof, points the other way.** With about 20M images, ViT-L and a prompt-conditioned teacher, it gained 15% over MoGe-2 L (.124 → .105). The student needs 19% over L, from a start about 13% worse, with 1/3 the capacity and 0.5–5% of the images.
- **The B-to-L gap in U persists across three families** trained on 10–55M frames (DIMED δ1 w/o K):

  | Family | B | L |
  |---|---:|---:|
  | Depth Pro 2 | .735 | .812 |
  | MoGe-2 | .697 | .769 |
  | UniK3D | .746 | .818 |

- **Prior results.**
  - Depth Anything 3, YOLO26-depth and LightlyTrain students all stay below their teachers.
  - Distill Any Depth beats its teacher only on aligned relative depth.
  - C1's slope was .11 on places it never saw.
  - X13 gave 2–3% for replacing the ensemble, at a looser bar.
- **Odds.**

  | Outcome | Odds |
  |---|---:|
  | P2 passes (after at most one recipe fix) | 70% |
  | **G1 as written** | **12%** |
  | **Final claim as written** | **2–3%** (1–2% without Depth Pro 2) |
  | Beats every size-matched public model, U | ≈ 45% |
  | Beats MoGe-2 L + constant on fresh, CI > 0 | ≈ 20% |
  | Non-inferior to MetricAnything at δ = 5% | ≈ 15% |

## 3. Hypotheses, power and the dev tier
- **H2 misreads its evidence.** R3 distillation-2 (10.3%) is an inference-time ceiling for halving the focal error. Its own caveat: it "does not show that a student can halve the focal error". It supports H4, not K-mode targets.
- **K-mode labels inherit unexplained K harms.** The ensemble with K is +152–166% worse on RELLIS-3D and +31% on HAMMER. MetricAnything K is no better than U (.106 vs .105).
- **EXIF is noisy.** Crops, edits and phone focal35 values all corrupt it. Depth Pro 2 needed about 92M photos. Open Images has no EXIF. Whether YFCC's S3 copies keep their resolution and EXIF access is [UNVERIFIED]; check it in P0.
- **H2 and H4 are confounded.** K targets pay off only if the student also infers focal. Run 2×2 (U/K targets × EXIF/teacher focal supervision) on the same photos.
- **H2's expected effect is small.** Targets improve about 11% (.083 → .074), so the student may gain est. 2–5%. That is below one-seed noise, and "not shown" would not count as a kill (PA1).
- **H4 has a strong direct measure:** |ln f_pred/f_true| on dev with true K, against the ensemble's .070 and MetricAnything's .077.
- **H3 for scale is nearly vacuous.** Under a squared log loss, a random teacher per step has the same expected gradient as the consensus target: the minimiser is the mean log scale, which is the equal-log ensemble. Only variance or robust losses differ. Fix scale to the consensus.
- **H5 and G1's "+3% at 100k".** These need matched optimiser steps (C1 memorised places through repeats), paired per-photo contrasts and at least 2 seeds. A single-seed 3% sits inside X13's ±3% noise.
- **Dev legitimacy.**
  - On held-out sites of training families the teachers' labels are memory, so they reward C1's failure mode. Report them; do not rank on them.
  - Rank on families that no teacher saw: PanoInfinigen and Infinigen2 as one family, CARLA, ORAD-3D. OctoSense needs a ruling (D27).
  - Use Gate-1 (about 70 place units) once whole-photo panels exist; the raw sources must be located first.
  - Designate InSpaceType (88 environments, open) as indoor dev, in writing.
  - Size every mark with a planted power control.

## 4. Engineering and budget
- **P3 (120 GPU-h) is tight.**
  - Labels: 100k photos × 5 teachers × .35 s ≈ 49 GPU-h. K is nearly free for MoGe-like models (X22).
  - Training: about 10 arms × 5 epochs at est. 30 img/s/GPU ≈ 46 GPU-h.
  - That leaves no seeds and no reruns. Pay for seeds by cutting arms.
- **P4 at 1M breaks storage.**
  - Labels at 512 px fp16 plus a mask are about 0.5 MB per teacher-mode, so 2.5–3.5 TB in total.
  - Images at 1600 px add about 0.7 TB.
  - Caps: 1.5 TB in total; ilab1 had 776 GB free.
  - Store per-teacher scalars (log-scale, focal, quantiles) plus one fused map, keep images at 1024 px, and cap P4 at 400k.
  - Labelling 1M photos alone costs about 490 GPU-h.
- **Cluster limits.** At most 4 GPUs per job and 2 jobs, so DDP is at most 4-way. 1,000 GPU-h is more than 5 days of the whole node, and realistically 2–3 weeks.
- **Untested trainer.** The trainer has never run on CUDA. P2(a)'s ±2% is weaker than the dev noise. Add the X34c F-probe: RMS log change ≤ 1e-3 after 50 self-distillation steps, fp32 master weights, batch ≥ 32.
- **Cheapest decisive first experiment (about 40 GPU-h, after P0).**
  - Model: a scale path on MoGe-2 B with frozen geometry, using a ViT-S tower (+22M, 126M in total) or recipe v4. No map storage is needed.
  - Arms, 2 seeds each:
    - (a) ground truth on C1 photos;
    - (b) teacher consensus on the same photos;
    - (c) consensus on about 50k Open Images photos, one per photographer;
    - (d) (b)+(c).
  - Reading: (b) vs (a) gives the label effect; (c) vs (b) gives the diversity effect.
  - **Pass:** (c) has slope ≥ .35 on places it never saw, and beats B + constant by ≥ 5% on ranked dev with CI > 0.
  - **Kill:** slope ≤ .15.

## 5. Leakage and integrity
- **Filtering web photos.**
  - GPS exclusion where YFCC has GPS: Karlsruhe, ETH Zürich, TUM Munich, NYC, Southampton (40 km), the New England plots, Vienna, Oxford.
  - Keyword filters.
  - Feature near-copy search against exposed photos only.
- **phash on fresh photos.** SHARD_FORMAT computes phash on fresh RGB. That needs a written ruling; until then, protect fresh sets by name and GPS only.
- **Missing owner decisions in §6:** approval of the Open Images and YFCC downloads, and acceptance of the residual leak risk.
- **Pre-register:**
  - comparators: weights sha, tokens, feeding and a cutoff date;
  - the teacher set and fusion rule;
  - the checkpoint rule: fixed step plus EMA;
  - the seed rule: mean over seeds or one designated seed, never the best seed or a seed ensemble;
  - dev roles and minimum detectable effects;
  - the statistics: intersection-union test, margin δ, calibrated intervals;
  - the New England crop FOVs (a synthetic camera that every model's focal guess will see);
  - fit checks on sacrificed scenes, then one run and a blind recount;
  - how failures are handled.

## 6. Novelty
- **Not new.**
  - Privileged-information metric distillation: MetricAnything (a sparse-prompt teacher labels for an RGB-only student). A privileged camera is a different privilege, not a different method.
  - An EXIF-trained focal net: Depth Pro 2.
  - Factorised shape and scale from different teachers: YOLO26-depth.
  - Random teacher selection: Distill Any Depth.
- **New but incremental:** multi-teacher *metric* ensemble distillation, which the scan did not find.
- **Publishable even if the student only ties:**
  - A powered study of how much of a public ensemble's metric-scale lead can be distilled into 1/3 the size, over photos × places, with transfer slopes, the trivial-baseline control, W/cut and U/K.
  - Crop/zoom consistency. Teachers follow a 1.5× zoom by only 62–112% (E020); a student trained on geometrically consistent crops should reach about 100%.
  - "A ViT-B ties MetricAnything on fresh places", as an efficiency result.

## 7. Missed alternatives
- **A scale-path-only student (§4).**
  - Shape stays the makers', so it cannot be harmed.
  - Storage falls by about 1000×.
  - The code is GPU-proven.
  - Shape is near-saturated (aligned δ1 ≥ .92 at ViT-S), so the size-error and raw-AbsRel claims barely need map distillation.
- **From the team's untested list (§4):**
  - #4: count EXIF tags on 50–200 owner photos (0 GPU) before investing in H2/H4.
  - #8: a 48-bin categorical or compatibility scale head trained on the teachers' spread, as one cheap arm (AGENTS §5's mandate; keep distribution and compatibility apart).
  - #1: truth-vs-truth bounds how far any sub-10% final gap can be trusted.
- **Size limit.** The plan's 0.40× is stricter than the owner's working 0.75×. Allow a B + S two-tower model if the decisive test favours a separate scale tower.
