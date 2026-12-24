# V6 Session 4 — pre-registration (written 2026-12-17 ~19:05 EST, before any training run that produces held-out numbers; only 4–6-step smoke runs and timing preceded it)

Window: 18:40 Dec 17 → 08:40 Dec 18 (EST); enforced by the supervisor (hard deadline 08:25 for launching / graceful stop 08:30).

## Unchanged from sessions 2–3
Partitions `v6split1` (train/dev only; confirm and final are refused by `rep/views.py::load_records` and never read). Units, adequacy (>=20 scene groups), metrics (view-level pixel AbsRel at the 2048 cached GT pixels, raw), family aggregate = geometric mean of AbsRel_model/AbsRel_T0 over adequately sampled held-out families, cluster bootstrap, and the **development gate G (criteria 1–7) are exactly those of `session2/PREREGISTRATION.md`; they are not modified.** Criterion 6 (>=3 seeds) and 7 (ViT-L and FoundationGeo) are evaluated only for candidates that pass 1–5 ("larger-model experiments require positive held-out evidence"); otherwise reported "not run".
Train/dev cohorts have been examined repeatedly in sessions 1–3: nothing from them is independent confirmation.

## Models (ViT-B MoGe-2 `A.vitb`, sha256 16b8110e…; fp32, MPS; 1800 tokens; short side 384 — identical to the T0 cache, verified bit-exact)
Depth: D(u) = (z(u)+t) · exp(log_s_cls + g) · exp(l(u)); t, f from the unchanged MoGe LM solver (detached), g and zero-mean l(u) from a dense decoder on neck levels 0–2 (identity: zero-initialised outputs).
- T0 foundation (cached). T1 previous pooled-feature ERM head (session-2 LOFO outputs, 3-seed mean; historical control). Constant = train-fold constant log-scale (recomputed on the same fit set).
- A / T2: frozen encoder+neck+heads, trainable dense decoder (152 k params).
- B / T2b: T2 + identity residual adapters on neck levels 0–2 feeding point/mask heads (+103 k).
- C / T3: T2 + LoRA r=8 on qkv/proj/fc1/fc2 of the last 4 encoder blocks (+393 k).
- D / T3u: T2 + full fine-tuning of the last 2 encoder blocks (14.2 M, lr 2e-5).
- E / T4a: T3 + camera-aware point-map loss with the TRUE intrinsics; T4b: T3 + original/crop metric-depth consistency; T4 = both.
- F / T5: T4 + auxiliary focal head (supervision only; never used for depth).
- G: valid cross-view supervision with pose: audited (no poses/extrinsics are retained in the cohort, no downloads allowed) → only the crop pair (same camera centre, different intrinsics) is used; reported as such.
Losses: L = L_metric(log-L1, both U and K solves) + 0.5 L_rel (scale-invariant log) + 0.1 mean l² + 1.0 L_distill (teacher = adapters off/frozen copy; neck levels 0–2 + class token) [+ 1.0 L_pts] [+ 0.5 L_cons] [+ 0.5 L_cam].
Optimiser (declared, NOT tuned): AdamW wd 0.01, lr 1e-3 decoder/adapters, 3e-4 LoRA, 2e-5 unfrozen blocks, warm-up 10 steps, cosine to 10 %, grad-clip 1.0, 8 views per optimizer step (4 original+crop pairs when L_cons is on), 4,096 GT pixels per view, family-balanced → group-balanced → view-uniform sampling, seed 0 unless stated. Final-step weights are used (no checkpoint selection on held-out data; the "best" checkpoint is chosen on held-in monitor groups only and is not the reported model).

## Stages and decision rules
- **S1 screening** (150 steps = 1,200 views; fits: arkit_ipad fold, av2_ring fold; eval on a fixed 200-view stable subset of the held-out family, identical across arms). Arms T2, T2b, T3, T3u.
  *Promising* ⇔ on BOTH folds: rel_U < 0 (point), rel_K ≤ +2 %, scalar-aligned AbsRel (rel_aligned_U) ≤ +3 % and affine/geometry drift not catastrophic (rel_si_geom_U ≤ +10 %). Best arch = lowest mean rel_U among promising.
- **S2 camera-aware mechanisms** (same folds/budget) on the best S1 architecture if T3-type; T4a, T4b, T5. A mechanism "helps" if mean rel_U over the two folds improves by ≥ 1 pp absolute vs the same architecture without it.
- **S3 LOFO-5** (5 adequate families, full held-out evaluation, 600 steps, seed 0) for the best candidate(s) (max 2), plus one in-distribution run (train bucket of all families → dev) of the same recipe to separate domain-specific fine-tuning from transferable metric representation: domain-specific part of a family's gain = in-distribution gain − LOFO gain on the same dev views.
- **S4 depth of training** on one fold for the best candidate (1,500 steps) to describe saturation/overfitting (curves come from monitors every 100 steps; LR schedule differs from S3, noted).
- **S5 replication** only if S3 aggregate point estimate ≤ −5 % AND beats constant and T1: seeds 1, 2 (LOFO-5), then LODO (4 datasets). If S3 aggregate > −5 % or any adequate family > +5 % worse, the mechanism is reported as FAILED at the budget tested and S5 is not run.
- ViT-L / FoundationGeo transfer only if gate criteria 1–5 pass on ViT-B seed 0 and S5 replicates; a smoke test would not count.
- If no S1 arm is promising: run the S4-type scaling check on one arm (T3, arkit fold, 600 steps) to see whether more training changes the verdict, then write the negative report.

## Measurements recorded for every run
Training/monitor AbsRel (U and K), aligned AbsRel, scale-invariant relative-geometry error, focal error of the solver (and aux head), per-family relative change and worst family on monitor groups held out of fitting, gradient norms by module group, parameter update ratios (every 10 steps), lr, images processed, optimizer updates, effective batch, throughput, MPS/RSS memory, swap, non-finite counts, adapted-vs-pretrained drift (neck relative MSE/cosine; median-removed log-z drift). Full-map (all valid GT pixels) + affine-aligned/geometry metrics on the 12-views-per-family dev subset for retained candidates.

## Disclosed limitations known before running
Single seed in screening; screening subsets of 200 views (bootstrap CI wide); monitor groups are sampled from the fit families (not held-out units); sparse AV2 LiDAR GT; label-offset differences between datasets (session-2 §E) cannot be learned from images and cap what any model can show.

## Addendum 1 (19:06, before any held-out result): regime-specific decoder outputs
The first decoder had one (g, l) output shared by the U and K solves; a 50-step monitor on fit-family groups (not the held-out family) showed U −11 % / K +9 %, i.e. a regime-blind correction cannot serve both. The decoder now has separate U and K output channels (the regime selects the output; no camera numbers or regime flag enter the decoder). Aborted partial run kept in `aborted/`. S1 restarted from scratch with this design; all other preregistered items unchanged.

## Addendum 2 (19:20; after S1 T2/ARKit result was seen — disclosed): offset-robust supervision arm
Observed (S1 T2, ARKit fold, 200-view subset): U +110 % [+88,+134], K +66 %; T1 on the same fold +77 %. The decoder applied a mean correction of +0.19 log (training-family monitor mean +0.07) on ARKit where the oracle is +0.01; within-family corr(applied, y*) = 0.12 (U), −0.07 (K); with the family-mean correction removed the image-level residual still worsens AbsRel by +7 % (U) / +18 % (K). This is the dataset-offset pathway of session 2 reproduced by a dense decoder.
To separate "supervision quality (dataset/label offsets)" from "architecture" a *diagnostic arm* is added (pre-declared here, run after S1, not used to rank S1 candidates): `T2o` (and `T3o` if justified) = same architecture, but the training loss uses log D + b_f, b_f = family-mean oracle log-scale computed from the FIT families only (constants, training-only; deployment applies no b_f). The decoder is thus trained on within-family deviations only. This is a fixed-effects design in a representation-learning setting (theory review §6E/H); it is not the session-2 pooled-feature head.
Also added: `transfer_diag` (applied correction vs oracle y*, re-centred AbsRel) as a standard diagnostic for every run (GT is used only to build y*; diagnostic-only).

## Addendum 3 (22:35; after all S1/S1o screening results and part of S1x were seen — disclosed)
S1 outcome: no arm is "promising" under the preregistered rule (every arm regresses on the ARKit fold). The S3 rule (LOFO-5 + in-distribution for promising candidates) is therefore NOT triggered. To still report the preregistered gate on all five adequate families (the owner asked for per-family generalisation tables and worst-family regression), the two least-harmful architectures, T3 (LoRA+decoder) and T3o (same, family-centred supervision), are evaluated as **S3i ("informational LOFO-5 at the screening budget")**: identical recipe (150 steps, seed 0); the ARKit and AV2 folds re-use the S1 checkpoints with the *entire* held-out family evaluated (`init_from`, fit-partition id verified); kv2, kv1, realsense folds are trained at the same budget. The selection of these two arms followed the S1 results, so S3i is exploratory and not a confirmation. Also queued: within-SUN sensor holdouts (`lofosun`) and in-distribution reference runs (S1i).

## Addendum 4 (03:30; after S1, S1o, S1x, S1i, S1s, S3i, S3l results — disclosed)
S2 (camera-aware, preregistered: run T4 on both folds when nothing is promising) is running on plain T3. Because family-centred supervision (T3o) is the least harmful base (S3i: aggregate = constant), two further mechanism-isolation arms are added on it: `T4o` = T3o + camera-aware point-map loss + crop consistency (S2b), `T5o` = T4o + auxiliary focal head (S2c), both folds, 150 steps. The preregistered S4 scaling check is run with T3o (600 steps, ARKit fold) instead of T2+T3, as T3o is the best-behaved architecture; no other change. These additions follow seeing S1/S3i outcomes and are exploratory.
