# RULES — V5 macOS investigation campaign (v5_macos_20261216)

Persisted from the user's campaign prompt ("DepthModelMax V5 — Experimental Investigation and Root-Cause Research").
This is a faithful condensation (all constraints and deliverables retained, wording shortened). Repository-level rules are in `/AGENTS.md`.

## Role
Autonomous ML researcher / mathematician / software engineer in the VisualOdometry repo. Execution task, not planning. Goal: obtain informative numerical evidence so a later agent can design a substantially improved DepthModelMax V5. Do not prematurely commit to a new architecture. Scope: generic single-image monocular metric depth only (no SLAM, VO, flow, pose).

## 1. Existing knowledge
Read first: AGENTS.md, V5_RECONNAISSANCE.md, depthModelMax/v5/README.md, RELATED_WORK.md. Treat reconnaissance as the starting point; do not redo the whole history. Verify findings only when they directly affect an experiment.
Key claims: 9,784 checksums pass; 47 CPU tests pass; original V5 selected model +28.7% five-domain raw AbsRel vs MoGe-2 ViT-L; decoder adaptation KITTI AbsRel 0.1128→0.1472 (+30.52%); KITTI aligned AbsRel ≈0.0489 unchanged; global metric scale is the principal weakness, sign differs across domains; V4-A1 good on KITTI, poor on ETH3D; prior selection used small confirmation cohorts for ranking; known-camera collapses and invalid solver outputs in some historical models; original V5 ViT-L trained at 2,400 tokens, evaluated at 1,800/3,600 (follow-up matched 1,800); original V5 winner weights not in archive; full-window implementation (code identity 513aec99a38a1095) is in working tree/archived source, not HEAD.

## 2. Machine / operating constraints
Apple M5 MacBook, 32 GiB unified memory, Python 3.9.6, torch 2.8.0, MPS available.
- Every independent Python shell: `source /Users/Shared/Code/Globals/globalEnv/bin/activate`.
- No new virtualenv; no system Python for research; no upgrades of Python/torch/numpy/major deps without authorization; install only necessary, compatible, reviewed deps.
- Prefer existing local checkpoints/caches; no duplicate model downloads. No remote GPU, no paid cloud. Do not read credential files (Globals/apikeys.txt, github-recovery-codes.txt) or unrelated personal data.
- One compute-heavy workload at a time. Start batch-one FP32. MPS when beneficial/supported; CPU fallback when mathematically valid. Never disable memory safety. Stop/reduce on sustained memory pressure or swapping. Explicit step/sample/runtime limits for every job.

## 3. Token efficiency
Local scripts aggregate CSV/JSON/JSONL; no huge logs in context; read targeted functions; store evidence on disk; concise summaries; do not repeat unchanged inspections; no additional paid agents. After context compaction recover from persistent campaign state. Completion is by measured scientific progress, not elapsed time.

## 4. Persistent infrastructure (this directory)
RULES.md, CURRENT_STATE.md, RESEARCH_JOURNAL.md, NEXT_EXPERIMENTS.md, results.csv, events.jsonl, download_ledger.json, experiments/, logs/, figures/, manifests/, checkpoints/, session_reports/. Unique experiment IDs D001, D002, …. Per experiment record: hypothesis, exact source identity, command, model+checkpoint hash, dataset+sample IDs, protocol, seed, config, aggregate and per-image metrics, runtime+memory, errors/failures, conclusions, remaining uncertainties. Save incrementally. CURRENT_STATE.md must let another agent resume without the conversation.

## 5. Strict 30 GB data limit
Cumulative new downloaded bytes AND peak additional temp storage each < 30,000,000,000 bytes; 25 GB working ceiling. Scratch: DepthModelMax_Research/.scratch/v5_macos_20261216/. Count archives, extractions, intermediates, model downloads, feature caches, temp checkpoints. Existing research artifacts excluded. Before downloading: check for existing equivalents, verify source+licence, estimate download+extracted size, check disk, set a byte limit, record in ledger. Prefer selective subsets/individual samples; no full training datasets. After each experiment verify results before deleting temp data. Never delete pre-existing user data, historical models, archived evidence, existing checkpoints.

## 6. Repository and runtime blockers
Inspect AGENTS.md and git first. Consolidate duplicate/contradictory AGENTS.md (the old "MacBook is for editing only" restriction) while preserving: shared Python env, entry-point template, SSH deployment lessons, historical model protections, scientific integrity. Explicitly authorize bounded local experiments for this campaign. Verify code identity 513aec99a38a1095. Preserve uncommitted/untracked V5 source via recoverable snapshot or scoped local commit; never reset/clean/indiscriminately stage the research archive; do not push. Resolve missing `moge` and `utils3d` using the pinned MoGe source identity (moge @74fbce054ebed49800de42d0ad0e83495065719a, utils3d_moge @62f09d58509485564e24d5d9f6aac9ee9ebc0c37); check compatibility with the existing env before install; record dependency changes. Implement minimal device-agnostic infrastructure (device/precision selection, synchronize, timing, memory reporting, checkpoint loading, CPU fallback), keep CUDA behaviour, do not port the remote scheduler. Do not modify historical V2/V3/V4 implementations (use V5 wrappers or separately tested additions).

## 7. Local inference
Checkpoints: pretrained MoGe-2 ViT-B, ViT-L (A.vitl), V4-A1, vitl.scale.s1, vitl.decoder.w0411 (others only if relevant). Weight-only loading. Synthetic smoke tests first, then real images. Record output dims, valid coverage, depth range, NaN/Inf counts, CPU-vs-MPS agreement, runtime, memory, checkpoint compatibility. Run existing tests, add backend regression tests. Document exact errors if a model cannot run. Synthetic success ≠ real accuracy.

## 8. Diagnostic cohort
Real labeled images: NYU, DIODE indoor, DIODE outdoor, KITTI, ETH3D. Use archived manifests where possible. ~10–20 images/domain initially, expand to 30–50 if feasible; multiple scenes. Diagnostic only (historical benchmarks exposed), not generalization proof. Identical images/masks/depth limits/conventions across models. Known and unknown intrinsics separately. Planar Z-depth ≠ Euclidean. Record every sample ID. Investigate fresh indoor/outdoor datasets for the next campaign (access, scene IDs, licence, depth convention, selective download). Do not access/evaluate a future locked final cohort.

## 9–16. Experiments
- D001 baseline reproduction (ViT-L, ViT-B, V4-A1, V5 scale ref, V5 decoder ref): AbsRel, SqRel, RMSE, MAE, δ1-3, aligned AbsRel, scale bias, edge metrics, coverage, failures, runtime; compare with archived evidence; distinguish exact reproduction from subset diagnostic.
- D002 (highest priority) scale-error decomposition: D_pred = D_base·exp(δ_global + c_local(u)). Extract base scale, base point map geometry, focal, shift, global correction, effective local correction, final depth, mask, GT. Compute scale ratios, log bias, raw/median-aligned/best-scalar AbsRel, error after removing global/local correction, alternative component combinations; derive optimal scalar for AbsRel, squared error, log error; verify numerically; separate metric-scale, geometry, focal, shift, and V5-correction errors by controlled interventions. Oracle scale is diagnostic only.
- D003 camera/geometry solver: negative focal / nonpositive depth; inspect normalization, focal/shift recovery, resizing, principal point, masks, reconstruction; synthetic inputs with known focal/shift under correct/missing/perturbed camera, noisy points, degenerate geometry, sparse masks; vary solver camera vs calibration-head camera features independently; solver failure vs learned calibration failure; state limits if historical failing weights are unavailable; minimal mathematically justified repair with before/after; no mere clamping.
- D004 token sensitivity (1800/2400/3600) on same checkpoints/images: raw, aligned, scale, focal, shift, boundary, runtime, memory; expand only if differences appear; original mismatch and later matched campaign are separate.
- D005 boundary/local geometry attribution: raw vs aligned edge metrics across pretrained, scale-only, decoder, V4-A1; discontinuities, near/far, low-texture, thin structures, relative depth, normals; representative examples (accurate geometry wrong scale, wrong geometry, invalid, V5 improves, V5 damages); consistent visual ranges.
- D006 loss mathematics: relative-error SmoothL1 vs AbsRel, |log|, Huber log, squared log, robust scale targets; define variables, losses and gradients wrt log-scale correction; symmetric under/over-estimation; bias toward smaller depths; optimal prediction vs target distribution; sparse-mask bias; per-image/scene supervision weight; centering on actual evaluated mask; numerical + plots; do not claim symmetric log loss improves AbsRel.
- D007 predictability of scale error from compact image-level features (scale, focal, shift, depth quantiles, coverage, geometry stats, resolution, camera availability, pooled encoder features, head outputs); correlations, residuals, domain behaviour; scene-disjoint validation; exploratory only on exposed data; no deployable model optimization on historical reserved benchmarks.
- D008 distributional scale feasibility: distribution over log-scale; empirical oracle distributions; widths; multimodality; bins/support/out-of-support; E[scale] vs exp E[log] vs median vs mode vs AbsRel-optimal decision rule; uncertainty for conservative correction/abstention; between-image multimodality ≠ single-image ambiguity; no novelty/performance claims; recommendation.
## 17. Methodology repair
Inspect confirmation-based ranking (followup.py::select, followup_window.py::shortlist). Implement/propose tested selection that separates training / development ranking / independent confirmation / locked final; confirmation and final cannot influence ranking; add tests; handle duplicate checkpoints, scene overlap, synthetic clones, near-duplicates. Historical records unchanged. Document how to avoid the 531-window problem.
## 18. Priorities
1 runtime, 2 baselines, 3 scale decomposition, 4 camera/solver, 5 loss math, 6 feature predictability, 7 token sensitivity, 8 boundaries, 9 distributional feasibility, 10 evaluation methodology. Adapt order to evidence; continue if blocked; no repeated failing retries; reduce cohort if costly; no padding. Do not modify production V5 architecture.
## 19–20. Outputs
Machine-readable summaries for: model×domain baselines, raw vs aligned, oracle scale, per-image scale targets/bias, component interventions, camera perturbation/solver, token sensitivity, aligned boundary, loss comparisons, feature predictability, distributional estimators, runtime/memory, invalid counts, failed/blocked experiments. Real measurements only; unavailable → state why. Figures (raw vs aligned, scale distributions, error vs depth, global vs oracle correction, focal/shift sensitivity, loss/gradient curves, token sensitivity, boundary attribution, feature correlations, depth/error maps) with underlying data saved. Final report INVESTIGATION_REPORT.md with sections A–L (executive summary; runtime & repo state; methodology; complete numerical results; mathematical analysis; root causes [confirmed / strongly supported / plausible / unresolved]; architecture assessment; ranked recommended fixes with evidence/math/files/implementation/data/ablations/success criteria/failure modes; next-session experiment matrix; distributional assessment; reproducibility & cleanup; remaining blockers).
## 21. Completion
Save report; aggregate+per-image results; verify logs/manifests; preserve source changes and Lambda archive; clean campaign-owned downloads after verifying results; document retained data; update CURRENT_STATE.md and NEXT_EXPERIMENTS.md; record failed/blocked experiments. Final response brief: report path, key numbers, blockers.

## VO-Depth session (owner messages, verbatim, recorded 2026-12-24)

Context: reasonedIdeas/REASONED_IDEAS.md Rounds 12-17; decisions D98-D99 in research_autonomy/DECISIONS.md.

- 2026-12-23: "ok so keep this in mind, but lets brainstrom ways that on the saem data, a smaller model could match the big boys. like imagine a architechure with more intelligence density, and however we can achieve that, we should try, distillation, weight pruning, etc. point is to have the model smaller in memory, if its smaller in compute even better. go get some ideas"
- 2026-12-23: "ok no quantize, this is not what we want to do, not research worthy, try more ideas"
- 2026-12-23: "also you are allowed to take elements of how the big boys did it,"
- 2026-12-23: "yo chalk bro im tryna MAKE something, not explore why the smaller models are bad 😭 also i never said it had to be tiny, like even if its 25% smaller itll do the trick"
- 2026-12-23: "ok once again, 25% minmum smaller, smaller if we can help it. once again why not combine the camera trickery of the models? like whys that not helping? whys looped layers not being considered for this?"
- 2026-12-23: "ok no lets keep it in our 1 file wipe it if u have to, and once again we aint tryna copy the architechture, dont use the name moge,"
- 2026-12-24: "Approve Mac phases"
- 2026-12-24: "delete the downloaded stuff after ok?"
- 2026-12-24: "Waive it"
- 2026-12-24: "ok lets find ways, dont stup until you find a way, be creative"
- 2026-12-24: "also info, if yoy need you may use this machine to run tests, just delete any data you downloaded afterward"
- 2026-12-24: "dont worry, we have time, no crunch here, just find working stuff"

