# Research journal — session 4 (metric representation learning)

## 2026-12-17 18:40–19:10
- Read AGENTS.md, three V6 reports, CURRENT_STATE/NEXT_EXPERIMENTS, theory review (§1, §6H). Verified environment: M-series, 32 GiB, torch 2.8, MPS ok. Ledger untouched (17,281,869,330 B); no downloads in this session.
- Implementation (`depthModelMax/v6/rep/`, additive, committed): LoRA (identity init), dense metric decoder on MoGe-2 neck levels 0-2, neck residual adapters, partial unfreeze, losses (log-L1 metric, scale-invariant relative, feature distillation, camera-aware point-map loss with true intrinsics, crop consistency, aux focal), resumable trainer, cached-pixel evaluator.
- Numerical checks: identity-initialised T2/T3 reproduce the T0 cache bit-exactly (max |ΔlogD| = 0.0 on 24 views, U and K); adapters-off reproduces the frozen encoder; bilinear sampler = F.interpolate(1e-7); 16 unit/integration tests pass; zero-init decoder gives g=l=0.
- Throughput/memory (MPS fp32, 384x512 input, 1800 tokens, 8 views/step): T2 2.8 s/step 2.1 GB; T2b 5.3 s 3.2 GB; T3 6.5 s 4.3 GB; T3u 5.8 s 4.7 GB; T4 (points grad + checkpointing + pairs) 7.9 s 7.6 GB. Backprop through the full network is practical locally; no blocker.
- Design error found and fixed before any held-out result: shared U/K decoder output (see PREREGISTRATION Addendum 1, `aborted/README.md`).
- Audit G (valid cross-view supervision with pose): AV2 poses/extrinsics and ARKit/TUM trajectories were read only during acquisition and not retained (manifests contain K, depth, timestamps only); re-fetching AV2 calibration/poses (a few MB) is a download and needs authorisation. Only same-camera-centre crop pairs are available → used as the cross-view consistency (T4b).
- Supervisor started 19:06 (detached). S1 screening queue running.

## 2026-12-17 19:10 → 2026-12-18 06:55 (overnight campaign; details in V6_REPRESENTATION_LEARNING_REPORT.md)
- 40 runs completed, 0 failures, 0 non-finite steps; supervisor 19:06-06:41. S1 screening (T2,T2b,T3,T3u x ARKit/AV2): all regress on held-out ARKit (+74..+115 % U). Offset-robust diagnostics (T2o/T3o), within-SUN holdouts, in-distribution references, seeds, LOFO-5 for T3 (+8.3 % U) and T3o (-3.9 % = constant), SUN LODO, camera-aware T4/T4o/T5o (worse), 600-step scaling (saturation, no held-out gain).
- Verdict: negative; no GPU pilot / larger model recommended. Report written 06:55; checkpoints pruned (67 MB retained, manifest with SHA-256); state files updated.
