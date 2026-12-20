# Next experiments (handoff; see INVESTIGATION_REPORT.md §H, §I for rationale and success criteria)

Pre-conditions: read RULES.md, CURRENT_STATE.md, the report. Use `src/camp.py` helpers; cohort is in `.scratch/v5_macos_20261216/cohort` (diagnostic, exposed). Never rank with confirmation/final data (`depthModelMax/v5/selection.py`).

1. X1 — wire `depthModelMax/v5/geometry.py::recover_focal_shift_robust` as an optional `solver=` in `depth_from_output`/`geometry()`; re-run `src/d001_main.py` on the cohort and the synthetic suite (`src/d003_synthetic.py`); expect parity (<=1e-3 shift) on healthy cases, 100 % success on the large-shift cases.
2. X2 — FOV head on cached pooled features (CLS + neck mean, 2,048 floats/image). Needs >= 20 distinct cameras with intrinsics (the current cohort has 5). Acquire per-scene subsets (candidates: Argoverse 2 sensor logs via anonymous S3 HTTPS listing, TUM RGB-D sequences; verify licences first; ledger entry before any download).
3. X3 — scale head v2 on frozen A.vitl features: inputs [log s_m, log f_hat, t_hat, log-depth quantiles, CLS]; AbsRel-consistent loss + log-L1 auxiliary; scene-grouped CV; compare to zero / global constant / domain-mean / existing vitl.scale.s1. Success criteria in report §H2.
4. X4/X5 — uncertainty output / K-bin distribution head only after X3 shows corr(delta_g, oracle) >= 0.2 on development scenes. Use the e^{-y}-tilted-median (AbsRel-optimal) readout.
5. Unresolved cheap diagnostics: (a) FP16-on-CUDA vs FP32 for the failing-solver cases (needs Lambda), (b) re-run D004 with native protocol, (c) per-image archive cross-check for ETH3D/NYU/DIODE.
6. Do not reuse NYU/DIODE/KITTI/ETH3D/iBims/HAMMER/DDAD/GSO for claims.
