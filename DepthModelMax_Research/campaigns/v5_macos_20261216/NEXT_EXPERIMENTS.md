# Next experiments (handoff; see INVESTIGATION_REPORT.md §H, §I for rationale and success criteria)

Pre-conditions: read RULES.md, CURRENT_STATE.md, the report. Use `src/camp.py` helpers; cohort is in `.scratch/v5_macos_20261216/cohort` (diagnostic, exposed). Never rank with confirmation/final data (`depthModelMax/v5/selection.py`).

1. X1 — wire `depthModelMax/v5/geometry.py::recover_focal_shift_robust` as an optional `solver=` in `depth_from_output`/`geometry()`; re-run `src/d001_main.py` on the cohort and the synthetic suite (`src/d003_synthetic.py`); expect parity (<=1e-3 shift) on healthy cases, 100 % success on the large-shift cases.
2. X2 — FOV head on cached pooled features (CLS + neck mean, 2,048 floats/image). Needs >= 20 distinct cameras with intrinsics (the current cohort has 5). Acquire per-scene subsets (candidates: Argoverse 2 sensor logs via anonymous S3 HTTPS listing, TUM RGB-D sequences; verify licences first; ledger entry before any download).
3. X3 — scale head v2 on frozen A.vitl features: inputs [log s_m, log f_hat, t_hat, log-depth quantiles, CLS]; AbsRel-consistent loss + log-L1 auxiliary; scene-grouped CV; compare to zero / global constant / domain-mean / existing vitl.scale.s1. Success criteria in report §H2.
4. X4/X5 — uncertainty output / K-bin distribution head only after X3 shows corr(delta_g, oracle) >= 0.2 on development scenes. Use the e^{-y}-tilted-median (AbsRel-optimal) readout.
5. Unresolved cheap diagnostics: (a) FP16-on-CUDA vs FP32 for the failing-solver cases (needs Lambda), (b) re-run D004 with native protocol, (c) per-image archive cross-check for ETH3D/NYU/DIODE.
6. Do not reuse NYU/DIODE/KITTI/ETH3D/iBims/HAMMER/DDAD/GSO for claims.

## VO-Depth line (2026-12-27)
1. Finish VOD-E036 (1000-update heal of the width-pruned model) and apply H36a/H36b.
2. VOD-E035 is closed (negative). Do not spend more closed-form variants on teacher distance alone.
3. The open gap is shape against ground truth (H0 U oracle about 3 % above ViT-L on dev, +7 lp indoors on the confirmation reads). It needs GPU-scale training with ground-truth depth terms: see GPU_CONFIRMATION.md and reasonedIdeas/REASONED_IDEAS.md rounds 19-20.

## 2026-12-27 after VOD-E036
- E036: longer heal helps the width model a little (U -2.6 lp, shape -1.8 lp from u250 to u1000; flat in U and K raw after u500); still behind HYB221.
- Next: VOD-E037 (Amendment 37), heal HYB221 with ground-truth-corrected focal and scale targets. If it is not supported, Mac healing on the 132 train frames ends.

## 2026-12-27 after VOD-E037
- Mac healing on the 132 train frames is closed. No further Mac training run is queued.
- Next step needs the owner: a GPU run that heals HYB221 on many more images with real-depth supervision (GPU_CONFIRMATION.md is the evaluation plan for the untrained HYB221; a healed model is a new candidate and needs its own. The training side and a CUDA path in heal.py do not exist yet).
- Design points for that run (hypotheses from E037): supervise the student against GT itself, not teacher plus a teacher-measured correction; check focal and scale bias on full frames and on crops before choosing augmentation; re-centre the principal point of crops; rescale normals if u,v targets are rescaled; keep the teacher for shape only.
- Fresh confirmation of HYB221 itself: dev-estimate stays sealed for its own read.

## 2026-12-27 VOD-E038 handed over
- Waiting on the owner: bundle and start on the GPU machine (research_reset/hyb_gpu/CLAUDE.md). Gates G38a, c, d run first, then the download.
- After it: apply H38a-c and the candidate rule. A candidate gets one dev-estimate read and the benchmark gate (code for both not written). No candidate: record the negative result.
- Open code limits are listed in section 7 of the guide.
