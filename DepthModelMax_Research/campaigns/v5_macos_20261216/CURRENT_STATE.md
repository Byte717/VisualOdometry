# CURRENT STATE — campaign v5_macos_20261216 (session 1 COMPLETE)

Updated 2026-12-16 20:35. Status: all planned experiments D000–D009 executed; report written (`INVESTIGATION_REPORT.md`, rebuilt by `src/make_tables.py && src/build_report.py` from `src/report_template.md`).

## Resume checklist
- Environment: `source /Users/Shared/Code/Globals/globalEnv/bin/activate`; no packages were installed/changed. MoGe/utils3d pinned sources are in `third_party/` (added to sys.path by `depthModelMax/v5/backend.py::add_pinned_moge`).
- Code: commit `ca4328a` = snapshot of code identity 513aec99a38a1095; campaign code in commit 327f17d (code identity now 901f997b10503270 = 513aec99… + 4 additive modules). `DepthModelMax_Research/` is untracked by design.
- Tests: `python -m pytest -p no:cacheprovider depthModelMax/v5/tests` -> 63 pass.
- Data: `.scratch/v5_macos_20261216/cohort/` (645 MB, retained deliberately; 200 images). Archives and source clones deleted. Ledger: 2,437,784,663 bytes downloaded, peak scratch ~3.0 GB.
- No background jobs are running. No checkpoints were created.

## Key results (details in the report)
- V5 ViT-L adaptation leaves geometry unchanged (aligned -0.06 %..0 %); delta_g uncorrelated with oracle (r -0.06/-0.10); raw AbsRel +1.7 %..+6.5 % (unknown), +5.9 %..+10 % (known).
- Oracle per-image scalar: composite AbsRel 0.1186 -> 0.0417. Prior-only corrections recover <= 13 %.
- Focal estimate -> depth scale elasticity 0.74-0.87; DIODE focal biased low 19 %/11 %; camera features unused by the heads.
- LM focal/shift solver fails on large positive shift (synthetic); constrained solver in `depthModelMax/v5/geometry.py` fixes it; no failure on real local checkpoints.
- Tokens: <= 0.6 % mean scale effect, <= 2.3 % shape.
- Loss: relative SmoothL1 optimum is -sigma^2 (Bayes-optimal for AbsRel), not the KITTI regression cause.

## Open
See report §L and NEXT_EXPERIMENTS.md.
