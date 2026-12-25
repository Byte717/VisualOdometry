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

## VO-Depth Mac measurement session (2026-12-24, in progress)
Registered plan: experiments/VOD-PREREG.md, amendments 1–5 (dated; sha256 in events.jsonl). Code: research_reset/vodepth/ (snapshot VOD-code_snapshots/vodepth_20261224T2210.tgz).
- VOD-E001 memory: M3; strips help allocated memory.
- VOD-E002 cohort: 104 dev_select + 132 train frames, 3 families, 0 failures. 4.93 GB of the 5.4 GB download cap.
- VOD-E003 teacher (home-field, diagnostic):
  - H_K +1.28% [-3.70, +4.33]; decision band UB < 1.3% via the secondary read.
  - H_U +11.12% [LB +5.99].
  - T* = 1200.
  - Size slope α at 1200: U 0.119, K 0.204 (priors 0.12 / 0.194).
- VOD-E004 tying:
  - P1a PASS (≤ 7.8e-12).
  - Rule 2: T22 drops B6, B19.
  - Row 5: I3 survives (cut 0.276, 7/9). Split is the default (0/9 worse); i3split@r = i3@2r by construction.
  - Rule 4: r = 64.
  - Zero-shot tied tap-4 cosine ≈ 0.07 (diagnostic).
  - Probe: G(L) 0.2309, G(B) 0.2385, gap 0.0076 (informative). The extended-λ sensitivity agrees.
- VOD-E005 heal: RUNNING since 21:58:30-0500. F9-r64 aligned+split, CPU LayerNorm, checkpointing on.
  - 14.6 s/update, so it will be truncated at the 6 h cap. Rule 6: "not decided" by registration.
  - Reads at 100/250/500/750/1000/1250 (and 1500 if reached) plus final.
  - Console: experiments/VOD-E005_heal_console.log. Resume: same command + --resume.
  - Smokes: checkpointing off exceeds 12 GB; MPS LayerNorm gradients are wrong (rel L2 27). Both rejected.
- After E005:
  - extended-λ closure reads on the milestone checkpoints (amendment 3A);
  - results.csv/events;
  - REASONED_IDEAS round 18;
  - cleanup of .scratch/v5_macos_20261216/vod/ (weights, data, cache, checkpoints after hashing; never the hub DINOv2-B).
