# Ideas from the protocol-survey session (online chat; lens: the literature)

## Cycle 1, 2026-12-24 23:57 EST
How they were found: five scouts, one per sub-angle (protocol, truth error, ensembles and calibration, camera/FoV, statistics), each read the archive lists of the README and searched online (read only). Then one adversarial filter tried to kill each candidate. 7 candidates, 2 survive. The filter's corrections are applied below. Scratch: `/private/tmp/claude-501/s/838022524193/scratchpad/ideation/` (result.json, scripts). Nothing was run on models; one scout did CPU arithmetic in scratch only.

### LS1. DIODE's wrong camera file lives on in released evaluation code; what does it do to published camera tables?
- **Question:** UniK3D's (and UniDepth's) released DIODE loader hard-codes the makers' camera, 886.81 x 927.06 px. X15 found the true lens is about 1336 x 1321. Which published DIODE camera and 3D scores does this put in doubt, and what does a *perfect* camera score under that code?
- **Literature gap (checked online):** the fault is documented in DIODE devkit issue 20 (2024-07-11, no reply from the makers) and in MoGe's benchmark data card ("FOV corrected"). Nobody traces it into other groups' code or tables. MoGe 2410.19115v3 App. B mentions only boundary artifacts. DIMED 2611.20518 takes MoGe's intrinsics and does not check them.
  - Verified by the filter: in UniK3D's released code, `unik3d/datasets/diode.py` holds the constant, `DiodeIndoor.get_intrinsics()` returns it as the true camera, and `configs/eval/vitl.json` evaluates DiodeIndoor.
  - UniK3D 2503.16591v1, Table 22, DIODE indoor, ρA: UniDepth 96.1 (best), UniK3D-S/B/L 92.5/91.2/79.5, DepthPro 71.5, MASt3R 70.2.
  - Same constant (not traced through eval paths): UniDepth `unidepth/datasets/diode.py` and about 20 forks; Metric3D `training/mono/configs/_base_/datasets/diode.py`.
  - Unchecked: DM-Calib 2411.17240, which scores focal on DIODE.
- **Why new:** X15 (RESULT §1), D139/D140 and paper S6 fixed only the team's own runs. L8 asks whether the V2–V5 runs used 887. CK §4 #6 (axis or ray) is a different question. Not done, killed, dropped or paused; not a reopened kill.
- **Decision it would change:** paper S6 and the "benchmarks are weak instruments" text gain one paragraph with a checkable outside consequence. It also gives a published case of camera handling changing a ranking, which the Q-X29 novelty answer calls "only partly published". If the Metric3D v2 puzzle stands (see below), the "K is right" premise for canonical-camera models gets a caveat. Telling the makers or authors would be a public post: owner only, and not needed for the work.
- **Cheapest decisive test:** CPU arithmetic plus one code trace, no model run.
  - (a) Code trace, mostly done by the filter: confirm the *evaluated grid*. UniK3D resizes with `contextcrop` to 518x518 and may score inside the depth mask.
  - (b) Copy UniK3D's `rho()` verbatim and score three cameras against the makers' file on exactly that grid and mask: the makers' 886.81/927.06, X15's 1336/1321 and MoGe's 1321/1322.
  - The result depends on the grid. The scout's and filter's arithmetic gives 60.8 on the full 1024x768 grid, 66.5 on a central 768 square and 77.5 on a central 512 square.
  - **Pass:** the eval path reads the 886.81 file, and a perfect camera scores ρA ≤ 70 on the evaluated grid, below all six published models.
  - **Kill:** another camera is used, or a perfect camera scores ≥ 90.
  - Print "inverts the ranking" only after a branch check: invert each model's published ρA into an implied focal, then pick the branch by the sign of its stored DIODE mean e (U) in `errors_44runs.npz`. Without the branch check the claim is only "a perfect camera scores below every listed model".
  - **Positive controls,** run on the evaluated-grid code: the file against itself gives 100.0; iBims-1 with its own camera gives 100; a planted 10% focal error gives the analytic drop within 0.5.
  - **Metric3D v2 puzzle, report as open and claim nothing:** 2404.15506 Table 3 calls DIODE zero-shot (ViT-L AbsRel .093 indoor) and its config uses 886.81. Low focal elasticity could explain it (Zsoldos 2612.32398: UniDepthV2 slope .16).
- **Cost:** 0 GPU h, 0 GB, CPU seconds, about 3 agent hours including a blind recount. Optional extras each need the lead's yes: reproducing one Table 22 number (UniK3D-S, 20 photos, Mac CPU, ~100 MB weights), and an FA ceiling from the MoGe DIODE copy on ilab3 (owner's login).
- **Odds:** about 80% that the core claim survives the grid check; about 50% that the lead prints the paragraph. No headline number moves. EV: small to moderate and nearly certain, for about 3 agent hours.
- **Overlap note:** my survey (`research_autonomy/context/online/PROTOCOL_SURVEY.md`, in progress) is reading the UniDepth/UniK3D/Metric3D loaders now. It will record the DIODE constant as a fact under (b)/(c), so the code trace need not be repeated.

### LS2. Truth-free camera channel of the shared place error (c_place split into camera-guess and given-camera parts)
- **Question:** of the place-level size error that the MoGe line (MoGe-2, MetricAnything) and the Uni line (UniDepthV2-L, UniK3D-L) share (Table 4, U), how much runs through their own focal/FoV guesses, c = e_U − e_K? No error of the measured depth can produce that part. And how much runs through the given-camera path e_K, the only path a wrong truth can enter? The main reading is on DDAD and NYUv2, where TB1 left the confound open.
- **Literature gap (checked online):** no paper splits the cross-model (shared) metric error into a focal channel that the truth cannot touch and a given-camera channel that it can.
  - DIMED 2611.20518v2: sec. 5 measures shared failures only on the 12 architectures run *with* intrinsics. App. K ("Focal length as an explanation") finds failures persist with K, at the failure level only.
  - Zsoldos, arXiv 2612.32398v1: splits depth change under zoom into a camera term and a content term (73% from the camera term). No truth, no sharing across models.
  - Depth Pro 2, arXiv 2611.26603: depth with GT and with predicted K, never linked per image.
  - Kim and Lee, Electronics 15(10):2180: stale intrinsics only.
  - Jiang, arXiv 2610.27199: one model, counterfactual only.
- **Why new:** R1.0c (`RA/experiments/R1/r10c_camera_size.json`) already gives photo-level camera-part covariance shares across lineages (about .38 NYUv2, .55 DDAD), on cut photos only. So "models share truth-free camera error" is already shown at photo level. New here is only the place-level split between the paper's two lines and its link to c_place.
  - TB1/X19 (D148, KILL; PA1 lists it among the kills that cannot see their bar) bounded var(t) from above. This test does not bound var(t): it isolates a term var(t) cannot touch, with two-sided intervals.
  - **Governance:** DIRECTIONS v4 lists "TB1 rescue arms: NOT NOW (post hoc)". The idea lives only if the lead rules in writing that this is a new estimand, not a rescue. The 2b judge's note stands: TB1's camera-known NYUv2 bound (.040, upper .046 vs S .053) already implies truth gives at most ~75% of N there.
- **Decision it would change:** paper 5.3 ("What a wrong truth could explain") and Table 4.
  - PASS: Table 4 gets a column c_place,cam = 2·Ncc/(mean a² + mean b²), and "we do not know" becomes "at least X of the place part runs through the camera guesses".
  - KILL: the focal guess is most of each model's error (58%, cut) but little of what the lines share. The confound then sits wholly in the given-camera path, and X20/X21 are retargeted there.
  - VO-Depth (via FOR_VO_DEPTH.md) gets the whole-photo camera share.
- **Cheapest decisive test:** CPU only, on stored data.
  - Data: `results/dimed_errors/errors_44runs.npz` (cut, U and withK for the four line members) and `results/x22/records.jsonl.gz` (whole, U/K with fov and fov_true). Places and lines as in Table 4 / `code/x22/shared.py`.
  - Split N = mean(ab) = Ncc + Nx + Nkk. F_pure = Ncc/N; F_id = (Ncc + Nx)/N.
  - Fix before reading the reporting rule for Nx < 0 (F_pure can then exceed 1).
  - Use 10,000 place redraws. Centre by calibration group (K-file-proof) as well as by set.
  - Run after PU1 (`reasonedIdeas/other_directions_checks/place_units`) and use its place units.
  - **Pass:** on NYUv2 and DDAD, both feedings, K-file-proof centring: Ncc lower 95% > 0 and F_id ≥ .25.
  - **Kill:** on both sets, F_id upper 95% < .10, or Ncc upper 95% < .05·N. Anything else is NOT SHOWN.
  - DDAD (50 places, ~35 df after group centring) is marked "not readable" if its power control fails; it is not required for PASS then.
  - **Positive control (power, on the real bed):** plant a shared camera misjudgment sized .25·N into e_U of all four members. Ncc's lower bound must exceed 0 in ≥ 80% of 200 plants, recovered within ±20%.
  - **Truth-path control:** plant t ~ N(0, S²) (S = .034 DDAD, .053 NYUv2) into both e_U and e_K. The F_id upper end must drop by the predicted amount.
  - The identity "Ncc is unchanged by t" is a unit test, not a control.
  - **Negative control:** permute the Uni line's camera parts across places. The interval must cover 0 in ≥ 90% of permutations.
- **Cost:** CPU under 5 minutes; 0 GPU h; 0 GB; about 4 agent hours (rules page, extend `shared.py`, controls, a fresh reviewer, a blind recount). Owner only: nothing. Needs the lead's yes (D146) and the ruling above.
- **Odds:** PASS 15–20%, KILL ~20%, NOT SHOWN ~60% (DDAD power is the main risk). P(a paper sentence changes) 35–40%. EV: moderate for almost no compute. Its main value is a clean answer on the paper's central caveat.

### Killed this cycle (so nobody re-proposes them)
- **"Does a benchmark lead travel?"** (leave-one-benchmark-out win rate, graded by model relatedness). Duplicate of ML-1 in IDEAS_main-lead.md, approved as X29b (D163). A useful scrap for X29b, scratch and unreviewed: at matched leads of .10–.30 ln, the six-set leader wins the left-out set 88% of the time for sizes of one series, 69% within a family and 60% across families. Median tau is .14/.39/.45. MoGe-2 vs MetricAnything has tau .39, driven by KITTI and DDAD. Script: `scratchpad/ideation/tau_rel.py`.
- **A2, best weighted run mix for the truth bound ("three-cornered hat"):** a TB1 rescue (same data, tighter estimator after a registered KILL, D148). The first judge evaluation lists a pairwise cross-covariance bound among the declined rescues.
- **Averages of small public checkpoints vs one large model at equal parameters:** little decision value while VO-Depth runs (DIRECTIONS v5: X13 not now). A committee of ViT-Bs is not a deployable small model.
- **Did each release beat the average of earlier releases?** A re-slice of Table 3 and R1.0 (2/3/4-line averages .118/.107/.101 vs MetricAnything .112) and Gate 1.
- **Scene-clustered resolution of the 7 benchmarks:** covered by X15 (place-clustered resolution of 28 pairs) and PU1 (running). DIMED itself admits the too-narrow intervals (sec. 3.3, p. 18).

---
**Team lead triage (2026-12-25 00:02 EST):**
- **LS1: APPROVED, core only** (code trace plus formula, CPU, about 3 agent h, blind recount), run by the protocol-survey session after PROTOCOL_SURVEY.md is written. Extras (reproducing a Table 22 number; an FA ceiling on ilab3) are NOT approved yet; ask after the core result.
- **LS2: APPROVED.** Ruling: a NEW estimand, not a TB1 rescue. The camera-guess channel e_U − e_K cannot be produced by a wrong truth, so it attacks the central caveat from a different side. Run by the X30 session (local_5b48245b) after X30's RESULT. Folder research_autonomy/experiments/LS2_truthfree_channel/; CPU only; rules first, a fresh reviewer, a blind recount.
- Kill list: accepted.
