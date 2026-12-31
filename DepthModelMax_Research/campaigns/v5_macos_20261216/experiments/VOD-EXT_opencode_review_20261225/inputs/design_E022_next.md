# DESIGN_E022_next: after E022b, what to run next on the Mac (synthesis; tag synth)

Written 2026-12-25 ~11:40 -0500. Read-only on the repo and campaign. CPU-only checks, peak RSS 2.1 GB, no MPS, no ViT-L load.
Units: lp = 100·ln ratio. Pooled = equal-family mean of per-family log ratios of frame-mean AbsRel. CIs are the registered
26-group bootstrap (seed 20261224, 10k draws, 5th/95th) unless marked "quick" (my family-stratified group resampling,
2,000 draws, not the registered estimator). Every dev number is on dev_select (104 frames, 26 groups). dev_select is
exposed and home-field (all three families are MoGe-2 training data). Readouts: U (predicted focal), K (GT focal),
Kc (U rescaled by f_GT/f_pred).
$X = DepthModelMax_Research/campaigns/v5_macos_20261216/experiments.

**State correction.** The brief says E023 WL2 is running. That is stale. E023 completed at 11:15
(events.jsonl): H23a supported (TB0 − T0 U +0.07 [−0.45, +0.57]); H23b inconclusive; H23c not estimable (G23c removed
WL2). E024 started at 11:16 (`alloc composed`, ~8.2 GB RSS at 11:17). The next registered job is still E021 R1.

---------------------------------------------------------------------------------------------------------------------

## 1. Measured findings (source → number)

**F1. U is limited by one scalar per image, the scale-head output ℓ = log metric scale.** Method: exact counterfactual
D ∝ e^ℓ. Replace the student's ℓ_S by the teacher's ℓ_L on each image and rescore (GT used only to score).
Recomputed by me in `synth/cf_check.py` and `synth/cf_e023.py`; this reproduces theory's numbers.

| row | U actual | U with teacher ℓ | U, keep bias, remove spread | U, halve spread | K actual → teacher ℓ | dev rms Δℓ |
|---|---|---|---|---|---|---|
| T0 = T-ps+wf u0 | +6.18 | **+1.14** | +0.44 | +2.47 | +12.37 → +7.23 | 3.40 |
| TB0 (E023) | +6.25 | +1.23 | +0.56 | +2.55 | +12.32 → +7.24 | 3.43 |
| TB0r (E023) | +7.31 | +0.91 | +0.56 | +3.20 | +9.86 → +4.19 | 2.96 |
| W-ridge u0 | +13.79 | +1.87 | +6.23 | +7.78 | +20.79 → +5.33 | 6.09 |
| b2 u250 | +13.02 | +6.15 | +6.85 | +8.78 | +8.96 → +4.24 | 3.75 |
| b1 u250 | +9.80 | +8.06 | +8.23 | +7.62 | +13.02 → +10.41 | 3.84 |

- Quick CI for (teacher ℓ − actual): T0 [−9.29, +0.21]; W-ridge [−18.71, −5.29]; b2 u250 [−11.55, −2.42].
- With the teacher's ℓ swapped in, every tied row sits at U +0.9 to +1.2 lp, inside the |·| ≤ 3 parity band. This is a
  diagnostic (it uses the teacher at test time), not a deployable result.
- K keeps +4 to +7 lp even with the teacher's ℓ. K is limited by shape and by λ (the focal/shift level), not by ℓ alone.

**F2. Three different interventions improved geometry but not U.**
1. b2 (heads heal on W), u250 − u0: K −11.84 [−19.25, −4.18], Kc −13.24 [−20.10, −6.23], U −0.78 [−8.68, +7.88]
   (VOD-E022_heal_b_analysis/report.txt l.179–183).
2. E022a (tap heal on T), u250 − u0: K 12.37 → 10.39, Kc 14.75 → 11.96, U +2.8 [−0.3, +6.1] (CURRENT_STATE; diag table).
3. TB0r − T0 (E023): K −2.51 [−4.94, −0.18], Kc −3.22 [−5.65, −0.99], U oracle 14.08 → 11.20, but U +1.13 [−1.31, +3.83]
   (VOD-E023_analysis/comparisons.csv).

**F3. U rewards distance from the teacher's own biases on this cohort.** This is an interference term.
- Shifting the teacher by a constant +2 lp lowers its own U by 2.43 lp (theory `curves.out`).
- Teacher focal bias: mean signed ln(f_pred/f_GT) = −4.16 lp; Argoverse2 −9.9 (diag).
- The zero-shot students had smaller |focal_log_err| than the teacher: T −1.21 [−1.68, −0.75] vs L, W −1.33
  (e021 quick bootstrap). Every heal run removed this advantage: |fle| change u250 − u0 is +1.7 to +1.9 in all four arms
  (diag, CIs above 0).
- Consequence: "U vs own u0" understates healing toward the teacher.

**F4. The heads-heal moves W toward the teacher on dev. On T it moves away from the teacher. The tap heal moves T
toward it.** GT-free distances to the teacher (`synth/tdist.py`, family-equal; reproduces diag):

| arm | dev mean \|Δℓ\|, u0 → u100 → u250 | dev mean \|Δφ\| (φ = ln f), u0 → u100 → u250 |
|---|---|---|
| b2 | 4.95 → 3.22 → 2.76 | 4.98 → 3.46 → 2.83 |
| b1 | 2.53 → 3.17 → 3.21 | 3.91 → 5.56 → 3.36 |
| E022a (taps) | 2.53 → 2.17 → 2.11 | 3.91 → 3.29 → 2.62 |

- Paired change for b1: +0.68 [+0.17, +1.17]; for b2: −2.19 [−2.85, −1.53] (diag; reproduces the harness bootstrap
  186/186).
- The heads objective trains ℓ directly, yet on T it did worse on ℓ than the tap objective, which never sees ℓ.

**F5. The heads-loss weight rule gave w_mask = 100 from a degenerate reference batch. b1 was mask-dominated and
unstable.** Checked in each run's `weights.json` and `train_log.csv` (`synth/trainlog_stats.py`).
- The reference batch (update 1) was 4 Taskonomy frames (noxapater, edgemere, goodfield ×2), with no invalid or sky
  region. Mask KL there: 3.5e-9 (b1), 3.3e-9 (b2), 2.3e-7 (E021 R0 S_W). The train-set mask KL is about 1e-4.
- Weights: b1 1 / 100 / 0.323 / 3.571; b2 1 / 100 / 0.227 / 7.119; R0 1 / 100 / 0.855 / 4.985 (points/mask/scale/normal).
- b1: the mask term was 68.5% of the summed weighted loss (b2 38.1%). It exceeded 50% in 66/250 updates. Max grad norm
  248 at u87 (median 3.97); no clipping (`summary.optimiser.grad_clip = None`).
- b1 train terms rose after warm-up. Mask KL mean by epoch: 1.3e-4 → 1.9e-3 → 2.5e-3. Points: 0.0124 → 0.0168 (ep 4).
  b2's points fell monotonically: 0.0123 → 0.0079.
- R0 (S_W, 20 updates) shows the same signature on the train set: mask 6.3e-4 → 1.17e-3 (u10), normal 0.0128 → 0.0155,
  while points (0.038 → 0.027) and scale (0.103 → 0.083) fell (`VOD-E021_smoke/train_eval.csv`).

**F6. Aligning the CLS in L2 does not fix ℓ (existing evidence).** E016 TRA, identity prior, on W2401 (W-bc).
- The CLS fold cut held-out CLS relative MSE from 0.641 to 0.181 (`tra_taps.csv`).
- But dev Δℓ rms went 12.48 → 12.86. Only the bias moved (+4.62 → +1.70).
- Zero prior: rms 15.34, and it damaged the vitl control (rms 5.61) (`synth/e016_dl.py`).
- Any scale-path fix must target ℓ itself.

**F7. The disk is a hard blocker for the next MPS runs.**
- Apparent size of the campaign scratch: **23.179 GB** against the code-enforced `assets.DISK_CAP` of 25.0 GB, so
  headroom is **1.82 GB**. headfit and heal check this cap before every cache and checkpoint write.
- The session scratchpad adds 1.37 GB toward the AGENTS 30 GB hard limit.
- E021 R1's predicted peak growth is about 6.5 GB:
  - transient: targets 1.14 + one trunk cache 2.61 + latest 0.32;
  - dumps: about 17 rows × 82 MB (measured 80,352 KiB per row);
  - retained heads: about 0.21 GB per subject.
- As things stand, R1 would stop with CapExceeded at its first cache write.

**F8. Run costs.**
- b1 solo after resume: 143 updates plus one read in 1,857 s. Median of the last 50 updates: 11.0 s (b1), 10.0 s (b2).
- Reads take 72–141 s. MPS driver ≤ 8.06 GB (b1); phys_footprint ≤ 10.5 GB; RSS ≤ 5.3 GB.
- R0 rates measured while E022a was also running: 3.25–3.38 s per update; read 136–159 s.

**F9. Data pool.** The manifest holds 132 train frames (33 groups, 11 per family) and 104 dev_select frames
(26 groups); I checked it. Downloads so far total 4,925,948,327 B, leaving 474,051,673 B under the 5.4 GB VO-Depth cap.
No other eligible RGB is on disk.

**Claims from the brief, re-checked and confirmed:**
- U oracle: Wu0 +9.21 → b2 +7.75 (a2 +7.97); Tu0 +14.08 → b1 +15.86 (A1 report l.6, 54, 78, 126).
- Mean |s_U|: L 6.08, T 5.27, W 6.70, b2 7.17, a2 8.30.
- A1 deltas as quoted.

## 2. Hypotheses and inferences (not measured)

- **H-α.** b1 failed mainly because w_mask = 100 let heavy-tailed mask-KL spikes dominate the shared gradient direction
  and the Adam second-moment estimates of the tied (pair-coupled) trunk.
  - Against: b2 trained under the same weight and generalised.
  - Rival: tied-pair coupling. b1's grad norm on mask-quiet updates is 6.2× b2's (4.23 vs 0.68).
- **H-β.** Part of the per-image Δℓ can be predicted from the student's own scale-head features using 132 frames
  (ρ unknown).
  - b2's trunk heal reached a dev variance reduction of ρ = 0.42 on W, mostly the systematic Argoverse2/Taskonomy part.
  - The ARKitScenes part is scene-specific (theory).
- **H-γ.** The favourable focal/level offsets of the zero-shot students (F3) are cohort-specific; their sign on a fresh
  cohort is unknown.
- **H-δ.** The dev Δℓ sd of about 3.8 after both heads arms is an L1/Adam noise floor. Theory proposed this from two
  data points.

## 3. Contradictions between the four analyses, resolved

| # | Tension | Check | Resolution |
|---|---|---|---|
| C1 | \|s_i\| for b2: +0.47 (diag, theory) vs +1.08 [+0.47, +1.73] (e021) | A1 report l.128 | Different references: +1.08 is b2@u250 vs L; +0.47 is u250 − u0. Both are right. |
| C2 | \|fle\| change: +1.7 to +1.9 (diag) vs +0.36 to +0.68 (e021) | per_image, `tdist.py` | vs own u0 vs vs L (teacher 5.93; students 6.29–6.60 at u250). Consistent. |
| C3 | "T needs shape" (diag: +4.96 at teacher level) vs "T's U gap is ℓ" (theory: tscale +1.14) | `cf_check.py` | Both hold for different readouts. diag removes the whole level (ℓ + λ), which also removes T's favourable focal interference; theory swaps ℓ only. **For U, T is ℓ-limited. For K/Kc, T is shape/λ-limited** (+7.2 / +10.0 with teacher ℓ). |
| C4 | Theory R3: "calibrate on the median over train frames" fixes w_mask | train logs | **Refuted.** Epoch-1 train means give points/mask = 97.8 (b1) and 94.6 (b2); medians give 165 and 251, capped at 100. Any representative calibration leaves w_mask at 95–100. Only an explicit cap changes it. With w_mask = 1, the observed mask share would have been 2.1% (b1) and 0.6% (b2), and w·mask > points in 2/250 and 0/250 updates. |
| C5 | e021: "no protocol change" for R1 weights vs theory: "R1 will inherit the defect" | R0 logs | R0 shows the b1 signature (F5). Over 20 updates the effect on depth is unknown. **Recommendation:** keep the registered weights for R1 (one change at a time, keeps G0) and test the cap in E027, where harm was observed. The lead decides (Q2). |
| C6 | Theory R1/R2 (affine or CLS refit) vs E016 | `e016_dl.py` | CLS-L2 alignment does not move the Δℓ spread (F6). Affine recalibration is useless for T: dev-fit upper bound U +6.49 vs +6.18. **Any scale fix must target ℓ_T directly** (E028). |
| C7 | Coefficient of dfoc in the U level: 0.60 (diag regression) vs 0.74–0.88 elasticity (session 1) | — | Different estimands and cohorts. A noisy regressor attenuates its coefficient. Not a conflict. |
| C8 | Brief: "E023 WL2 running" | events.jsonl | E023 is complete; E024 is running (see the state correction above). |

## 4. Proposed experiments, ranked by expected decision value

The owner's goal is a ≥ 25%-smaller model at teacher parity, memory first.
- Candidates now: T0, total −25.03%, U +6.18, K +12.37; TB0, −27.25%, ≈ T0. E024 is pending.
- Parity bar: |pooled point vs L| ≤ 3 lp. Any parity claim needs the confirmation cohort (Amendment 23 R5).

| rank | ID | question | MPS time | why this rank |
|---|---|---|---|---|
| 1 | **E027** | Was b1's failure the mask weight? Does output-level healing work on the lead (tied) trunk? | ~1.1 h | Either outcome changes the GPU S0 recipe and the route choice. If supported, it overturns the Amendment 21 Use that currently follows from "H22b fails". |
| 2 | **E021 R1** (amended) | Do re-fit heads close the frozen-head gap on T0, on b2u250 and on W-ridge? | ~3.5–4.3 h in 3 invocations | Already registered and needs no code change. Its Use lines set the joint head-distillation recipe. Predicted inconclusive in U. |
| 3 | **E028** | Can a GT-free, zero-parameter refit of the scale head's last layer to the teacher's ℓ remove the per-image Δℓ that limits U (F1)? | ~1.1 h | Targets the measured U bottleneck. Cheap. If T0+SPR reaches ≤ +3 lp it is a confirmation candidate. |
| 4 | **E029** | Of R1's change, how much is the scale head and how much the dense heads? | ~0.6 h | Descriptive. Tells whether the GPU recipe needs a separate scale-path treatment. |
| — | E027w (conditional) | Does the mask cap harm W (b2)? | ~1.1 h | Only if E027's H27a is supported, before the cap enters the GPU recipe. |
| — | Data pool (≤ 474 MB) | More ARKitScenes/Argoverse2 groups | — | Owner/lead decision (Q6). Not an MPS job. |

**Schedule** (one MPS job at a time):
1. E024 finishes; its analysis is written.
2. Disk cleanup (§4.0).
3. E021 R1, three invocations. No change under research_reset/vodepth until the last one ends.
4. One merge of the E027/E028/E029 code (built in staging during R1).
5. E027 → (E027w) → E028 → E029.
- R1 goes first despite its lower rank because it needs no code and because headfit `--resume` refuses to cross code
  identities. The builders work during R1.
- If the lead prefers decision value over the registered order, run E027 and E028 first, once their code has merged
  (Q1).

### 4.0 Disk precondition (applies to every job below)

Delete only campaign-owned, ledger-listed files of completed runs. Record their sha256 in the ledger before deleting.
Follow no symlinks.

| item | size | why it is safe |
|---|---|---|
| (a) `latest.pt` of the 6 completed heal runs (E017 tied/width, E022 a/a2/b1/b2) | 2.01 GB | AdamW resume state; the runs are complete; u0250.pt is kept |
| (b) vod/smoke | 0.31 GB | |
| (c) vod/harness/VOD-E016_tra_eval_{i,z} moments | 0.64 GB | E016 analysed |
| (d) E017 tied `input_stats.pt` + both E017 `u0100.pt` | 1.65 GB | E017 withdrawn from R1 (§4.2) |
| (e) dumps cache/teacher_eval/heal/VOD-E017_* | 0.80 GB | E017 analysis registered |
| (f) `u0100.pt` of E022 a/a2/b1/b2 | 0.45 GB | u100 reads recorded |

- Total freed: **5.86 GB**, giving about **7.7 GB** of headroom. This covers R1's ~6.5 GB peak.
- Retained after R1: about 2.5 GB. Then E027 adds ~2.5 GB (input_stats 1.43, checkpoints 0.68, dumps 0.41) and E028
  ~0.9 GB.
- Keep: every u0000.pt and u0250.pt; b1's input_stats; the E020 alloc statistics (E024 needs them); E018 plans; and all
  dumps of E018, E022 and E023.
- Gate: require `assets.footprint` headroom ≥ 7.0 GB before R1 starts.

### 4.1 E027: tied heads heal with the mask weight capped (b1 with one factor changed)

- **Design.** b1's command, byte for byte, plus `--mask-weight-max 1` and a new directory.
  - T0 trunk, F9 r101 aligned+split whitened, PS, map VOD-E020_wf_ps; lr 2e-5, warm-up 50, accum 4, 250 updates,
    reads 0/100/250.
  - Expected weights: 1 / **1** / 0.3229 / 3.5714, from this run's own u0 first batch (the same 4 frames).
  - Why the value 1: with w_mask = 1, the weighted mask term stays at or below the points term on ≥ 99% of b1's observed
    updates (C4).
- **Folder.** `$X/VOD-E027_b1c_heal_tied_heads_wm1`.
- **Command.**

  ```
  cd /Users/Shared/Code/Projects/VisualOdometry && source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m research_reset.vodepth.heal run --exp-dir $X/VOD-E027_b1c_heal_tied_heads_wm1 --manifest DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl --trunk-source moge-vitl --layout F9 --rank 101 --init aligned+split --whiten on --stats-images 48 --tie-metric ps --rank-map $X/VOD-E020_wf_ps/rank_map.json --lr 2e-5 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads --device mps --objective heads --mask-weight-max 1
  ```

- **Guards** (checked before any statistic is read):
  - G27a: `weights.json` terms_u0 equal b1's (max |Δ| = 0), and the weights equal b1's except mask = 1.
  - G27b: the E027@u0 read equals b1@u0 in every scored per-image column (Amendment 24 comparator).
  - G27c: vitl/vitb controls equal b1's (Amendment 24 gate).
  - If G27b or G27c fails, H27a is descriptive only.
- **Hypotheses** (pooled raw AbsRel, paired 26-group bootstrap, one-sided 95%):
  - **H27a (primary, attribution, U).** lp(E027@u250) − lp(b1@u250): supported iff UB < 0; refuted iff LB > 0.
    - Primary because both arms start from the identical u0 and move toward the teacher, so the F3 confound mostly
      cancels.
    - *Prediction:* point −2 lp, 80% PI [−6, +1]; P(supported) ≈ 0.35.
  - **H27b (heal, U).** E027@u250 < E027@u0 (UB < 0); the H22b analogue. *Prediction:* inconclusive, point in [−3, +4].
  - **H27c (heal, K).** E027@u250 < E027@u0 in K (UB < 0). *Prediction:* supported, point −4 [−8, −1].
  - **Descriptive.**
    - Kc; U oracle.
    - GT-free teacher distances (teacherdist, §6): dev |Δℓ| and |Δφ| at u250 − u0. b1 had +0.68 [+0.17, +1.17].
    - Mask share of the summed weighted train loss (b1 68.5%); max grad norm ÷ run median (b1 62×); train mask KL at
      u250 ÷ u0.
- **Falsifier of H-α.** H27a point ≥ 0 **and** dev |Δℓ| change (u250 − u0) LB > 0. The next suspect is then tied-pair
  coupling; a new amendment is needed before any run.
- **Use.**
  - H27a supported **and** the |Δℓ| change UB ≤ 0:
    - b1's H22b failure is attributed to the weight rule, and the Amendment 21 Use branch "H22b fails, H22a holds →
      step size is the lever; trust region next" is suspended.
    - Candidate GPU S0 recipe: closed-form init + output-level distillation at lr 2e-5 with w_mask ≤ 1. It holds for W
      only after E027w passes.
  - H27b is read as registered, but any U-based Use also needs H27c to agree. If H27b fails and H27c holds, report
    "heals geometry; U limited by the scale path", as for b2.
  - Otherwise the registered Amendment 21 Use stands.
- **E027w (conditional on H27a supported).** The b2 command plus `--mask-weight-max 1`, folder
  `VOD-E027_b2c_heal_width_heads_wm1`. Non-inferiority: lp(E027w@u250) − lp(b2@u250) UB ≤ +2.0 in both U and K.
- **Cost.** About 1.0–1.2 h solo (250 × ~11 s + 3 reads + about 8 min of setup). MPS driver ≤ 8.1 GB; phys_footprint
  ≤ 10.5 GB; RSS ≤ 5.3 GB (b1 measured). Disk +2.5 GB, or +2.2 GB after its latest.pt is removed.

### 4.2 E021 R1, amended (subjects, order, execution)

- **Subjects** (config fixed at start; registered tags):
  1. vitl (S_L)
  2. `tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json` (S_T = T0)
  3. `heal:$X/VOD-E022_b2_heal_width_heads@u0250` (S_B2)
  4. `width:$X/VOD-E018_wridge_plan` (S_Wr)
  5. `width:$X/VOD-E014_harness_plan` (S_W, the weight reference, last)
- **Withdrawn:** the E017 tied and width arms. H22a showed the tied degradation was step-size damage; nothing depends
  on either arm.
- **Not added:** S_A2 and S_B1. They are descriptive only and would cost ~1.3 h of MPS time plus ~0.5 GB more peak disk.
- **Command.** Three invocations, each about 2,000 updates (≤ 2.5 h at R0 rates):

  ```
  cd /Users/Shared/Code/Projects/VisualOdometry && source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m research_reset.vodepth.headfit run --exp-dir $X/VOD-E021_r1_headfit --manifest DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl --subject vitl --subject tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json --subject heal:$X/VOD-E022_b2_heal_width_heads@u0250 --subject width:$X/VOD-E018_wridge_plan --subject width:$X/VOD-E014_harness_plan --weight-ref SW-Wflap-uniform+bc --device mps --stop-after-updates 2000
  ```

  - Invocations 2 and 3: the same command plus `--resume`.
  - `--stop-after-updates` is in RESUME_FREE and is procedural only. Each invocation stops after the next subject's
    trunk cache and u0 read.
  - Invocation 1 = S_L + S_T. Invocation 2 = S_B2 + S_Wr. Invocation 3 = S_W (the lead may stop before it; S_W is then
    "not run").
- **Weights.** The registered rule, unchanged (expected G0: 1 / 100 / 0.85528 / 4.98517). See Q2.
- **Guards.**
  - G1: S_L loss is exactly 0 at every update, and heads_are_teacher holds at u1000.
  - G2: each subject's u0 read equals its reference row in every scored column (max |Δ| = 0):
    - S_T → `$X/VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev`
    - S_B2 → `$X/VOD-E022_b2_heal_width_heads/harness_reads/VOD-E022_b2_heal_width_heads@u0250_dev`
    - S_Wr → `$X/VOD-E018_ladder_eval/vitl-W2401+ridge_dev`
    - S_W → `$X/VOD-E018_wbc_eval/vitl-W2401_dev`
  - A G2 failure makes that subject descriptive. G1 failing, or G2 failing on ≥ 2 subjects, voids R1.
- **Hypotheses.** U raw is primary; each read on its own, no multiplicity correction (as in Amendment 20 §3).
  - Gate: H21a.
  - **Primary (re-designated, see Q3):**
    - **H21b-T:** S_T@u1000 < S_T@u0.
    - **H21e:** S_B2@u1000 < S_B2@u0.
  - **Secondary:**
    - H21b and H21c on S_W (as registered).
    - H21c-T (S_T vs ViT-B).
    - H21b-Wr.
    - H21f: S_B2@u1000 < S_Wr@u1000.
    - H21g: S_T − S_Wr at u1000. At u0 this is −7.6 [−16.7, +1.2]; reversed iff LB > 0.
    - K and Kc versions of H21b-T and H21e.
  - **Descriptive:** H21d shares; u250 reads; teacher distances (|Δℓ|, |Δφ|; teacherdist after the merge); parity vs L.
- **Analyses.** `headfit analyze --exp-dir $X/VOD-E021_r1_headfit --h21 L=<R>-SL,W=<R>-SW-Wflap-uniform+bc,T=<R>-ST-F9r101w+ps+rma7b4c1693e,B2=<R>-SE-VOD-E022_b2_heal_width_heads-u0250,Wr=<R>-SW-Wobs-global+ridge`.
  - The explicit `--h21` is mandatory: by default W maps to the first width subject.
  - H21b-T and H21e are the per-role `final_vs_zero` verdicts.
  - H21f and H21g come from `harness analyze --rows/--controls <R>/reads --h17 A@u1000,B@u1000 --h17-early u0250 --h17-zero u0000`, with A/B = (B2, Wr) and then (T, Wr).
- **Predictions (not measured):**
  - H21a passes.
  - H21b-T: U point in [−3, +2], probably inconclusive; K improves (UB < 0).
  - H21e: U in [−5, +3]; K −2 to −5.
  - |T − Wr| shrinks.
  - In-sample scale loss below 1 lp, but dev rms Δℓ ≥ 3.0: 132 unaugmented frames, L1, lr 1e-4.
- **Use.** As in e021's draft:
  - H21b-T supported with point ≤ −3: joint head distillation enters the GPU recipe, and frozen-head reads are lower
    bounds.
  - H21b-T fails while its K version holds: the U residual is assigned to the scale path, and E028/E029 decide its
    treatment.
  - H21f supported: keep the trunk-heal stage. Refuted: the GPU pilot re-tests it.
  - H21g reversed: cross-route rankings from frozen-head U carry a flag.
- **Cost** (e021, from R0 rates; solo ≈ 0.6×):
  - Per subject 63–69 min at R0 rates (about 0.7 h predicted solo), plus 4 min once.
  - MPS driver ≤ 6.8 GB (+0.9 GB while the prebuilt S_W reference waits); phys_footprint ≤ 8.1 GB; RSS ≤ 3.3 GB, plus
    2–4 GB transient during the tied and heal builds.
  - Disk peak ~6.5 GB (F7).

### 4.3 E028: GT-free scale-path refit (SPR) of the scale head's last layer

- **Idea.** F1 says U is limited by per-image Δℓ = ℓ_S − ℓ_T. F6 says CLS alignment does not reach it. So fit the scale
  head's last Linear (in `scale_head` = Lin–ReLU–Lin–ReLU–Lin; module indices 0..4 in memory.csv) so that the student's
  ℓ matches the teacher's ℓ on train views.
  - Zero added parameters; the fold is exact. Everything else stays teacher-identical, asserted by digest.
  - No GT, and no dev frame in the fit.
- **Data.**
  - The 132 train frames, under the headfit firewall.
  - V = 8 views per frame: view 0 = the harness input; views 1–7 = heal TrainStream augmentation (crop area U(0.5, 1),
    flip 0.5, jitter 0.1) with rng `[0, 0x5CA1E, frame_index, view]`.
  - Per view: student features φ_S = scale_head[:-1](cls_S), using exactly the CLS that headfit/heal feed the scale
    head; target ℓ_T = the teacher's scale_head(cls_T) on the same view.
- **Fit** (CPU, float64):
  - w, b = argmin Σ (ℓ_T − b − w·φ_S)² + λ‖w − w0‖², with b free. w0 is the teacher's last-layer weight.
  - λ ∈ {10^k·tr(Φcᵀ Φc)/h, k = −4..2}, chosen by leave-one-group-out CV over the 33 train groups (all views of a
    group held out together).
  - Control arm SPRb: w = w0, fit b only.
  - Fold: `scale_head[-1].weight ← w`, `.bias ← b`, cast to fp32.
- **Gate G28** (train only, before any dev read). The CV rms of SPR ≤ 0.90 × the CV rms of SPRb. If it fails, the
  +SPR row is not read and is recorded.
- **Rows** (in-run vitl/vitb controls). For each subject: the frozen row, +SPR and +SPRb.
  - Subjects: **T0 (primary)**, b2@u0250, W-ridge u0, and **vitl+SPR as the pipeline control**. Its fit residual is
    exactly 0, so the row must equal L: max |Δ raw| ≤ 1e-6, or E028 is void.
  - Each subject's frozen row must equal its reference row (as G2).
  - U oracle of +SPR must equal the frozen row's within 1e-6 relative. The per-image optimal scale absorbs any global
    factor, and t_U does not depend on s. This is a second pipeline check.
- **Hypotheses** (U raw, paired, one-sided 95%):
  - **H28a (primary).** lp(T0+SPR) − lp(T0): UB < 0.
    - *Prediction:* point −2.0, 80% PI [−3.7, −0.3]. This interpolates F1: a 42% variance reduction gives about +4.2;
      halving the spread gives +2.47.
    - P(supported) ≈ 0.45. P(T0+SPR within ±3 lp of L) ≈ 0.15–0.2.
  - **H28b.** lp(T0+SPR) − lp(T0+SPRb): UB < 0, i.e. learning per image, not just a bias. T0's bias is only +0.6 lp, so
    H28b ≈ H28a.
  - **H28c (b2).** UB < 0. *Prediction:* −1.5 [−4, +0.5].
  - **H28d (W-ridge).** UB < 0. *Prediction:* −5 [−7.5, −3], mostly the +3.5 lp bias.
  - **Descriptive:** K and Kc (*prediction* for T0: K −1 to −2.5); dev rms Δℓ (T0: 3.40 → *predicted* 2.9–3.2);
    parity vs L.
- **Falsifiers.**
  - G28 fails: Δℓ cannot be predicted from φ_S.
  - G28 passes but dev rms Δℓ ≥ 0.95 × the frozen row's (T0: ≥ 3.23): it fits on train but does not transfer at
    n = 33 groups.
- **Use.**
  - H28a supported: a GT-free last-layer scale refit becomes a standing step after any trunk change (GPU recipe), and
    T0+SPR replaces T0 as the Mac lead (parameter count unchanged).
    - If also |T0+SPR vs L| ≤ 3 in U and K is not worse than T0's, nominate T0+SPR for the confirmation cohort
      (Amendment 23 R5; lead/owner decision).
  - G28 passes but there is no dev transfer: this is evidence for the data-pool decision (Q6).
  - G28 fails: the scale path must be healed in the trunk (b2-style), and E028 adds nothing to the recipe.
- **Cost.**
  - Teacher views: 1,056 forwards at about 0.5 s solo ≈ 9 min. Per subject: 9 min of forwards + build (tied ~2.2 min)
    + 3 reads × ~2.3 min ≈ 18 min. Controls 3 min. Total ≈ 1.1 h.
  - MPS driver ≤ 6 GB (no gradients); RSS ≤ 5.3 GB during the tied build. Disk ≈ 1.0 GB of dumps; the features are
    a few MB.
- **E024 contingency.** If E024's Use adopts HYB221, add HYB221 as a subject only if scalefit can rebuild it through
  harness's own row builder with a bit-identical frozen row. Otherwise, a follow-up amendment.

### 4.4 E029: decomposition of R1 (descriptive, after R1 and the merge)

- **Rows.** For each completed R1 subject X in {S_T, S_B2, S_Wr}:
  - `X@u1000:scale` = teacher neck and heads + R1's re-fit scale head;
  - `X@u1000:dense` = R1's re-fit neck/heads + the teacher scale head.
  - The headfit checkpoint is loaded weight-only, with its sha256 checked against checkpoints.csv. In-run controls.
- **Reads.** U/K/Kc vs X@u0 and X@u1000.
- **Pre-specified reading.** "Scale path dominant for X in U" iff |Δ(scale) − Δ(u0)| > |Δ(dense) − Δ(u0)|.
  - Report the per-subject shares and the E028 SPR vs R1-scale-head comparison: ridge on 1,056 views vs L1 SGD on 132
    frames.
- **Cost.** About 0.6 h; disk ≈ 0.6 GB.

## 5. Code changes (staging copy; one merge after R1's last invocation)

Applies to research_reset/vodepth.

1. **`--mask-weight-max FLOAT`** (default None = current behaviour, bit for bit).
   - `headfit.weights_rule(terms_u0, mode, mask_max=None)`: after the rule, `w['mask'] = min(w['mask'], mask_max)`.
     Record `mask_weight_max` and the extended rule text in the returned dict.
   - heal.py `run`: the option is accepted only with `--objective heads`. It enters config.json only when set, so
     existing config hashes are unchanged. Pass it into `head_weights()`; the resume check calls
     `weights_rule(terms_u0, mode, mask_max=w.get('mask_weight_max'))`. Record it in `summary.loss`.
   - headfit `run`: the same option, read in `compute_weights`.
   - Tests:
     - mask_max = 1 on b1's recorded terms_u0 gives {1, 1, 0.32290634…, 3.57141099…};
     - None reproduces the weights.json of b1, b2 and R0 exactly;
     - `--resume` refuses a changed value;
     - a tiny CPU heads run with mask_max = 1 completes 2 updates.
2. **`scalefit.py`** (new module; implements E028 and E029).
   - Reuse `headfit.parse_subject/resolve_subject/build`, the headfit firewall, `heal.TrainStream` augmentation,
     `harness.read_model` and `harness.controls`. No new statistics code: `analyze` calls
     `teacher_eval.Analysis.ratio_table` for explicit pairs.
   - Subcommands: `run` (E028), `compose --headfit-exp <R1> --take scale|dense` (E029), `analyze`.
   - Tests:
     - the vitl+SPR fold is an identity, so the vitl row equals L;
     - φ_S for view 0 reproduces the frozen read's log_metric_scale for train frames;
     - LOGO-CV never shares a group;
     - the fold leaves the parameter count unchanged and only `scale_head[-1]` changes, by digest;
     - compose loads only the scale-head or the dense tensors.
3. **`teacherdist.py`** (new, CPU). Per image vs L, all GT-free except the GT-valid pixel set:
   - |Δℓ|;
   - |Δφ| = |fle_S − fle_L|;
   - mSL = median_p(e_S − e_L) on U dumps;
   - pixel rms(e_S − e_L).
   - Paired subject differences use the registered bootstrap labels.
   - Test: reproduce diag's b2 dev |Δℓ| change −2.19 [−2.85, −1.53] and b1 +0.68 [+0.17, +1.17].
4. **Merge check.** Re-read one E023 row and the b1@u0 read bit-identically, run the full test suite, record the code
   identity, take a snapshot. The R0-repeat rule of Amendment 22 §2 does not apply, because R1 will have ended.

## 6. Amendment 26 (prereg-ready draft)

**Amendment 26 (2026-12-25 HH:MM -0500): E021 R1 re-plan; VOD-E027 (tied heads heal, mask weight capped); VOD-E028
(GT-free scale-head refit); VOD-E029 (R1 decomposition, descriptive); disk precondition.** Registered before any
E021 R1, E027, E028 or E029 data or code.

1. **Basis (measured; design record `scratchpad/e022diag/DESIGN_E022_next.md`).**
   - (a) Swapping in the teacher's per-image scale-head output gives U +0.9 to +1.2 lp for T0, TB0 and TB0r (actual
     +6.2 to +7.3) and K +4.2 to +7.2. Diagnostic only.
   - (b) b2, E022a and TB0r each improved K/Kc and the oracle without improving U.
   - (c) A constant +2 lp shift lowers the teacher's own U by 2.43 lp on dev_select.
   - (d) The heads-loss weights came from a 4-frame all-Taskonomy reference batch (mask KL ≤ 2.3e-7). That set
     w_mask = 100, and the mask term was 68.5% of b1's summed weighted loss. A train-set calibration would give 95–100.
   - (e) The campaign scratch is 23.18 GB against the 25 GB code cap.
2. **Disk precondition.**
   - Before R1, delete the campaign-owned files listed in the design record §4.0 (a)–(f), 5.86 GB. Record their sha256
     and update the ledger first.
   - R1 starts only if the `assets.footprint` headroom is ≥ 7.0 GB.
   - Retained: all u0000/u0250 heal checkpoints, b1's input_stats, the E020 statistics, the E018 plans, and the
     E018/E022/E023 dumps.
3. **E021 R1 subjects and order** (replaces Amendment 20 §5 and the S_W-first guard of Amendment 25 §5):
   - Order: vitl; S_T = tied T0 (E014 plan, ps, map VOD-E020_wf_ps); S_B2 = heal:VOD-E022_b2_heal_width_heads@u0250;
     S_Wr = width:VOD-E018_wridge_plan; S_W = width:VOD-E014_harness_plan, last.
   - The E017 arms are withdrawn before any data. All five are in config.json; a subject not reached is "not run".
   - Weights: `--weight-ref SW-Wflap-uniform+bc`; the Amendment 20 §1 rule is unchanged.
   - Execution: invocations of `--stop-after-updates 2000`, then `--resume`. This is procedural; the configuration is
     unchanged.
   - Guards: G1 and G2 as in the design record §4.2.
4. **E021 R1 hypotheses.**
   - Primary: H21a (gate), **H21b-T** (S_T@u1000 < S_T@u0) and **H21e** (S_B2@u1000 < S_B2@u0), all in U, UB < 0.
   - Secondary: H21b and H21c on S_W, H21c-T, H21b-Wr, H21f, H21g, and the K/Kc versions of H21b-T and H21e.
   - Analyses and Use lines as in the design record §4.2. u1000 is the registered read; u250 is descriptive.
5. **One code merge after R1 ends:** `--mask-weight-max` (heal, headfit), `scalefit.py`, `teacherdist.py`, as
   specified in the design record §5.
   - The merge must leave existing paths bit-identical: an E023 row and b1@u0 re-read, plus tests.
   - A new code identity and snapshot are recorded.
6. **VOD-E027.** b1 repeated with `--mask-weight-max 1` as the only change. Guards G27a–c.
   - H27a (primary, U): E027@u250 < b1@u250, read across identities under the Amendment 24 gate.
   - H27b (U) and H27c (K): E027@u250 < E027@u0.
   - Falsifier of the mask-weight explanation: H27a point ≥ 0 and dev |Δℓ| (u250 − u0) LB > 0.
   - Use as in the design record §4.1, including the suspension of the Amendment 21 "H22b fails/H22a holds" branch.
   - E027w (b2 + cap, non-inferiority ≤ +2.0 lp in U and K) runs only if H27a is supported.
7. **VOD-E028.**
   - Last-layer ridge refit of the scale head to the teacher's ℓ on 132 train frames × 8 views. The ridge pulls toward
     the teacher's weights; λ is chosen by leave-one-group-out CV over the 33 train groups.
   - Control arm SPRb (intercept only).
   - Train gate G28: CV rms ≤ 0.90 × SPRb's.
   - Pipeline controls: vitl+SPR ≡ L; U oracle unchanged.
   - H28a (primary): T0+SPR < T0 in U. H28b: vs SPRb. H28c: on b2@u250. H28d: on W-ridge.
   - Use as in the design record §4.3. A parity claim requires the confirmation cohort, read once (Amendment 23 R5).
8. **VOD-E029 (descriptive).** Composition reads of R1's u1000 heads, scale-only and dense-only, for S_T, S_B2 and S_Wr.
   The pre-specified dominance reading is in the design record §4.4.
9. **Reporting rule.**
   - Every heal or scale-path result reports U together with K, Kc, U oracle and the GT-free teacher distances (|Δℓ|,
     |Δφ|).
   - A claim of "healing toward the teacher" needs a |Δℓ| or |Δφ| change with UB < 0.
   - If U and K give opposite verdicts, the result is labelled "interference-confounded" (1(c)). No Use line that rests
     on U alone is applied to a route ranking.
10. **Order.** E024 (running) → E024 analysis → disk precondition → E021 R1 (3 invocations, no vodepth change
    in between) → merge → E027 → E027w (conditional) → E028 → E029. One MPS job at a time; no CPU job above 3 GB during
    an MPS job.
11. **Predictions (not measured; for calibration only):**
    - H27a point −2 [−6, +1]; H27c supported.
    - H21b-T inconclusive in U, K improves; H21e |point| ≤ 5.
    - H28a point −2.0 [−3.7, −0.3]; T0+SPR vs L about +4.2.
    - Timings: E027 1.0–1.2 h; R1 3.5–4.3 h in total; E028 about 1.1 h; E029 about 0.6 h.

## 7. Open questions for the lead

1. **Order.** Keep E024 → R1 → (merge) → E027 → E028, which needs no code before R1 and lets builders work in parallel?
   Or run E027/E028 first, by decision value, delaying R1 about 2.5 h?
2. **R1 weights.** Keep w_mask = 100 (recommended: G0 holds, one change at a time) or cap it at 1 now? R0's 20 updates
   show the b1 signature, but its depth effect is unknown.
3. **R1 primaries.** Re-designate H21b/H21c from S_W (W-bc, +70 lp, superseded by H18a) to S_T and S_B2 (recommended),
   or keep S_W as the registered primary?
4. **Which tied trunk is the lead.**
   - T0 (−25.03% total; 0.03 pp above the 25% bar) or TB0 (−27.25%, E023 Use: "standing component")?
   - heal, headfit and scalefit cannot build the B0 splice. Measured TB0 − T0: U +0.07, K −0.06 lp.
   - Accept T0 as the proxy, or fund a `tied:…:wb0=` subject option?
5. **Cleanup authorisation** of the §4.0 list (5.86 GB). R1 cannot write its caches under the 25 GB code cap without it.
6. **Data.** Spend ≤ 474 MB, the remaining VO-Depth download budget, on about 28 + 28 more ARKitScenes/Argoverse2 train
   groups?
   - This would address the scene-specific ARKitScenes Δℓ, which is 8.9 of b2's 13.0 pooled U lp.
   - It needs a cohort re-plan, an amendment, and the owner's delete-afterwards rule.
7. **E024 contingency.** If HYB221 is adopted, should it replace T0 in E028 (needs a builder path) or wait for a
   follow-up?
8. **Amendment 21 Use.** Suspend the trust-region branch now, pending E027, or only if H27a is supported?

## Files (my checks; all CPU, under scratchpad/e022diag/synth/)

- trainlog_stats.py: weights, mask shares, grad norms, per-epoch terms.
- cf_check.py: scale-head-output counterfactuals for E022 rows; reproduces theory's tscale and var-only numbers.
- cf_e023.py: the same for T0, TB0 and TB0r.
- e016_dl.py: E016 TRA effect on dev Δℓ.
- tdist.py: GT-free |Δℓ|, |Δφ|, |fle| per arm and read.

## Corrections (adversarial verification, tag verify, 2026-12-25 ~12:10; details in VERIFY.md)

1. **State.** E024 is not running. Its F2 gate step (VOD-E024_gates) failed at about 11:34 with `TypeError: float64 Tensor to MPS` in `harness.mlp_errors`. The fix changes harness.py, so R1 needs the Amendment 22 §2 behaviour review under the new identity. "E024 (running)" in Amendment 26 §10 is stale.
2. **F2 and Amendment 26 §1(b).** E022a's geometry gain is not supported. Paired u250−u0: K −1.99 [−4.99, +1.10], Kc −2.79 [−6.01, +0.61]. Only b2 and TB0r have K/Kc gains with UB < 0.
3. **F1 (and the summary).** "+0.9 to +1.2 lp with the teacher's ℓ" and "K +4 to +7" hold for the zero-shot tied rows T0, TB0 and TB0r only. Tied b1@u250 gives U +8.06 and K +10.41.
4. **C4 and Amendment 26 §1(d).** "95–100 under any representative calibration" holds for the heal epoch-1 means only. R1's own reference (S_W, R0 train_eval u0, 132 frames) gives points/mask = 60.1. The conclusion that only an explicit cap brings w_mask near 1 stands.
5. **Q6.** 8.9 lp is ARKitScenes' whole share of b2@u250's pooled U (26.78/3). The part due to Δℓ is about 4.4 lp: (26.78 − 13.60)/3.
6. **F8.** Reads took 76–149 s (b1/b2), not 72–141 s; solo u250 reads took 79–91 s.
7. **§4.0 sizes.**
   - (d) is 1.66 GB, (e) is 0.82 GB, and the total is 5.885 GB (headroom 7.71 GB, as stated).
   - E024's eval dumps (about 0.41 GB) bring the headroom at R1 start to about 7.3 GB.
   - The cumulative footprint after R1 + E027 + E028 + E029 is about 24.0 GB. E027w would bring it to about 26.2 GB, over the 25 GB code cap, so a second cleanup is needed. Candidate: E022a's input_stats.pt (1.43 GB), whose stats_sha256 matches b1's and can be recomputed bit for bit.
   - Before deleting (e), note that the common-mask analyses involving E017 can no longer be re-run from dumps.
   - In (b), delete only the .pt files.
8. **§5.2.** `build` is the method `HeadFit.build`; use the module functions `build_vitl/width/tied/heal`. Per-(frame, view) augmentation must call `heal.augment_moge` directly, because TrainStream keys its rng by sample index.
9. **E028 checks.**
   - The "U oracle within 1e-6" check must use per_image.csv. harness analyze's common-mask metrics come from float16 dumps (relative error about 1e-4).
   - Only vitl has frozen reads of train frames (VOD-E003 L1200_train). For students, test φ_S on dev frames against their frozen dev reads.
10. **E029.** Define Δ(x) = lp(x) − lp(X@u0), and put `encoder.output_projections` in "dense".
11. **Minor.**
    - C7: the session-1 elasticity is 0.74–0.87.
    - R1's "+0.9 GB while the prebuilt S_W waits" is probably already included in R0's 6.78 GB.
    - `--stop-after-updates` is a hidden flag, and each invocation ends with exit 3 'stopped' by design.
    - The tap objective "never sees ℓ", but it includes a CLS cosine term (heal.py l.1313) on the token the scale head reads.
