# VERIFY: adversarial check of DESIGN_E022_next.md (tag verify)

Checked 2026-12-25 11:35–12:10 -0500. Read-only on the repo and campaign. CPU only, peak RSS 170 MB. No MPS, no ViT-L load,
no downloads. The only CLI calls were `--help`. My scripts are in this folder's `verify/`:
- `v_trainlog.py`: F5, F8, C4 and H-α from the train logs.
- `v_perimage.py`: F3, F4, F1 Δℓ, C2 and the |s_i| brief, using per_image.csv only.
- `v_cf.py`: F1 table, F3 +2 lp, H28 interpolation, Q6 family split. It streams the float16 dumps.

These are my own implementations, not re-runs of synth/. Quick CIs use the teacher_eval.group_counts mechanics (seed
20261224, 10k draws), but the RNG labels differ, so they agree with the note's quick CIs only to about ±0.1 lp.

Verdicts: **C** = CONFIRMED, **W** = WRONG (correct value given), **U** = UNVERIFIABLE, **N** = confirmed, with a caveat.

## 1. State correction
| claim | verdict |
|---|---|
| E023 complete at 11:15 | C (11:15:55) |
| H23a TB0−T0 U +0.07 [−0.45, +0.57] | C. comparisons.csv point +0.075. events.jsonl and CURRENT_STATE round it to +0.08. |
| H23b +1.13 [−1.31, +3.83]; H23c not estimable (G23c rms 4.57 > 4.0) | C |
| E024 started 11:16 | C (11:16:02) |
| "~8.2 GB RSS at 11:17" | U. A transient reading; nothing was logged. |
| "E024 running" (also Amendment 26 §10) | **W (stale now).** VOD-E024_gates failed at about 11:34: `TypeError: Cannot convert a float64 Tensor to MPS` in `harness.mlp_errors` (l.2048). See VOD-E024_gates/summary.json and E024_logs/gates.log. Any fix changes harness.py, so the code identity changes before R1. Under Amendment 22 §2 / 25 §5, a review must state whether behaviour is unchanged, or R0 must be repeated. |

## 2. Measured findings
**F1** (exact counterfactual):
- `recover_depth` computes depth = z_rel·e^ℓ, and validity (z_rel > 0) does not depend on ℓ. So D ∝ e^ℓ holds exactly.
- log kc_factor = −fle to 3e-16.

| item | verdict |
|---|---|
| Every cell of the F1 table (6 rows × 6 columns) | C. Recomputed to ±0.01. |
| Quick CIs | C (approx.): T0 [−9.30, +0.27], W-ridge [−18.95, −4.74], b2u250 [−11.64, −2.30] |
| "every tied row sits at U +0.9 to +1.2 lp" with the teacher's ℓ | **W.** True only for the zero-shot tied rows T0, TB0 and TB0r. The tied b1@u250 row sits at +8.06 (K +10.41). The synth summary's "every tied trunk" has the same error. |
| "K keeps +4 to +7" | N. Same restriction (b1u250 K is +10.41). |

**F2**

| item | verdict |
|---|---|
| b2 numbers (A1 report l.179–183) | C |
| TB0r numbers | C |
| E022a levels (K 12.37→10.39, Kc 14.75→11.96, U +2.78 [−0.28, +6.05]) | C |
| E022a "improved geometry" | **W (overclaim).** Paired u250−u0 is K −1.99 [−4.99, +1.10] and Kc −2.79 [−6.01, +0.61] (VOD-E022_a_analysis/comparisons.csv). Both CIs include 0, so only b2 and TB0r have supported geometry gains. Amendment 26 §1(b) needs the same correction. |

**F3**

| item | verdict |
|---|---|
| +2 lp teacher shift lowers U by 2.43 | C (−2.43) |
| Teacher focal bias −4.16 lp; Argoverse2 −9.9 | C (−4.16 family-equal; frame mean −4.36; Argoverse2 −9.87) |
| T −1.21 vs L | C (−1.21 [−1.66, −0.74]) |
| W −1.33 vs L | C |
| \|fle\| change u250−u0 in four arms | C: a +1.83, a2 +1.69, b1 +1.88, b2 +1.70. All LB > 0. |

**F4**

| item | verdict |
|---|---|
| Both rows of the table | C, to 0.01 |
| Paired change, b1 | C (+0.68 [+0.18, +1.16]) |
| Paired change, b2 | C (−2.19 [−2.85, −1.56]) |
| "186/186" | C. diag reproduced the 186 comparisons.csv lines. |
| Interpretation: the tap objective "never sees ℓ" | N. True for ℓ itself, but L_heal includes 1−cos on the last tap's CLS (heal.py l.1313). That is the token the scale head reads. |

**F5**

| item | verdict |
|---|---|
| Reference batch = 4 Taskonomy frames (noxapater, edgemere, goodfield ×2) | C |
| Same reference batch in b1, b2 and R0 | C |
| "no invalid or sky region" | U, partly checked. In E003 L1200_train, the teacher mask is > 0.5 on 100% of GT-valid pixels, and GT coverage is 0.88–1.00. |
| Mask KL 3.5e-9 / 3.3e-9 / 2.3e-7 | C |
| Weights for b1, b2 and R0 | C |
| Mask share 68.5% / 38.1% | C |
| Mask term > 50% in 66/250 updates | C |
| Grad norm max 248 at u87, median 3.97, max/median 62× | C |
| grad_clip None | C |
| b1 per-epoch mask and points trends | C |
| b2 points monotone 0.0123→0.0079 | C |
| R0 train_eval numbers | C |
| "train-set mask KL about 1e-4" | N. Heal epoch-1 means are 1.26e-4 and 1.30e-4, but R0's full train set at u0 is 6.33e-4. |

**F6**

| item | verdict |
|---|---|
| CLS held-out rel 0.641→0.181 | C |
| Δℓ rms 12.48→12.86; bias +4.62→+1.70 | C |
| Zero prior: rms 15.34; vitl control 5.61 | C |
| "Any scale-path fix must target ℓ itself" | N. This is an inference from one W-bc case and should be labelled one. |

**F7**

| item | verdict |
|---|---|
| Footprint and cap | C. assets.footprint walk gives 23,178,817,511 B; DISK_CAP is 25e9; headroom 1.821 GB. |
| Session scratchpad 1.37 GB | C |
| heal and headfit check the cap before cache and checkpoint writes; teacher_eval checks before dumps | C |
| R1 would stop at its first write | C. The first R1 write is targets + S_L trunk = 3.757 GB > 1.82. It raises Stop('stopped', 'disk cap'), exit 3. |
| R1 components | C: targets 1.143, trunk 2.614, latest 0.319, heads 2×0.106 per subject, 17 dump rows |
| Dump size per row | N. Apparent size is 82,070,100 B (80,147 KiB). 80,352 KiB is du's allocated size. |
| 6.5 GB peak | C (6.53) |

**F8**

| item | verdict |
|---|---|
| b1 solo after resume: 143 updates + 1 read in 1857 s | C |
| Medians of the last 50 updates: 11.0 / 10.0 s | C |
| b1 driver 8.06, phys 10.49, RSS 5.32 GB | C |
| R0: 3.25 / 3.38 s per update; reads 136–159 s; ran concurrently with E022a (started 06:42) | C |
| "Reads take 72–141 s" | **W.** b1/b2 harness_reads.csv show 76–149 s (E022a: 78–164 s). Solo u250 reads took 79–91 s. |
| Solo ≈ 0.6× of concurrent (used for R1) | C. Measured solo/concurrent ratios are 0.56 (b1) and 0.64 (b2). |

**F9**

| item | verdict |
|---|---|
| 132 train frames (33 groups, 11 per family); 104 dev (26 groups) | C |
| Downloads 4,925,948,327 B; remaining 474,051,673 B | C |
| No other eligible RGB on disk | C. There are 236 npz files; vod/raw holds 6.6 MB of metadata only. |

**Brief re-check**

| item | verdict |
|---|---|
| U oracle values (A1 l.6, 54, 78, 126) | C |
| \|s_U\| family-equal: L 6.08, T 5.27, W 6.70, b2 7.17, a2 8.30 | C |

## 3. Hypotheses and contradictions
| item | verdict |
|---|---|
| H-α rival: quiet-update grad norm 4.23 vs 0.68 (6.2×) | C. Caveat: different trainable sets, so the norms are not commensurable. |
| H-α wording "generalised" | Should read "transferred to dev_select (K)". Dev is exposed and home-field. |
| H-β ρ = 0.42 | C (≈0.43 = 1 − (3.74/4.96)²) |
| H-δ sd ≈ 3.8 | C (3.74 / 3.84) |
| C1, C2, C3 | C. C2: teacher 5.93; students at u250 6.29–6.60; vs L +0.36 to +0.68. C3: diag.json task3 G_teacher_scale is 4.96; K/Kc with teacher ℓ are 7.23 / 10.04. |
| C4 | **W in part.** The heal epoch-1 ratios are confirmed (97.8 / 94.6; medians 165.5 / 251.1; w=1 shares 2.1% / 0.6%; 2/250 and 0/250). "Any representative calibration leaves w_mask at 95–100" is wrong for the headfit/R1 reference: R0 train_eval at u0 over 132 frames gives points/mask = 0.03806 / 6.33e-4 = **60.1**. The conclusion that only a cap brings w_mask near 1 still holds. Amendment 26 §1(d) "95–100" needs this caveat. |
| C5 | C |
| C6 | N. Linear dev-fit gives +6.49 vs +6.18. The cubic dev-fit gives +5.09 (recal.out). So "useless" applies to the affine fit only, and a Δℓ²-optimal fit is not an upper bound on U. |
| C7 | **W, trivial.** Session-1 elasticity is 0.74–0.87 (CURRENT_STATE), not 0.88. 0.60 is confirmed. |

## 4. Proposals: CLI, well-posedness, GT and splits, costs
**CLI.**
- E027 uses b1's command byte for byte (command.txt), plus a new directory. Every flag exists except `--mask-weight-max`, which is new code proposed in §5. Defaults confirmed: warm-up 50, accum 4. `$X` must be set in the shell.
- R1 flags exist. `--stop-after-updates` is **hidden** (`argparse.SUPPRESS`). It is in RESUME_FREE. Semantics confirmed: the stop fires after the next subject's trunk cache, u0 train_eval and u0 read, and writes latest.pt.
  - Each invocation therefore ends with status 'stopped' / exit 3. That is not a failure.
  - The invocation split vitl+S_T / S_B2+S_Wr / S_W is confirmed.
- Subject syntax and tags are confirmed: SL, ST-F9r101w+ps+rma7b4c1693e, SE-VOD-E022_b2_heal_width_heads-u0250, SW-Wobs-global+ridge, SW-Wflap-uniform+bc.
- `--weight-ref` is required. Without it, the reference would be S_T, the first non-vitl subject.
- The default h21_spec maps W to the first width subject (S_Wr). Role names B2 and Wr are valid.
- The `harness analyze --rows/--controls/--h17/--h17-early/--h17-zero` flags exist.
- comparisons.csv carries K and Kc for every (final, zero) pair.
- headfit `--resume` refuses a changed code identity.
- The G2 reference rows exist.
- Registered defaults: 1000 updates, reads 0/250/1000, lr 1e-4, batch 4, seed 0.
- The R0, b1 and b2 reference frames are identical, so G0 weights 1/100/0.855/4.985 are the expected outcome.

**Code-capability claims.**

Confirmed:
- `headfit.weights_rule(terms_u0, mode)`, `compute_weights`
- heal `head_weights()` (resume re-check at l.2639), `summary.loss`
- `harness.read_model`, `harness.controls`, `teacher_eval.Analysis.ratio_table`
- MoGe-2 scale_head is Lin–ReLU–Lin–ReLU–Lin, indices 0–4. It reads the backbone's last CLS, not the output projections.
- heal and headfit have no B0 splice support.
- Augmentation defaults are 0.5 / 1.0 / 0.5 / 0.1.
- E027–E029 and Amendment 26 are unused.

Wrong:
- "headfit.…/build" is the method `HeadFit.build`. The module-level builders are `build_vitl/width/tied/heal`.
- `heal.TrainStream` keys its rng by sample index ([seed, 0xA06, s]). The proposed per-(frame, view) rng must call `heal.augment_moge` directly.

**Well-posedness.**
- H27a/b/c, H28a–d, the R1 primaries and E027w are paired, in lp, one-sided 95%, on registered readouts, with thresholds fixed beforehand.

Issues:
1. **H27a** compares one training run against one other run. Its CI covers dev-frame sampling only, not optimisation variance. State this next to any attribution claim.
2. **R1.** S_B2 was selected for its dev K gain, and two primaries are read without correction (this is acknowledged).
3. **E028 pipeline check** "U oracle within 1e-6 relative" holds only on per_image.csv (full precision). harness analyze rebuilds common-mask metrics from **float16** dumps, where the measured relative error is about 8.5e-5. Specify per_image.csv, or use a 1e-4 tolerance. "vitl fit residual exactly 0" is really about 1e-7 in floating point; the 1e-6 gate is fine.
4. **E028 test** "φ_S view 0 reproduces the frozen read's ℓ for train frames": no student has a train-frame read; harness reads cover dev_select only. Only vitl has one (VOD-E003 L1200_train). Re-state: vitl against E003 L1200_train, and students on dev frames against their frozen dev reads.
5. **E029 rule** "|Δ(scale)−Δ(u0)| > |Δ(dense)−Δ(u0)|" is ambiguous. Define Δ(x) = lp(x) − lp(X@u0). Assign `encoder.output_projections` to "dense". Note that the two parts need not add up.
6. **teacherdist test** reproducing diag's CIs exactly needs diag's RNG labels. The point estimates reproduce.

**GT and splits.**
- No proposal uses GT or GT-derived scale at test time.
- F1 swaps in the teacher's ℓ and is labelled as a diagnostic.
- teacherdist uses only the GT-valid pixel set, descriptively.
- Training and fitting use train frames under the firewall. λ is chosen by LOGO-CV on train; G28 is train-only.
- Ranking is on dev_select. Confirmation is read once, as a gate (Amendment 23 R5). Separation holds.

**Cost and memory.**
- E027 about 1.0–1.2 h: C. E027 disk 2.52 GB: C.
- R1 3.5–4.3 h: N. 5 × 0.6 × 63–67 min plus builds is about 3.4–3.7 h.
- E028 forwards: C. forward_s is about 0.50 s, and 132 × 8 = 1056.
- Memory estimates not measured (U): R1's "2–4 GB transient" for the tied and heal builds, E028's ≤ 6 GB driver, and E028's ≤ 5.3 GB RSS.
- "+0.9 GB while the prebuilt S_W waits" is likely double-counted. R0's 6.78 GB driver peak was measured during SL, with S_W already prebuilt on MPS (compute_weights runs before the subject loop).

**§4.0 disk list** (apparent bytes):

| item | size | verdict |
|---|---|---|
| (a) | 2.009 GB | C |
| (b) | 0.307 GB | C |
| (c) | 0.644 GB | C |
| (d) | 1.658 GB | W (1.66) |
| (e) | 0.821 GB | **W (0.82)** |
| (f) | 0.446 GB | C |
| total | **5.885 GB** | W, not 5.86. Headroom 7.71 GB is confirmed. |

- **The headroom ignores E024's eval dumps.** About 5 rows × 82 MB = 0.41 GB brings it to about 7.3 GB at R1 start. The 7.0 gate passes by about 0.3 GB, and the R1 peak leaves about 0.8 GB.
- **The schedule does not fit under the code cap if E027w runs.** After cleanup and E024, the footprint is about 17.7 GB. Adding R1 retained 2.46 + E027 2.18 + E028 1.0 + E029 0.6 gives about 24.0 GB. Adding E027w (+2.2) gives about 26.2 GB, over 25 GB. A second cleanup is needed.
  - Candidate: E022a's input_stats.pt (1.434 GB). Its stats_sha256 (5914431f…) is identical to b1's and E017's, and heal recomputes it bit for bit.
- **AGENTS 25 GB working target.** With the session scratchpad (1.37 GB), the R1 peak is about 25.6 GB in total. That is under the 30 GB hard limit but over the target.
- **Consequences to record before deleting:**
  - (e) Deleting the E017 dumps makes the common-mask analyses involving E017 un-re-runnable from dumps: E017_heal_analysis, E022_a/a2 H22a/H22a2, heal_ab. per_image.csv survives.
  - (b) vod/smoke also holds run records (stdout, config, summary). Delete only the .pt files, or archive the records first.
  - (d) E017 tied input_stats can be recomputed bit-identically.

**Q6.**
- 474 MB is enough for about 28+28 groups (about 458 MB at ledger rates of 11.1 / 5.3 MB per group). The margin is thin: 16 MB.
- **"ARKitScenes Δℓ, which is 8.9 of b2's 13.0 pooled U lp" is W.** 8.93 is ARKitScenes' whole share of the pooled U (26.78/3). The part of it due to ℓ is (26.78 − 13.60)/3 ≈ **4.4 lp**. With the teacher's ℓ, ARKitScenes still sits at +13.6 lp.

## 5. Bottom line
- The core measurements reproduce: F1, F3–F6, the disk blocker, the reference-batch defect and the run costs.
- Errors needing correction:
  1. E022a's geometry gain is not supported (CIs include 0).
  2. "Every tied row/trunk +0.9 to +1.2" applies only to zero-shot tied rows.
  3. "95–100 under any calibration" is wrong for R1's reference, which gives about 60.
  4. Q6's 8.9 lp attribution should be about 4.4.
  5. Read times: 76–149 s, not 72–141 s.
  6. Disk item sizes: 5.885 GB total, and the schedule is over the cap if E027w runs.
  7. E024 has failed; it is not running.
  8. Two §5 API names: HeadFit.build is a method, and the per-view rng must use augment_moge.
  9. The E028 oracle tolerance and the train-read test.
- None of these changes the recommended order. All proposals are free of GT at test time and keep the splits separate.
