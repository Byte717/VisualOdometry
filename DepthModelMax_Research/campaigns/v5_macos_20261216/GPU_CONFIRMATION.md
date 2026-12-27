# GPU-side confirmation of HYB221 (P6): hand-off plan

Status: **plan, not a result.** Written 2026-12-26 under Amendment 33 §8 after the owner answered "both" (RULES.md, 2026-12-26). Nothing here has run on CUDA. Starting any GPU work is the owner's action: this campaign does not launch paid or remote compute.

## 1. What is being confirmed

**Candidate (single; frozen).** HYB221: MoGe-2 ViT-L with a tied, width-pruned backbone (closed form, no healing). The teacher's neck and heads are kept.

| Item | Value |
|---|---|
| Tensor package | `DepthModelMax_Research/.scratch/v5_macos_20261216/vod/exports/HYB221_opencheck_20261225/hyb221.pt`, 989,942,965 B, sha256 `d4700c602faaf0394ef18bdaf9012cf6db36bfce75deadcc24fd5a7deebebcaa` |
| Topology and aliases | `session_reports/hyb221_export_check/build.json` (20 shared references) |
| Backbone digest | `13b3f2688ee528382194c60b1d0fd984818c563230b3cb7e07a3df1f9cfddda2` (equals the E024 dev row) |
| Parameters | backbone 220,907,008; complete model 247,439,912; cap 248,176,158 (−25.03 % vs ViT-L's 330,901,544) |
| Reference rows | MoGe-2 ViT-L (teacher) and MoGe-2 ViT-B, pinned weights as in `research_reset/vodepth/teacher_eval.py` |

The package file sits in campaign scratch and is not committed. Copy it to the GPU host and check its sha256 before use.

**Evidence so far (Mac, MPS fp32, 1,200 tokens, common ≤ 0.4 MP, common mask, U = unknown focal).**
- dev_select (104 frames, 26 groups; read many times; home-field for the teacher): HYB221 − ViT-L, U raw AbsRel, family-mean log ratio = **+1.80 lp** [one-sided 95 % bounds −4.20, +7.33]. By family: ARKitScenes +13.5, Argoverse2 −7.5, Taskonomy −0.7. Not a parity claim.
- VOD-E033 (fresh groups, read once): see §6. It fills in after the run.

## 2. Reads the GPU side must do, in order (frozen now)

Each read is done once, on this candidate only. Nothing ranks candidates. Rows: S = HYB221, R = ViT-L, B = ViT-B. U and K come from one forward, 1,200 tokens, with the same scoring as the Mac harness (`research_reset/vodepth/teacher_eval.py`, E003 settings).

**A. dev-estimate, read once** (P6 step 2; VOD-PREREG §5).
- ARKitScenes, Argoverse2 and Taskonomy groups in vod1 buckets 90–99 that are not V6-locked and not exposed. The E002 plan lists 3, 9 and 22 groups (`manifests/vod_cohort_plan_a1.json`, `families.*.dev_estimate_groups`). Up to 4 frames per group.
- This is the only fresh read that includes Taskonomy. It is small: 34 groups will not decide non-inferiority. Its job is a gate and Taskonomy coverage.
- **Blocked in code by design.** `cohort.py` refuses to fetch dev_estimate (l.733-734, l.831-832, l.1258-1260), and `teacher_eval.py` refuses to score it (l.807-809, plus `analyze` at l.1558-1562); `teacherdist.py:201-205` refuses too. Do not edit those guards in place: that changes the code identity. Use a separate owner-gated script outside `research_reset/vodepth`. It requires an explicit owner record that pins the package sha256 and the plan hash. It writes a one-time "consumed" receipt, keeps the firewall and exposure checks, and scores with the public readout functions.

**B. Benchmark confirmation** (P6 step 3; REASONED_IDEAS.md §P6).
- `eval_baseline.py` (vendored at `research_reset/third_party/moge_pinned/moge/scripts/eval_baseline.py`, MoGe commit 74fbce05…) on `Ruicheng/monocular-geometry-evaluation` at revision 574610d77c0cc14d911a1ff46ec529ba934c8960.
- **Gate (a), as registered:** raw AbsRel and δ1 on NYUv2, KITTI, ETH3D (unlocked part), iBims-1, DDAD, DIODE and HAMMER, U and K. The equal-weight mean log ratio S/R must have an upper bound ≤ ln 1.02 (+1.98 lp), and no benchmark above 1.10.
- **Gate (b):** relative geometry on all 10 benchmarks.
- These benchmarks are exposed (AGENTS.md §10): earlier sessions read them. HYB221 has never been evaluated on them. Its design used dev_select only. State both next to every number.

**C. Final test:** only on a fresh cohort that the owner names. Otherwise there is no final test.

## 3. What exists and what must be written first

Exists:
- `eval_baseline.py` with `moge/test/{baseline,dataloader,metrics}.py`; the commit is verified in `research_reset/third_party/THIRD_PARTY.json`.
- The Mac reader for the package: `experiments/VOD-E033_logs/read_e033.py`. It rebuilds the topology from build.json, loads the package with `weights_only`, and checks the digest.
- vodepth device selection: `teacher_eval --device cuda` works, and an unavailable device falls back to CPU with a log entry.
- `harness.load_teacher(device)` accepts CUDA.

Must be written. None of these exist; each needs its own test before any read.
1. **Device-agnostic package loader** outside vodepth. `verify_hyb221_export.py` is MPS-only (`DEVICE = mps`, `torch.mps.synchronize`) and refuses any code identity except a1671169.
2. **CUDA path for the harness read.** `harness.py`, `heal.py` and the related tools accept only `mps|cpu` for `--device`. Either allow `cuda` in the read path only, or score with teacher_eval directly. Memory guards are MPS- and macOS-specific and do nothing on CUDA; add a CUDA memory guard.
3. **eval_baseline wrappers.**
   - A `Baseline(MGEBaselineInterface)` for HYB221: it builds `MoGeModel(**build.json config)`, restores the layout, loads the package and implements `infer_for_evaluation`, with `num_tokens` frozen at the registered value and fp32 (the default there is `use_fp16=True`; state any change).
   - The same wrapper for the ViT-L and ViT-B rows.
   - The gate (a)/(b) aggregator.
4. **`configs/eval/all_benchmarks.json`** from commit 74fbce05, with its hash recorded. Install the `pipeline` package at the pin in `research_reset/deploy/setup_environment.sh`.
5. **Data.** Benchmark sizes recorded so far (CAMP `download_ledger.json`): NYUv2 245,955,535 B; KITTI 248,798,343 B; DIODE 572,740,140 B; ETH3D 1,358,222,402 B. The others are not recorded. `research_reset/COMPUTE_BUDGET.md:157` estimates 30–60 GB for all 10 (unverified). The dataset card has no licence field; the underlying dataset licences apply (research use).

## 4. Launch shape (AGENTS.md §9)

- **One detached command:** `nohup setsid` with a PID or flock file. It runs setup, then preflight, then reads A and B, then the analysis. Reads start only after preflight passes. A failed preflight stops the chain and stays visible.
- **Preflight:**
  - the package sha256 and backbone digest;
  - CUDA available;
  - a one-frame smoke on the E024 probe frame `37735e05ee01fdfe`, compared with the Mac outputs to a stated tolerance. Bit identity across MPS and CUDA is not expected, so the tolerance is a registered number, not a judgement call.
- **Monitor:** a separate command that prints the phase, frames done, the latest log lines and any failure.
- **Reuse:** existing environments (`$MAX_VENV` / `$RR_VENV` patterns in `scripts/recover_v5.sh` and `research_reset/deploy/`). Never disturb another GPU job.

## 5. Decision rules (copied from VOD-PREREG Amendments 29 and 33; not new)

- **Parity margin:** non-inferiority of S vs R in U raw AbsRel at +3 lp (upper bound < +3), with family weights declared beforehand. Per-family guardrail: point < +8 lp. The export count must stay ≤ 248,176,158.
- **Precision:** about 220 independent groups give 80 % power at a true gap of 0 with dev's standard error (≈ 3.5 lp at 26 groups). §6 updates this from E033's measured variances.
- **What follows from P6:**
  - **Gate (a) pass and the dev-estimate guardrail pass:** HYB221 can be described as matching ViT-L within the stated margin on those benchmarks, at 25 % fewer parameters. Exposure must be stated.
  - **Any fail:** report it as a negative result. The GPU recipe then goes to healing with per-group learning rates (E032) and the per-image scale head, followed by a new single candidate.

## 6. VOD-E033 result and sizing

**Setup.** 91 fresh groups (ARKitScenes 51 × 2 frames, Argoverse2 40 × 1), read once on the Mac at code identity 5191b9f7. Protocol: MPS fp32, 1,200 tokens, common mask, two families with equal weight. Sources: `experiments/VOD-E033_analysis/report.txt` and `experiments/VOD-E033_logs/h33d_robust.json`.

| Test | Measured (lp) | Verdict |
|---|---|---|
| H33a: U raw, S − R, two-family | +0.18 [−3.90, +4.03] | inconclusive (margin +3) |
| H33b: ARKitScenes | +13.30 [+6.82, +19.36] | **fail** (guardrail +8) |
| H33c: Argoverse2 | −12.94 [−17.88, −8.07] | supported |
| H33d: robust companion (median of per-group log ratios) | −4.79 [−8.59, +0.06] | disagrees with H33a; H33a decides |
| K raw, S − R | +6.59 [+2.91, +10.38] | descriptive |
| U oracle (shape), S − R | +3.87 [+2.57, +5.22] | descriptive |
| U raw, S − ViT-B | −19.21 [−25.35, −13.45] | descriptive |

All three registered predictions held.

**What it means.** The near-zero two-family number hides two systematic effects of opposite sign, and both replicated on fresh groups:
- **Argoverse2.** The teacher under-estimates focal by about 11 % (mean log focal error −0.111 for both ViT-L and ViT-B). HYB221's error is −0.015. With the focal given (K), Argoverse2 is level (−1.0).
- **ARKitScenes.** HYB221 is worse even with the focal given (K +14.2), and its shape error is worse too (oracle +6.5).

So HYB221 is not yet a uniform match for ViT-L. It beats ViT-B clearly.

**Sizing for a powered parity read.** Target: non-inferiority at +3 lp, 80 % power at a true gap of 0, so the pooled SE must be ≤ 1.21 lp. The per-group SDs are taken from E033 (ARKitScenes 27.2 lp with 2 frames per group; Argoverse2 18.9 with 1 frame) and from dev (Taskonomy 17.5 with 4 frames; crude).
- **Three families, optimal allocation:** about 133 + 92 + 85 = **310 groups**.
- **Two families only:** 216 + 150 = 366 groups.

dev-estimate has only 34 groups, so the powered read needs a cohort the owner rules on. One option is the exposed train-bucket groups (ARKitScenes 404, Argoverse2 377): earlier S-sessions read them, HYB221's design never did. The other is a new, owner-named source. Until then, P6 = dev-estimate (gate plus Taskonomy coverage) and the benchmark gate (a), both read once.

## 7. VOD-E034: the powered parity read on evaluated groups (Amendment 34, 2026-12-26)

The owner ruled "Use evaluated groups". This changes the §6 sizing:
- **No Taskonomy arm.** Only 1 evaluated Taskonomy train building remains after the exclusions, so the three-family ≈ 310-group design is not available.
- **Registered design:** two families, **216 ARKitScenes groups × 2 frames + 150 Argoverse2 groups × 1 frame**, a projected SE of 1.21 lp.
- **Frozen list:** `experiments/VOD-A34_cohort/a34_groups.json`.
- **Excluded:** all 33 groups that built HYB221, the 26 dev_select groups, the 91 E033 groups and V6-locked groups.
- **Taskonomy confirmation** stays with dev-estimate (P6 step 2).

**State:**
- The driver (`experiments/VOD-E034_logs/`, README_E034.md) runs on mps, cuda or cpu.
- G34a and G34b passed on the Mac. The plan is frozen (366 groups, projected 1.755 GB).
- On a CUDA box, G34b uses |a − b| ≤ 1e-3·max(|a|,|b|) + 1e-4 (Addendum 34.2), with TF32 off and a device assertion per row.
- The box runs its own G34b and plan with fresh state. Do not ship `VOD-E034_logs/done/`, status, logs, the Mac plan or the Mac ledger.

**What the box needs:**
- the working tree (commit or rsync);
- the HYB221 package and both MoGe-2 weights at their repo-relative paths;
- the owner's licence acceptance;
- one detached command.

README_E034.md "Linux CUDA box" lists the exact files, sizes, hashes and commands. Nothing has run on CUDA yet.

**Claim rule (Addendum 34.1).** Parity needs H34a supported AND every family point < +8 lp. E033 predicts an ARKitScenes guardrail failure, so the expected outcome is "no parity claim". The read is for precision on the two family effects and for the K-readout test H34e.

## 8. VOD-E034 result (2026-12-26 17:42 -0500)

E034 ran on the Mac after the owner raised the cap.
- **Result:** no parity claim. Two-family U +1.85 [−1.20, +4.82]; ARKitScenes +9.48 (guardrail fail); Argoverse2 −5.78 [−10.06, −1.48]; K +4.81 [+2.41, +7.21]; oracle +4.60 [+3.47, +5.76].
- **Consequences for the GPU side:**
  1. A powered parity test at +3 lp needs about 820 two-family groups at E034's spreads. Plan cohorts from E034's per-group SDs (ARKitScenes 37 lp with 2 frames, Argoverse2 32 lp with 1 frame), not E033's.
  2. The recipe's first item is indoor shape, recovered by distillation on many varied indoor images, plus a ground-truth focal/scale term against the teacher's outdoor focal bias. The scale head comes after.
  3. Judge candidates on U, K and oracle together.
  4. dev-estimate stays sealed. These 366 groups are spent for HYB221.
