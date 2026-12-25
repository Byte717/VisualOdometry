# X34b result: KILL. Off KITTI, X34's no-training W-F is 1.22× the full model's error; its KITTI result does not transfer

**Run:**
- Slurm job 2110120 on rlab3 (RTX A4000), 2026-12-25, 60.4 min, exit 0.
- Frozen at 181ff89 (RULES sha256 ea68dd68…, x34b.py efd01d47…).
- Records: `results/main1/records.jsonl`. The mark comes from `code/analyze_b.py` (`results/main1/analyze.out.txt`, `verdict.json`).
- Blind recount: see §4.

**Protocol of every number:**
- the six exposed sets other than KITTI, whole photos as in X22 (stored photo, stored depth);
- up to 200 photos per set spread over places, 1,100 photos in all;
- MoGe-2 at 3600 tokens, fp32; raw metric depth, no alignment;
- K = the true camera given (the primary), U = the camera not given;
- each set's value = the mean over places of the place means;
- intervals are 95 %, from 10,000 paired redraws of places within every set.

**What W-F is:** X34's arm, exactly as built from 64 KITTI calibration photos (mask frozen, `wf_mask.npz`). It removes 96 heads and 24,600 MLP units, −24.8 % of the backbone, with mean compensation and no training. All three gates passed:
- G2: it reproduces X34's own records on KITTI to within 4.8e-7;
- G3: the full model reproduces X22's whole-photo errors to within 8.9e-5;
- G1: the zeroed-entry count is exact.

## 1. Mark (pre-registered, RULES §4)
**KILL.** r = the mean of the six per-set ratios AbsRel_K(W-F)/AbsRel_K(full) = **1.224 [1.178, 1.280]**. The lower end is above 1.10. The ratio of the set-equal means is 1.203 [1.139, 1.281]. The worst set is DDAD, at 1.43.

| set (photos / places) | full | W-F | W-F / full | ViT-B | W-F-mix † | CORP-code † |
|---|---|---|---|---|---|---|
| NYUv2 (200 / 141) | 0.0671 | 0.0796 | 1.185 [1.128, 1.248] | 0.0767 | 0.0806 | 0.4372 |
| ETH3D (200 / 10) | 0.1051 | 0.1367 | 1.301 [1.135, 1.468] | 0.1520 | 0.1320 | 0.2696 |
| iBims-1 (100 / 100) | 0.0949 | 0.1121 | 1.181 [1.075, 1.284] | 0.1088 | 0.1001 | 0.3345 |
| DDAD (200 / 42) | 0.1284 | 0.1831 | 1.426 [1.344, 1.516] | 0.1509 | 0.1995 | 0.1559 |
| HAMMER (200 / 7) | 0.2410 | 0.2580 | 1.071 [0.935, 1.314] | 0.1733 | 0.2020 | 0.2450 |
| DIODE (200 / 16) | 0.1641 | 0.1935 | 1.180 [1.086, 1.297] | 0.2078 | 0.1736 | 0.2612 |

† The description arms ran in pass 2. They cover 792 of the 1,100 photos (in round robin, so every set is in step), and their pooled ratios are computed on those paired photos.

**Checks:**
- no photo lacked truth;
- no pixel prediction was non-finite or ≤ 0 in any arm;
- all 1,100 photos were done for full, W-F and ViT-B.

## 2. Description (never verdict)
- **Every set loses.**
  - Five of the six set ratios lie between 1.18 and 1.43, each with an interval above 1. HAMMER's 1.07 [0.94, 1.31] includes 1.
  - On KITTI (X34), W-F was 0.98× [0.87, 1.10]. The KITTI-calibrated cut that kept KITTI's error does not keep it elsewhere.
  - The metric scale suffers too: mean |ln scale| (K) rises from 0.099 to 0.120.
- **Camera not given (U):** r = 1.271 [1.194, 1.342], worst set ETH3D at 1.72; DIODE 0.91 [0.76, 1.06].
- **Against the makers' ViT-B (104.7 M parameters against W-F's 250.6 M):**
  - ViT-B is 1.149 [1.072, 1.277] × full;
  - W-F/ViT-B is 1.100 [0.986, 1.217] in K and 1.151 [1.003, 1.333] in U.
  - So W-F does not beat ViT-B, which is 2.4× smaller. By the lead's yardstick, this −25 % ViT-L is not worth having without training.
- **W-F-mix**, W-F's rule recalibrated on a mixed indoor and outdoor pool (16 KITTI, 16 NYUv2, 16 DIODE, 16 DDAD photos, from places kept out of the test; partly in-domain):
  - 1.182 [1.131, 1.245] × full;
  - W-F/W-F-mix is 1.051 [1.026, 1.079].
  - Recalibrating on photos like the test sets removes only about a fifth of the loss. The loss is not mainly a KITTI calibration effect.
  - Its Fisher allocation again hollows out blocks 0–7 (heads kept 2, 5, 1, 4, 6, 3, 10, 5).
- **CORP-code**, CORP's own code (c3f2a57, its DINOv2 example: MLP units only, global schedule, 1,369 tokens per image; calibrated on the same 64 KITTI photos):
  - **2.77 [2.50, 3.22] × full**; NYUv2 alone is 6.5×; mean |ln scale| (K) is 0.32.
  - CORP's own validation reported a backbone feature cosine of 0.992, so the features stay close while MoGe-2's metric depth breaks.
  - This fits the lookup's note that CORP's published depth numbers were median-scaled.
  - W-F/CORP-code is 0.645 [0.529, 0.824].
  - (X34's CORP-like reconstruction W-C, 1.08× on KITTI, was not run here.)

## 3. Limits
- **Exposed sets,** development use. This result limits X34's KITTI description; it does not establish a claim on fresh data.
- **At most 200 photos per set;** HAMMER (7 places) and ETH3D (10) have wide set intervals.
- **One model, no training.** The recipe that would train W-F (DISTILL_RECIPE 2c20b04) was shown in X34 §6 to damage W-F itself (AdamW on the pretrained matrices).
- **The card:** the run was on an RTX A4000, not X34's RTX 4500 Ada (the lead's decision, `RUN_LOG.md`). Every comparison in the mark is paired within this run, and G2 shows the rebuilt W-F matches X34's KITTI records to 4.8e-7.
- **The description arms** cover 72 % of the photos.

## 4. Blind recount
A fresh agent (Sonnet) wrote `recount/recount_b.py` from the frozen definitions alone, without opening X34b's code or outputs; only the data path was made relative here. It agrees on everything:
- the photos per set (all 1,100, none excluded);
- the six r_s (1.1854, 1.3007, 1.1810, 1.4262, 1.0707, 1.1796);
- r = 1.2239 [1.1783, 1.2816];
- the completeness rule (passed);
- the mark: **KILL**;
- the ratio of set-equal means, 1.2029, and ViT-B's mean of ratios, 1.1494.

## 5. Compute and records
- **GPU:** smoke runs 11.0 min plus the main run 60.4 min = **1.19 GPU h**, inside the lead's raised cap of 1.3 h.
- **Repository:** `results/main1/` holds about 3 MB (records, logs, mix_mask.npz, corp.log). No depth maps or weights.
- **CORP code:** kept on the cluster outside the repository; per-file hashes in `corp_files.sha256`.
