# X34 result: KILL on the pre-registered distilled read; with no training, Fisher-guided width pruning matches the full model at −24.8 %

Run: Slurm job 2109710 on ilab3 (RTX 4500 Ada), 2026-12-25, 61.9 min, exit 0. Code is frozen at 44cfde4 (RULES sha256 46bbaa32…, x34.py 812e4867…). Records: `results/main1/records.jsonl` (sha256 5f1a690b0e1c938618ccb71be020dd93660aa8da0f54c726eb0c4cfcd9df5300). The verdict comes from `code/analyze.py` (`results/main1/analyze.out.txt`, `verdict.json`). A blind recount with its own code (`recount/recount.py`) agrees on every verdict number.

**Protocol of every number below:**
- KITTI held-out set: 200 photos from the 21 drives of 2011-09-26 (X32's split);
- MoGe benchmark cut 750×375, 3600 tokens, fp32;
- raw metric depth, no alignment;
- K = true intrinsics given (the primary metric), U = intrinsics unknown;
- intervals are 95 % and drive-clustered (10,000 redraws of the 21 drives).
- "+KD" means distilled with the shared recipe (DISTILL_RECIPE.md, commit 2c20b04) on the 7 calibration drives. That is KITTI, so it flatters a KITTI test.
- Every pruned arm removes 75.59 M of the backbone's 304.37 M parameters: −24.8 % of the DINOv2 backbone, −24.5 % of MoGe's encoder module, −23.2 % of the whole model.

## 1. Verdict (pre-registered: AbsRel_K on the distilled arms, RULES §5)
**KILL.** After equal distillation, W-F's allocation is within the noise of random allocation.

| condition | value | holds? |
|---|---|---|
| 1. W-F+KD beats W-U+KD by ≥ 10 % | r = 1 − 0.1175/0.1286 = +0.086 [+0.041, +0.131] | no (r < 0.10) |
| 2. W-D+KD worse than W-U+KD | −0.0103 [−0.0145, −0.0067] | no: the inverse is *better* than uniform |
| 3. W-F+KD beyond the noise of W-R+KD | W-F+KD − W-R0+KD = −0.0006 [−0.0028, +0.0012] | no: within noise, so **KILL** |
| informative floor | W-U+KD 1.43× full, W-F+KD 1.31×, W-R0+KD 1.32×; no bad pixels | informative |
| planted control | units ranked 1–19 (limit 82), heads 2 and 1 | passed |

- **Only one distilled W-R seed ran.** W-R1 and W-R2 were not distilled: the time gate stopped at 61.8 min, as RULES §7 foresaw. So the seed-to-seed spread of the distilled allocation is not measured.
- **The brief's literal pass** (conditions 1 and 2) is not met.

## 2. What the run shows (description; RULES §6)
**All arms, AbsRel (mean |ln scale| beside it), K and U; ratio to full in K with its interval:**

| arm | what | AbsRel K | AbsRel U | \|e\| K | d_ref | K / full |
|---|---|---|---|---|---|---|
| full | MoGe-2 ViT-L | 0.0898 | 0.1868 | 0.033 | 0 | 1 |
| **W-F** | Fisher allocation, Fisher saliency, mean compensation | **0.0881** | 0.1480 | 0.046 | 0.062 | **0.98 [0.87, 1.10]** |
| W-G | global saliency ranking | 0.0930 | 0.1945 | 0.041 | 0.036 | 1.04 [0.97, 1.10] |
| W-C | LS-repair (CORP-like, my reconstruction, not CORP) | 0.0970 | 0.2078 | 0.041 | 0.028 | 1.08 [1.02, 1.16] |
| W-S | uniform counts, Fisher saliency | 0.1089 | 0.2095 | 0.060 | 0.064 | 1.21 [1.10, 1.36] |
| W-R0 / R1 / R2 | random allocation | 0.110 / 0.509 / 0.190 | 0.207 / 0.619 / 0.347 | | | 1.23 / 5.67 / 2.11 |
| W-D | inverse allocation | 0.3688 | 0.5053 | 0.427 | 0.503 | 4.11 [3.59, 4.67] |
| W-U | uniform, magnitude ranking | 0.6368 | 0.7617 | 1.062 | 1.160 | 7.09 [6.18, 8.10] |
| W-F0, W-U0 | as W-F, W-U without compensation | 0.8435, 0.8160 | 0.680, 0.795 | | | 9.4, 9.1 |
| ViT-B | MoGe-2 ViT-B as released (104.7 M) | 0.1425 | 0.2156 | 0.071 | 0.076 | 1.59 [1.47, 1.71] |
| ViT-S | MoGe-2 ViT-S as released (35.1 M) | 0.1443 | 0.2254 | 0.068 | 0.077 | 1.61 [1.49, 1.74] |
| W-F+KD | | 0.1175 | 0.4454 | 0.057 | 0.084 | 1.31 [1.10, 1.66] |
| W-U+KD | | 0.1286 | 0.9979 | 0.059 | 0.095 | 1.43 [1.23, 1.74] |
| W-R0+KD | | 0.1181 | 0.4621 | 0.058 | 0.085 | 1.32 [1.10, 1.69] |
| W-D+KD | | 0.1183 | 0.1379 | 0.054 | 0.083 | 1.32 [1.15, 1.59] |
| W-C+KD | | 0.1178 | 0.4484 | 0.058 | 0.082 | 1.31 [1.11, 1.65] |

### 2a. With no training, the signal works and the model keeps its error
- **W-F matches the full model at −24.8 %,** with no training, using only 64 calibration photos.
  - AbsRel_K 0.0881 against 0.0898, ratio 0.98 [0.87, 1.10]. By the pre-registered rule (upper bound ≤ 1.10) this is "little loss", by a margin of 0.0004.
  - It beats the released ViT-B by 0.054 [0.038, 0.070] in K and 0.068 [0.048, 0.086] in U.
  - X32's depth cuts at the same size wreck the model (≥ 3× full; §4).
- **Allocation by block Fisher beats random and inverse allocation** at no training:
  - W-F − mean(W-R0–2) = −0.18 [−0.20, −0.17]; W-F is below all 3 seeds;
  - the inverse W-D is 4.1× full.
  - The no-training family's pre-registered label is nevertheless **UNINFORMATIVE (W-U wrecked)**: the uniform-magnitude arm is 7.1× full, so "beats W-U" means nothing.
- **Decomposition (K):**
  - **The per-unit ranking matters most:** Fisher saliency against weight magnitude at uniform counts, W-S − W-U = −0.53 [−0.55, −0.50]. Saliency and magnitude rank units almost unrelatedly (Spearman −0.11, median over blocks).
  - **Allocation adds** W-F − W-S = −0.021 [−0.031, −0.011], about −19 %.
  - **The global ranking W-G** equals W-F within noise (+0.005 [−0.003, +0.012]). In U it is worse (+0.046 [0.038, 0.054]).
  - **Mean compensation is essential:** without it W-F is 9.4× full (W-F0 − W-F = +0.755 [0.724, 0.781]).
- **Where the cut goes.**
  - Block Fisher tracks depth: Spearman 0.89 with the block index, as X32 found; split-half 0.975.
  - W-F therefore hollows out blocks 0–7 and keeps blocks 8–23 almost whole:

    | blocks 0–7 | heads kept of 16 | units kept of 4,096 |
    |---|---|---|
    | 0 | 2 | 453 |
    | 1 | 5 | 1,169 |
    | 2 | 1 | 349 |
    | 3 | 5 | 1,343 |
    | 4 | 7 | 1,808 |
    | 5 | 2 | 592 |
    | 6 | 8 | 2,049 |
    | 7 | 5 | 1,314 |

    Block 11 keeps 13 heads and 3,187 units; every other block from 8 to 23 is kept whole.
  - The global saliency ranking (W-G), which never looks at block scores, cuts the same early blocks.
  - So, for width pruning with mean compensation, the earliest blocks are the most compressible. That contrasts with X32's whole-block removal, where they hurt most. Tap 5 keeps 2 heads and 592 units in W-F.
  - **Reliability:** the unit and head saliencies have split-half Spearman 0.85 and 0.80 (median over blocks).
- **The CORP-like baseline W-C** (MLP units only, ridge repair) is 1.08× full. W-F − W-C = −0.009 [−0.018, +0.001], within noise in K. In U, W-F is better by 0.060 [0.043, 0.075].
- **U mode:** W-F's U AbsRel, 0.148, is below the full model's 0.187 (ratio 0.79 [0.72, 0.86]). This is description only; I have no explanation that I have checked.

### 2b. The shared distillation made the good arms worse and erased the differences
- **Distillation pulled every arm to about 1.31× full (0.1175–0.1183),** except W-U+KD at 1.43×. W-F went from 0.088 to 0.118 in K and from 0.148 to 0.445 in U. Its distance to the teacher grew from 0.062 to 0.084, while its training loss fell to 0.0035.
- **Recovery** is only meaningful for arms that started far from full: W-U 0.93 [0.88, 0.96], W-D 0.90 [0.82, 0.95]. For W-F, W-R0 and W-C the "recovery" is undefined or negative, because they started at or near full.
- **The KILL is therefore about this recipe as much as about the signal:** after it, allocation no longer matters because every arm lands on the same floor.
- **U mode after distillation:** the error grew for W-F, W-R0, W-C and W-U (it improved for W-D). The loss supervises only K-mode depth (the true focal), so nothing holds the model's own focal recovery in place.
- **Likely causes, as hypotheses not tested:**
  1. AdamW at one rate (3e-5) on all 228 M block parameters, including LayerScales and norms, so the early, sign-like steps move every weight;
  2. a bf16 training forward against fp32 evaluation;
  3. the K-only loss (U mode);
  4. 165 photos seen about 4 times.
  - The first 50 steps already average a loss of 0.075 for W-F, far more than its no-training distance to the teacher suggests. That points at 1 or 2.
  - A diagnostic of about 3 GPU min would separate them: the distillation loss of full and of W-F on 20 pool inputs, in fp32 and in bf16, with no step taken. It is proposed below, not run.
- **Recipe settlement (lead, 2026-12-25):** the share of teacher-valid pixels dropped because the student's depth was ≤ 0 or not finite was **0.0 in every distilled arm**, at every 50-step window. Under the lead's rule (< 1 %), X34's drop rule (2c20b04) and X35's soft log (6117629) are equivalent for cross-family comparisons.

## 3. Limits
- **One set, one model:** KITTI (development use) and MoGe-2 ViT-L. The compensation means and saliencies come from KITTI calibration drives, so the no-training result may lean on in-domain calibration. Other sets are untested.
- **"Little loss"** for W-F holds by 0.0004 on the interval's upper bound; the point estimate is 0.98×.
- **Random allocation is high-variance** (1.2×, 5.7× and 2.1× full for the three seeds). Only one seed was distilled.
- **W-C is not CORP:** no query/key cut, KITTI calibration, and my reading of the paper through a lookup. CORP's own code was not run.
- **ViT-B and ViT-S** are much smaller than a −25 % ViT-L (104.7 M and 35.1 M against 250.6 M for the whole pruned model). The comparison is the lead's yardstick, not an equal-size one.
- **The distilled read used a recipe** that made the best arm worse. The KILL should be read with §2b.

## 4. Comparison with X32 (brief item 4; read after §§1–3 were written)
`code/compare_x32.py`, frozen in 44cfde4, run on X32's `results/run1/records.jsonl` (sha256 d78e589b…). Output: `results/compare_x32.json`.
- **Same photos, same full model:** the two runs' full arms agree photo by photo (largest AbsRel_K difference 0.0).
- **Best arm against best arm, at equal size** (X34's arms are 36 parameters smaller than X32's P*), no training, AbsRel_K:

  | | best arm | AbsRel_K | over full |
  |---|---|---|---|
  | X34 | W-F | 0.0881 | 0.98 |
  | X32 | C_B (evenly spread loop) | 0.2825 | 3.15 |

  - Difference X34 − X32: -0.194 [-0.209, -0.180];
  - ratio X34/X32: 0.31 [0.26, 0.37].
- **X32's arms (AbsRel_K, no training):** C 0.604 · A 0.361 · D_A 0.674 · E_A0 0.744 · E_A1 0.608 · E_A2 0.363 · B 0.861 · C_B 0.283 · D_B 0.789 · E_B0 0.874 · E_B1 0.719 · E_B2 0.769 · B0 0.868 · Bp 0.848.
- **Reading:**
  - At −24.8 % with no training, removing width with a per-unit Fisher ranking and mean compensation keeps MoGe-2's error.
  - X32's whole-block options, low rank and loops alike, cost at least 3× the full model's error.
  - The two differ in more than the signal: X34 also repairs with means and chooses individual units.
- **Distilled comparisons with X32b and X35:** the lead's synthesis, on the shared recipe. The recipe settlement in §2b applies: dropped pixels were 0.0 %, so the drop rule and the soft log count as equivalent.

## 5. Compute and records
- **GPU:** five smoke runs (calibration photos only) took 7.3 min; the main run took 61.9 min. Total **1.15 GPU h** of the 1.5 cap.
- **Downloads:** MoGe-2 ViT-B (419 MB) and ViT-S (141 MB), sha256 checked, kept in the cluster's shared weights cache.
- **Repository:** about 10 MB in `results/main1/`; no depth maps or weights.
- **Review:** two pre-freeze rounds by one fresh reviewer (`review/REVIEW.md`), five smoke runs (`review/SMOKE.md`), and the blind recount (`recount/`).

## 6. Addendum, 2026-12-25 (post hoc, exploratory; approved by the lead after §§1–5): why the recipe made W-F worse
`code/diag_recipe.py`, Slurm job 2110008, 2.8 GPU min. Output: `results/diag1/`.
- **What was run.** W-F was rebuilt exactly from this run's `plan.json` and `saliency.npz`. The probe is the recipe's loss on the first 20 calibration photos, against the fp32 teacher; no held-out photo was read.
- **Step 0: bf16 is not the cause.** The full model under bf16 autocast is 4e-5 from its fp32 self, and W-F's loss is the same in fp32 and bf16 (0.0133). W-F's loss on the pixels with LiDAR truth is half its loss on all teacher-valid pixels (0.0061), so the recipe trains mostly on pixels the metric never scores.
- **50 recipe steps (still inside the warm-up) triple the error,** in every variant:

  | variant | training loss, first 10 → last 10 steps | probe after 50 steps (teacher-valid / LiDAR pixels) | matrices moved (relative) |
  |---|---|---|---|
  | A: recipe (all block parameters, bf16) | 0.017 → 0.055 | 0.041 / 0.022 | 0.55–0.60 % |
  | B: all block parameters, fp32 | 0.017 → 0.068 | 0.071 / 0.063 | 0.59–0.64 % |
  | C: only the 4 weight matrices, bf16 | 0.017 → 0.096 | 0.044 / 0.023 | 0.56–0.61 % |

  Norms, biases and LayerScales moved by about 1e-4 relative or less.
- **Reading:** AdamW's early steps at the recipe's "pretrained" rate (3e-5, batch 1) move the pretrained weight matrices in a direction driven by noise, and that alone wrecks a student that starts near the teacher. Neither bf16 nor the small parameters are needed for it. This concerns any arm that trains pretrained matrices with the recipe. Not tested: a lower rate or a larger batch. The lead was told on 2026-12-25.

## 7. Addendum, 2026-12-25: the KITTI no-training result does not transfer (X34b, commit 013103c)
X34b ran this W-F, mask frozen, on six other exposed sets: whole photos, 1,100 photos, a pre-registered mark, and a blind recount.
- **Verdict: KILL.** AbsRel_K is 1.22× the full model's [1.18, 1.28], as the mean of the six set ratios; the worst set is DDAD, at 1.43.
- **Against ViT-B:** W-F does not beat the makers' ViT-B (W-F/ViT-B 1.10 [0.99, 1.22]).
- **Reading:** §2a's "matches the full model" holds on KITTI only and must not be read as a general result. See `X34b_width_offkitti/RESULT.md`.
