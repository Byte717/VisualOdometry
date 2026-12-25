# X35 result: KILL. The owner's Fisher-chosen loop does no work beyond skipping, and loses to random choices. Distilled loops elsewhere recover most of the loss, but not to "little loss".

Rules frozen at 6117629 before any number (`RULES.md`, review in `review/REVIEW.md`). One run on ilab3: Slurm 2109673, 77 min 45 s, every arm complete, 0 skipped steps. Records are in `results/run1/`.

The blind recount (`recount/`, own code, records only) agrees with every mark number to the 4th decimal.

## Marks (primary: AbsRel_K after distillation)
**Protocol for every number:** KITTI held-out, 200 photos from the 21 drives of 2011-09-26; MoGe benchmark cut 750×375; 3600 tokens; fp32 evaluation; raw metric depth, no alignment. K = true camera given, U = not given. Intervals are 95 %, drive-clustered, 10,000 redraws. The cut is −25.018 % of the backbone, net of deltas.

| test | value | result |
|---|---|---|
| control (planted, 63 photos) | distance to M′ 0.488 → 0.107 (×0.22; gain [0.312, 0.454]). AbsRel_K after/M′ 0.991 [0.979, 1.002] | **passes** |
| K1: L-F − S-F | **+0.0856** [0.0622, 0.1141] | true: skipping beats the loop |
| K2: L-F − mean(L-R) | **+0.1822** [0.1358, 0.2486] (seeds 0.103 / 0.114 / 0.170) | true: random beats Fisher |
| P1: 1 − L-F/L-U | −1.88 [−2.38, −1.43] | false |
| wrecked after (≥ 3× full) | L-F yes (3.47×), S-F no (2.51×) | not UNINFORMATIVE |
| **mark** | | **KILL** |

**About the control.**
- The planted teacher M′ is itself a poor depth model (AbsRel_K 0.807), worse than the control student's start (0.692).
- So "recovering M′'s error" means moving to M′'s outputs, and the student did: after 0.800, and the distance to M′ fell by 78 %.
- The two-sided ratio test passes on its own. The recipe can therefore find an exactly representable low-rank gap at this budget, and the KILL is not a failure of training.

## Every arm, before and after distillation
Same protocol. Untrained "before" sits beside each distilled number. Recovery = (before − after)/(before − full) in AbsRel_K.

| arm | removed | AbsRel K before → after | AbsRel U before → after | after/full (K) | recovery (K) | dist. to full (K) after |
|---|---|---|---|---|---|---|
| full | — | 0.0898 | 0.1868 | 1 | — | 0 |
| **L-F** (Fisher, loop) | 1–7 | 0.881 → **0.311** | 0.806 → 0.348 | 3.47 [2.64, 4.63] | 0.72 [0.61, 0.80] | 0.264 |
| **S-F** (Fisher, skip) | 1–7 | 0.883 → **0.226** | 0.817 → 0.624 | 2.51 [1.98, 3.30] | 0.83 [0.75, 0.88] | 0.193 |
| **L-U** (uniform, loop) | 2, 6, 9, 12, 15, 19, 22 | 0.716 → **0.108** | 0.634 → 0.110 | 1.20 [1.06, 1.41] | 0.97 [0.94, 0.99] | 0.073 |
| **L-R0** (random) | 2, 4, 5, 10, 11, 19, 23 | 0.824 → **0.103** | 0.835 → 0.104 | **1.15** [1.03, 1.32] | 0.98 [0.96, 1.00] | 0.067 |
| **L-R1** | 5, 6, 10, 11, 18, 20, 22 | 0.280 → **0.114** | 0.251 → 0.113 | 1.27 [1.11, 1.51] | 0.87 [0.79, 0.94] | 0.076 |
| **L-R2** | 1, 4, 8, 9, 13, 14, 19 | 0.858 → **0.170** | 0.713 → **1.727** | 1.90 [1.60, 2.32] | 0.90 [0.85, 0.93] | 0.152 |
| L-C (removal cost; description) | 2, 5, 10, 11, 13, 14, 15 | 0.720 → 0.120 | 0.756 → 0.118 | 1.34 [1.18, 1.53] | 0.95 [0.93, 0.97] | 0.083 |
| S-U (uniform, skip; description) | as L-U | 0.736 → 0.118 | 0.628 → 0.192 | 1.31 [1.11, 1.63] | 0.96 [0.91, 0.98] | 0.085 |
| X32 B (6 Fisher blocks, loop, 2 fitted scalars, **no training**) | 1, 2, 3, 4, 5, 7 | 0.861 | 0.761 | 9.6 | — | — |
| X32 B0 (the same, skipped, no training) | 1, 2, 3, 4, 5, 7 | 0.868 | 0.780 | 9.7 | — | — |

- No arm produced a bad (non-finite or ≤ 0) K pixel.
- No arm's student put a pixel below 0.1 m during training, so the soft-log tangent never came into play.

## What the numbers say (description; only the KILL is a mark)
1. **The loop does no work at the owner's choice.**
   - Frozen, L-F and S-F are equal: −0.0015 [−0.0063, +0.0028], as X32 found (B 0.861 vs B0 0.868).
   - Distilled, skipping wins by 0.086.
   - L-F is block 0 run eight times. Its deltas grew to ‖BA‖_F = 22–56, against 3–12 in every other arm, and still left 3.5× the full model's error.
2. **At scattered positions the loop helps a little in K and a lot in U.** This is description, not a mark.
   - K: L-U − S-U = −0.0095 [−0.0204, −0.0019].
   - U: −0.083 [−0.119, −0.053].
   - S-U is exactly L-U without the extra passes, so these are the cleanest loop-vs-skip numbers here.
3. **Where the blocks are removed matters more than the signal.**
   - Distilled, the scattered choices land at 1.15–1.27× full: L-R0, L-U, L-R1, L-C.
   - The choices that remove block 1 (L-F, and L-R2, which also removes 4, 8, 9 and others) land at 1.9–3.5×.
   - L-C, chosen by measured removal cost, is no better than uniform or the first two random draws. It beats L-F by 0.191 [0.142, 0.266].
4. **Distillation recovers most of the loss, but not to "little loss".** The best arm is L-R0 at 1.15× full [1.03, 1.32]. No arm meets X32's bar (upper bound ≤ 1.10).
5. **Distilling on the K loss alone leaves U mode unconstrained.**
   - L-R2's U error rose from 0.713 to **1.727** while its K error fell, and S-F's U stayed at 3.3× full.
   - Most distilled loop arms reach U AbsRel 0.10–0.12, below the full model's own 0.187.
   - That is not compression gain. The student was trained with KITTI's true focal on KITTI drives, and most likely learned the KITTI camera (hypothesis, untested). The same KITTI flattery applies to every distilled number (RULES §1).
6. **Training behaved.**
   - In every arm the loss fell from its first 50-step window (highest at step 50, lowest near the end). No arm's loss rose from the start, unlike X34's report for already-good arms; all X35 arms started wrecked.
   - 0 skipped steps, 0 non-finite steps.

## Cross-check with X33 (lead's request)
My in-run removal costs on the 64 calibration photos agree with X33's `out/cost_cal.json` (sha256 41bc8494…2e99, commit 9ca59f2):
- Spearman 1.000 over blocks 1–23;
- max |difference| 2.4e-8 in ΔAbsRel_K;
- the same 7 lowest blocks: 2, 5, 10, 11, 13, 14, 15;
- the same photo ids.

The two pipelines agree.

## Compute and storage
- **GPU:** probe1 1 min 7 s + probe2 1 min 10 s + main run 77 min 45 s = 80.0 min ≈ 1.33 GPU h (cap 1.5).
- **Distillation:** 9 × 1300 steps = 2594 s, plus two teacher caches (≈ 104 s each) ≈ 0.78 GPU h (cap 1.2).
- **Storage:** 415 MB on the cluster (`/common/users/$USER/vo/results/x35/`, including the trained deltas); 1.3 MB of records in this folder.

## Limits
- **One training seed per arm.** Seed-to-seed training noise is not in the intervals. K2's interval covers drive noise against the mean of three random draws, not the spread between draws (0.103–0.170).
- **One recipe, not tuned** (`DISTILL_RECIPE.md`). A longer or different recipe could move every arm.
- **KITTI only.** Distillation and test are both on KITTI, which flatters every distilled number, U mode especially. No claim of generalisation.
- **Not equal compute.** Loop arms run 24 block passes and skip arms 17. The marks are at equal parameters, not equal compute.
- **L-F is degenerate** (RULES §2): the KILL is about the owner's rule as X32 defined it. Lowest Fisher means the earliest blocks, and the loop there re-runs block 0.
