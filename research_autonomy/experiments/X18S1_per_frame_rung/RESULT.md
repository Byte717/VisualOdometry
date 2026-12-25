# X18-S1 result: the per-frame rung

**Verdict (RULES §5, frozen in `0ca383d`): inconclusive.** One central depth reading per frame (Z1) does not pass, is not killed, and does not show that it beats the true camera. It helps a lot on ARKit and ETH3D and is very harmful on AV2.

Labels that apply to every number here:
- **Ceiling.** Every reading is sampled from the truth depth plus made-up noise, so every number is a truth-sampled ceiling. Nothing here is a claim about real hardware; questions about real sensors stay with X28.
- **Exposed data [E].** All three families are exposed. ARKit and AV2 are in MoGe-2's training data.
- **Protocol.** MoGe-2. Arm P is the devpack: ARKit 800 frames / 20 visits, AV2 799 / 20 drives, ETH3D 373 / 10 scenes. Each frame's size error is e = median ln(pred/true). Score = mean |e − ĉ|. Frames weigh equally within a place, places within a family, families in the pool. 95% intervals come from 2,000 place redraws per family, paired.

Run: 2026-12-25 00:55 EST, 538 s, exit 0, git HEAD `0ca383d`, program sha256 b9fd62c5…, RULES sha256 bfe7692a…. Raw output: `out.txt`; `err.txt` is empty apart from the exit line. The blind recount (`recount/`) agrees on every verdict-bearing number.

## 1. The marks (Z1, σ .02 in ln z)

| | value [95%] | needed | holds |
|---|---|---|---|
| (i) D(K+Z1 − R5\*), pooled | +.0147 [−.0039, +.0352] | upper end < 0 | no |
| (i) K+Z1 gain over R5\*, by family | ARKit +36.9, AV2 −323.5, ETH3D +48.6 | ≥ 10 in 2 of 3 | yes (2 of 3) |
| (ii) D(U+Z1 − R4), pooled | +.0061 [−.0133, +.0277] | upper end < 0 | no |
| KILL: K+Z1 gain over R4, % | −7.2 [−37.7, +19.1] | upper end < 5 | no |
| KILL: K+B1 gain over R4, % | −135.2 [−192.8, −86.6] | upper end < 5 | yes |
| "between": K+Z1 over R4, lower end > 0 | −37.7 | > 0 | no |

So there is no PASS, no KILL and no "between", and the verdict is "inconclusive".

## 2. Rungs and arms (mean |e|, pooled [95%]; ARKit / AV2 / ETH3D)

| | pooled | ARKit | AV2 | ETH3D |
|---|---|---|---|---|
| R2 (U + .0407) | .0781 [.0680, .0904] | .0723 | .0537 | .1084 |
| R4 (true camera K) | .0715 [.0635, .0806] | .0653 | .0554 | .0939 |
| R5\* (K + perfect per-family offset) | .0620 [.0552, .0694] | .0613 | .0342 | .0904 |
| R7 (K + per-place oracle) | .0496 [.0435, .0564] | .0551 | .0257 | .0681 |
| K+Z1 | .0767 [.0587, .0975] | .0387 | .1449 | .0465 |
| U+Z1 | .0776 [.0592, .0991] | .0385 | .1500 | .0443 |
| K+B1 | .1683 [.1338, .2080] | .0446 | .3928 | .0675 |

- **K+Z1 over R4, by family:**
  - ARKit +40.7% [29.7, 49.3];
  - AV2 −161.5% [−280.2, −65.7];
  - ETH3D +50.5% [35.5, 63.1] (indoor +45.4, outdoor +54.4).
- **No returns** (frames that fall back to the rung), ARKit / AV2 / ETH3D:
  - Z1: 2 / 0 / 12;
  - B1: 7 / 39 / 26.
  - B1 on returning frames only: −137.7% over R4, so B1's failure is not caused by the fallbacks.

## 3. Controls

| Control | Result |
|---|---|
| Integrity (§8b) | Holds: manifest hashes, counts, and the X18 program committed. e against R3's records: median \|diff\| 1.6e-3 / 1.7e-2 / 4.1e-3; largest .06 / .05 / .04. |
| C1 oracle | Holds. |
| C2 junk (σ .50) | Holds: kills in every family (also at σ .30). |
| C3 plants (description) | (i)'s family part fires in 1.00 / 0.00 / 1.00 of plants at every sd from .04 to .10. On AV2, Z1's error (.145) stays above R5\* even with sd .10 of planted per-frame offsets. |
| C4 equivariance | Holds: largest change 8.9e-16. |
| Per-frame placebo (σ 0) | Holds. D(K+Z1 − other-frame placebo) −.0495 [−.0586, −.0418], so where Z1 helps, it helps per frame, not just per place. On AV2 the margin is small: recount −.0093 [−.0145, −.0046]. |
| C5 Arm W vs Arm P | Holds at k 9 and 17 (+10%, +12.5%); fails at 33, 65 and 577 (+16% to +29%). |
| C6 X18 rungs | Reproduced exactly (.1218 / .0980 / .1029 / .0851 / .0610). |

**Each family left out** (K+Z1 / K+B1 gain over R4, %):

| Left out | K+Z1 | K+B1 | KILL would hold |
|---|---|---|---|
| ARKit | −28.1 [−72.0, +8.9] | −208.3 [−297.8, −139.0] | no |
| AV2 | +46.5 [+36.5, +55.4] | +29.6 [+12.0, +45.6] | no |
| ETH3D | −52.1 [−104.4, −7.5] | −262.4 [−370.7, −174.3] | yes |

Without AV2, (i) gives D −.0333 [−.0437, −.0242] and (ii) gives D −.0382 [−.0499, −.0277]. Both would hold, so S1 would PASS on ARKit and ETH3D alone. That reading is post hoc. The frozen verdict pools all three families and is "inconclusive".

## 4. Description (no verdict rests on these)

**More readings per frame (σ .02), gain over R4 / over R5\*, %:**
- Z64 (8 x 8 central zones): +80.0 [76.7, 82.8] / +76.9 [73.0, 80.4].
- G576 (24 x 24 zones over the whole frame): +87.1 [83.8, 89.6] / +85.1 [81.1, 88.2].
- G576 with stereo-class noise: +64.6 / +59.1.
- U+Z64: +85.7 / +83.5.
- U+G576: +91.6 / +90.3.

**Arm P, median of k random truth points (K, σ 0), mean |e|:**

| k | 1 | 3 | 5 | 9 | 17 | 33 | 65 | 577 |
|---|---|---|---|---|---|---|---|---|
| mean \|e\| | .0706 | .0366 | .0268 | .0192 | .0136 | .0096 | .0067 | .0021 |

- k\* = 3 against R4, R5\* and R7, and the same with U.
- So three random points per frame already beat the per-place oracle.

**Arm W (X22 whole photos, six sets, K):**
- Rungs: R4 .0919, R5\* .0771, R7 .0516.
- k: 9 gives .0173 and 17 gives .0127.
- k < 9 (lower bound; fitted): 1 .0391 (.0477); 3 .0284 (.0296); 5 .0229 (.0231).
- k\* = 9 against R4, R5\* and R7. Nine is the smallest k the frozen rule may test (k ≥ 9 and passing C5).
- U: k9 .0154, k17 .0113, k\* 9.

**Noise (K+Z1 over R4, %):**
- σ 0: −0.2; σ .02: −7.2; σ .05: −27.5; σ .10: −70.1.
- σ\* (the noise at which Z1 still beats R4): none for K+Z1 against R4 or R5\*.
- U+Z1 over R2: +7.1 at σ 0 and +0.6 at σ .02, so σ\* = .02.

**Other readings:**
- Z1-echo (10th percentiles): +24.6 [−3.8, +43.4] over R4.
- Focus steps of .05 / .10 / .20: −4.9 / −14.3 / −36.3 over R4.
- B1 with jitter: −129.5.
- Fusion R8f (w .35 fitted on the dev half): on the judge half, +23.0 [4.9, 37.0] over R4 and +27.3 [6.9, 39.1] over K+Z1.

## 5. What it says

- **Observed:**
  - A single reading at the image centre carries a large amount of per-frame metric information on ARKit (indoor handheld) and ETH3D (indoor and outdoor): +37% and +49% over a perfect per-family offset.
  - On AV2 (forward-facing car camera) it is worse than the camera alone by 160%. A single beam is worse still.
  - The single-reading rung is therefore domain-dependent, and pooling over three families cannot settle it.
- **Observed:**
  - Spreading readings over the frame removes the problem in the pool. Z64, G576 and k ≥ 3 random points beat every rung pooled over the three families. Their per-family values were not printed, so AV2 alone is not shown.
  - The per-frame size error is cheap to measure from a few well-spread truth points. It is not cheap from one central point.
- **Hypothesis (not tested):** On AV2 the centre zone sits near the horizon, on far road and vehicles. There MoGe-2's log error differs systematically from the photo median. The small AV2 placebo margin and C3's 0.00 fit this: the AV2 loss lies in the centre reading, not in a lack of per-frame variation to remove. No run checked it.
- **Not claimed:**
  - any real sensor (a ToF, LiDAR beam or stereo pair has its own noise, field and failures);
  - any held-out result, because all data is exposed and ARKit and AV2 are MoGe-2 training data;
  - any other model (MoGe-2 only).

## 6. Forecast (RULES §9) against the outcome

| Forecast | Outcome |
|---|---|
| Clean run 85-90% | Clean (exit 0; integrity and C1, C2, C4, C6 held). |
| PASS about 55%; decisive KILL under 10% | Neither. "Inconclusive", a branch the review added. |
| k\*_R4 ≤ 3 (80%), k\*_R5\* ≤ 5 (75%) on Arm W | Not judgeable on Arm W, where the frozen rule tests only k ≥ 9 (k\* = 9). On Arm P (description) k\* = 3 against R4, R5\* and R7. |
| Single readings hurt on AV2 (70%) | Yes: K+Z1 −161.5% and K+B1 −609.2% over R4 on AV2. |

## 7. Conduct and cost
- About 30 CPU minutes of the 1 h cap: the selftest, two dry runs and one run. No GPU, no download, no internet.
- One fresh reviewer before the freeze (`REVIEW.md`; 3 MAJOR and 7 MINOR findings, all answered in RULES §11).
- One blind recount after the run (`recount/RECOUNT.md`). The recounter had only RULES and the devpack, and it reproduces the verdict and every verdict-bearing number.
- Inputs live in the session scratchpad: the devpack copy and the X22 records copy. Their hashes are recorded in RULES and out.txt.
