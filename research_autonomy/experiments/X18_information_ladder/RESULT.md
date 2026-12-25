# X18 RESULT: the information ladder and a per-drive metric anchor

**Feedings: P_cut (photos turned and cut by the MoGe benchmark loader with the true camera) and P_whole (the photos as the benchmarks store them, X22's records). Both were run once with the same frozen program.**

Rules: `RULES.md` version 3 (sha256 8e2940af8f233e18a23bb4adfaba4f0353be53a270303b11cedbd86dc1c7f136), program `code/x18_ladder.py` (sha256 ec2e7eab24b91fa2985572aaffe2ed21e5364c323058f9bd95aa13f33aa0d98a), both committed in 3e80172 before any scoring, with the team lead's OK (RULES §11.E).
- P_cut: run 2026-12-24 21:59 EST, 11 s, exit 0, `out_cut.txt`; blind recount in `recount_cut/`, every value the same.
- P_whole: run 22:21 EST, 9 s, exit 0, `out_whole.txt`, after X22's RESULT.md was committed (839b748). The program read X22's committed `results/x22/records.jsonl.gz` (sha256 ea51f211…, matching X22's `SHA256.txt`). It read a byte-identical copy placed alone in a scratch folder, with a copy of X22's checksum list beside it, because the X22 folder also holds the uncommitted per-model `*.jsonl` files from which that file was built (the frozen reader would have read every record twice and stopped). No code was changed. Gate W held: −6.7 [−9.7, −4.0] and +14.9 [+9.5, +20.2], X22 printed −6.7 and 14.9. No photo was missing under X22's 99% rule.
- Blind recount of P_whole: see the end.

Every number below is [E, feeding]: exposed sets, scope input and explanation, never a method claim.

## Verdicts

| Test | Line | P_cut | P_whole | Across feedings (R§5.5) |
|---|---|---|---|---|
| A, per-drive metric anchor (c), KITTI | brief's marks | KILL (0 of 3 runs pass) | KILL (0 of 3) | protocol-robust |
| | brief's procedure read literally | KILL | KILL | protocol-robust |
| | **qualified** | **KILL, decisive** | **KILL, decisive** | **protocol-robust** (all controls held on both) |
| B, 5 labels on top of the true camera (b), MoGe-2, seven sets | brief's marks | KILL (−7.1 [−16.5, +0.2]) | KILL (−2.7 [−10.1, +3.2]) | protocol-robust (no controls on this line) |
| | brief's procedure read literally | NO VERDICT (positive control .407 < .70) | NO VERDICT (null control: +31.2 > +0.5) | no verdict on either feeding |
| | **qualified** | **not shown** (positive control fails, .064) | **not shown** (positive control fails, .134) | same verdict, a control failed on both feedings |

## Gate L (held, both runs)
MoGe-2 U mean |e|: .1458 with photos equal in a set (paper .146), .1412 with places equal (.141). MoGe-2 + .0407 over MoGe-2: +7.9 [5.2, 10.7] U (paper 7.9) and −15.3 [−19.6, −11.7] K (paper −15.3). The intervals equal those of `code/x12/e28_without_diode.out.txt`. No photo was left out (4,325 of 4,325 finite in the ten columns; the later sets complete).

## Test A: a per-drive metric anchor, KITTI, true camera
19 of 28 drives kept on both feedings (13 of 2011_09_26, 457 photos). The nine shortest drives were dropped by frame numbers alone (R§2.4). The baseline R4c-LODO is a constant fitted with laser truth on the other 27 drives of the same car, about 600 labelled photos of this camera: rung (b) at its strongest.

**P_cut**
| Run (with K) | R4 | R4c-LODO | R6(3) | G of R6(3) over R4c-LODO | D (ln) | R6n(3) G | R6(3) over R4c-LOSO | R6(3) over R4 | R7 ceiling, D over R4c-LODO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| moge2 | .0375 | .0381 | .0399 | −4.7 [−16.4, +7.3] | −.0018 [−.0060, +.0030] | −4.6 | +2.0 [−10.3, +16.6] | −6.3 | +.0073 [.0035, .0115] |
| unidepth_v2 | .0323 | .0233 | .0271 | −16.5 [−24.8, −8.7] | −.0038 [−.0061, −.0019] | −14.2 | −12.2 | +15.9 | +.0024 [.0015, .0034] |
| unik3d | .0385 | .0258 | .0260 | −0.6 [−12.3, +11.2] | −.0002 [−.0032, +.0028] | −1.9 | +6.7 | +32.5 [+17.8, +45.0] | +.0053 [.0032, .0074] |

**P_whole**
| Run (with K) | R4 | R4c-LODO | R6(3) | G of R6(3) over R4c-LODO | D (ln) | R6n(3) G | R6(3) over R4c-LOSO | R6(3) over R4 | R7 ceiling, D over R4c-LODO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| moge2 | .0838 | .0363 | .0395 | −9.0 [−23.3, +4.2] | −.0033 [−.0082, +.0016] | −2.4 | +61.5 [+52.3, +69.1] | +52.8 [+41.4, +62.4] | +.0061 [.0029, .0100] |
| unidepth_v2 | .0676 | .0256 | .0277 | −8.0 [−19.1, +1.5] | −.0021 [−.0047, +.0004] | −1.3 | +69.8 | +59.0 | +.0044 [.0026, .0064] |
| unik3d | .0410 | .0271 | .0262 | +3.2 [−7.6, +14.1] | +.0009 [−.0020, +.0040] | +4.2 | +52.2 | +36.1 | +.0064 [.0043, .0090] |

- **X**, the largest upper end of D over the three runs: **+.0030 ln on P_cut and +.0040 ln on P_whole.** Even a perfect per-drive offset (R7) buys at most +.0073 (P_cut) / +.0061 (P_whole) ln for MoGe-2 beyond the same-car constant. Its upper ends, .0115 and .0100, reach KITTI's truth doubt (.010) only at the edge.
- **What the anchor does buy is a per-camera calibration.** On whole photos MoGe-2 with the true camera is .086 too near on KITTI (place-weighted mean e −.0859). A constant from other sets does not fix that: R4c-LOSO is worse than R4. Any same-car source does: the LODO constant, R6(3) (+52.8 over R4, +61.5 over R4c-LOSO), and five labels (B below, KITTI alone +31.2). Beyond a same-car constant, the per-drive part adds nothing measurable.
- **Controls, both feedings.** Implementation check 1.000 (cannot fail for correct code). Power control: the moge2 run passes Test A's marks in .990 (P_cut) / .995 (P_whole) of 200 plants of +.10 on half the drives. It passes in .810 / .655 at +.08, .215 / .075 at +.06 and .000 / .000 at +.04. So the marks see a drive-to-drive spread of about ±.04-.05 ln and miss one of ±.03 or less. The brief's literal positive control, mean of plants: .917 / .854 (holds). The brief's negative control held in all three runs on both feedings. The day-group placebo was never raised (its gains −16.7 to −20.5).
- **Description.** By day group, P_cut: 2011_09_26 drives −14.3 / −20.5 / −5.3, other days +14.0 / −6.6 / +10.3. P_whole: −15.6 / −11.9 / +0.3 and +4.7 / +0.1 / +9.1. KITTI ladder, MoGe-2, R6 over R4c-LODO:

  | | n = 1 | n = 10, gap 100 | n = 10, gap 30 |
  |---|---:|---:|---:|
  | P_cut | −26.1 [−39.6, −12.2] | +6.9 [−4.7, +18.9] | +8.2 [−2.3, +18.2] |
  | P_whole | −28.9 [−43.4, −15.0] | +1.1 [−14.1, +15.5] | +11.9 [−3.5, +27.0] |

  One anchor frame is clearly worse than the constant; ten are on a par.

## Test B: labels on top of the true camera, seven DIMED sets, MoGe-2
| | P_cut | P_whole |
|---|---:|---:|
| R4 / R4c-LOSO / R5(5, shrunk) / R5(5, raw) / R5\* | .0920 / .0930 / .0985 / .1029 / .0849 | .0980 / .1029 / .1006 / .1024 / .0851 |
| R5(5, shrunk) over R4 (primary) | −7.1 [−16.5, +0.2] | −2.7 [−10.1, +3.2] |
| R5(5, shrunk) over R4c | −5.9 [−14.9, +1.1] | +2.2 [−4.1, +7.4] |
| R5(5, raw) over R4 / over R4c | −11.9 [−23.2, −3.1] / −10.7 | −4.5 [−13.4, +2.5] / +0.5 |
| leave-one-set-out, shrunk over R4 | −5.6 (without HAMMER) to −8.3 (without ETH3D) | −7.7 (without KITTI) to +2.1 (without HAMMER) |
| without HAMMER, over R4 | −5.6 [−7.6, −3.8] | +2.1 [+1.1, +3.1] |
| without DDAD and iBims-1, over R4 | −7.6 [−20.2, +1.3] | −2.8 [−12.5, +4.4] |
| KITTI alone, over R4 | −14.4 [−26.3, −4.1] | **+31.2 [+27.5, +34.7]** |
| ceiling: R5\* (a perfect per-set offset) over R4 | +7.7 [5.1, 10.7] | +13.1 [10.1, 16.5] |
| positive control, seven sets centred, −.080, recovered: shrunk / raw | .064 / .403 (fails) | .134 / .412 (fails) |
| leakage check, seven sets | −13.9 [−24.0, −6.1] (holds) | −12.5 [−21.3, −5.5] (holds) |

- **Why the positive control fails on both feedings.** The pre-registered shrinkage barely moves on six sets. Mean shrink weights on P_cut: NYUv2 .01, KITTI .00, ETH3D .05, iBims-1 .08, DDAD .01, DIODE .22, HAMMER .78; on P_whole KITTI rises to .51. The reason is the pooled single-label variance s2 (.012-.026). It is dominated by HAMMER's own s2 (.08) and DIODE's (.035), while KITTI's own is .0024-.0025 and NYUv2's .0043. The raw mean recovers .40-.41 on the seven sets and .89 on KITTI alone: five labels are too few where a set's places differ (HAMMER, DIODE, ETH3D, iBims-1). Review 2 had predicted this failure mode (finding 9).
- **Labels help where one camera has one offset, and nowhere else.** KITTI on whole photos carries a set-wide offset of −.086 with K, and five labels cut its error by 31% (P_whole). On every other set, and on KITTI when cut, they do not help, and on HAMMER they hurt (its seven places differ: own s2 .08, R7 .133 against R5\* .147). The ceiling R5\* is below 10 on P_cut and 13.1 on P_whole for MoGe-2.
- **The brief's literal line** fails differently on the two feedings. On P_cut its KITTI positive control fails (.407). On P_whole its uncentred null control fails (+31.2): KITTI's real −.086 offset with K makes "plant 0" a real effect, which is why RULES centred the controls (§11.A.3).
- **Over n** (MoGe-2, the five sets that can give 10 labels, shrunk over R4): P_cut −16.7, −9.3, −7.1, −5.2 and P_whole −15.4, −3.1, +3.1, +8.3, at n = 1, 3, 5, 10.
- **Other models**, R5(5, shrunk) over R4 / over R4c:

  | | P_cut | P_whole |
  |---|---|---|
  | MetricAnything | +0.1 / +3.6 | +4.6 / +9.9 |
  | FoundationGeo-1.1 | −3.8 / −4.9 | −5.2 / −4.6 |
  | UniDepthV2-L | +2.5 / +3.7 | −1.6 / +6.2 |
  | UniK3D-L | +4.8 / +4.4 | −2.1 / +2.3 |

  None passes over R4. On P_whole the raw estimate passes over R4c for MetricAnything (+11.8 [+4.6, +17.7]) and UniDepthV2-L (+13.8 [+1.4, +22.7]): description only.
- **Later sets** (secondary, P_cut only): +48.2 [+42.4, +53.3] on ZEDD + RELLIS-3D, entirely from RELLIS-3D, where the true camera raises MoGe-2's error from .234 to .479. ZEDD alone gives −2.1 [−15.4, +8.5]; rellis_nocomp gives +47.5.

## The ladder, seven sets (description)
| Model | R4 over R2: what the true camera buys beyond camera unknown + constant, P_cut / **P_whole** | R5\* over R4 (ceiling of per-set labels), P_cut / P_whole | R7 over R4 (per-place oracle), P_cut / P_whole |
|---|---:|---:|---:|
| MoGe-2 (R2 = U + .0407) | +29.3 [21.8, 37.3] / **+19.5 [13.1, 26.5]** | +7.7 / +13.1 | +33.3 / +37.8 |
| MetricAnything | +7.7 / **+2.0 [−2.3, +6.4]** | +16.7 / +21.4 | +42.3 / +45.8 |
| FoundationGeo-1.1 | +17.0 / **+22.9 [13.9, 32.4]** | +11.8 / +7.9 | +36.1 / +33.7 |
| UniDepthV2-L | +24.0 / **+19.9 [15.0, 25.6]** | +22.0 / +23.3 | +46.1 / +45.7 |
| UniK3D-L | +22.4 / **+23.6 [17.7, 30.7]** | +17.3 / +14.4 | +43.8 / +41.4 |

- The other models' R2 uses their own leave-one-set-out constants.
- On P_cut the "camera unknown" photos were cut with the true camera, so (a) is read on P_whole.
- R7 is 0 on iBims-1 by construction (one photo per place), which flatters its column.
- R3, the pooled own lens: K53, 7.0% [2.3, 11.5] [E, P_cut], cited, not measured here.
- MoGe-2's R1 and R2: P_cut .1412 and .1301; P_whole .1321 and .1218.

## Forecast against outcome
- **Evaluators'.**
  - A: KILL with an increment of about .001-.004 ln. **Outcome: KILL on both feedings; D between −.0038 and +.0009, upper ends at most +.0040.**
  - B on P_cut: KILL or not shown. **Outcome: the brief's KILL, qualified not shown.**
  - B differs between the feedings on KITTI. **Yes: −14.4 cut, +31.2 whole.**
- **Builder's.**
  - Brief's A KILL (75%): yes on both. D between −.004 and +.006 for all three runs (70%): yes on both.
  - Brief's B on P_cut, PASS 45% / not shown 35% / KILL 20%: **KILL.** The HAMMER mechanism was wrong, because HAMMER's places are too unlike each other.
  - Qualified A KILL decisive (30%): yes. Qualified B not shown (65%): yes, but because the positive control failed, not because "one set carries it".
  - Positive control B holds (75%): **no, on either feeding.** Leakage holds (98%): yes. Gate W (90%): yes.
  - Brief's B on P_whole, PASS 50%: **no, KILL.**
  - KITTI alone ≥ 10 on P_whole and < 5 on P_cut (75%): yes.

## Recounts
- **P_cut.** A fresh agent wrote its own program from RULES.md and the raw files, without seeing out_cut.txt or the builder's program, and ran it once (`recount_cut/`). Every value it reported agrees with out_cut.txt to the printed precision, including the drawn rungs and the power shares; all verdict lines and control outcomes are the same. It raised two points:
  - R7 is 0 by construction on iBims-1.
  - The brief's ".0950 vs .1336" is .0920 vs .1301 here; the gain, 29.3%, matches "about 29%".
- **P_whole.** A second fresh agent, blind to both outputs and to the builder's program, recounted from RULES.md, X22's committed records and the npz (`recount_whole/`).
  - Every exact rung, every control and all six verdict lines agree.
  - The drawn rungs agree within the R§8 tolerances, its label photos coming from a different random stream. The one exception is R5(1, shrunk) over R4: −22.05 against −22.7. That is draw noise at n = 1: the builder's own two halves of 1,000 draws give −22.28 and −23.05 (`recount_whole/draw_noise_check.py`). The R§8 tolerance was too tight for n = 1; it is a description line.
  - It raised a point on Test B's positive control: the control centres each set on its weighted median, while labels estimate a place-weighted mean. On skewed sets (HAMMER, recovered share −1.05; DIODE −.07) the label mean cannot reach the centred zero. The other five sets recover .27-.41 with the shrunk estimate. So the control's failure is partly skew, besides the over-shrinking. It also flagged that the place-file check passes only just (4.9998e-7 against 5e-7).

## What this test cannot show (RULES §9, shortened)
- **Anchors and labels come from the scoring truth.** They are optimistic about noise (no sensor noise, no drift, they absorb truth error) and pessimistic about timing (random anchors 13-151 s away, the nine shortest drives dropped).
- **(c) is measured on KITTI only:** one car, 19 drives, 13 from one day. The three runs share truth, drives and days, and the "other days" group mixes four dates.
- **A per-frame metric source is not bounded here.** VO or SLAM with an IMU or GPS can triangulate depth at the scored frame itself without a depth model.
- **All sets are exposed.** A set mixes camera, content and truth pipeline. Labels from n distinct other places of an exposed set are optimistic for a deployment that labels one or two sites.
- **P_cut "camera unknown" is not RGB-only.** On P_whole the MoGe-like models get no principal point on DDAD and iBims-1. B without those two sets is printed (−2.8 [−12.5, +4.4]) and changes no verdict.
- **The B positive control's failure is a property of the pre-registered estimator and control,** not of labels as such: shrinkage with a pooled variance, and a centring on medians that labels from skewed sets cannot reach (P_whole recount). A KILL of "labels" in general is therefore not shown.

## Open lookups for the team lead to route (no search done here, D132)
1. Is a per-sequence (per-drive) scale correction of a monocular metric depth model by an external metric source (GPS, IMU, VO) reported in the literature with numbers beyond a per-dataset calibration? How large are the gains?
2. Is "a few labelled photos per deployment" (a per-dataset offset calibration of metric depth) a known evaluation protocol, and with which estimators?

## Budget and slips
- **Compute:** 0 GPU h; about 6 CPU minutes for the builder's dry runs and the two runs, reviews and recounts not counted; 0 bytes downloaded; one run per feeding.
- **Agents:** three reviews, two recounts.
- **Slips:**
  - The counts line "photos with a finite value…" in out_whole.txt carries the tag [E, P_cut]. It counts the npz rows, which are read in both modes, so the tag is right for that line, though misleading beside P_whole lines.
  - The frozen reader matches `*sha256*.txt` case-sensitively, so X22's `SHA256.txt` is checked only through the lower-case copy placed beside the record file, as described above.
