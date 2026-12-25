# X18 blind recount of P_cut (fresh agent, 2026-12-24 ~22:10 EST)

The agent read RULES.md (8e2940af…), BRIEF.md, the raw files and the reference code the rules cite (e28_without_diode.py, x22/judge.py). It did not open out_cut.txt, the builder's program or scratch, RESULT.md or the reviews. It wrote its own program (`recount.py`, sha256 0f7da4b0f678cf5c899a70bd2f6ee47485e49ea2930774fa6ae174b1ce963c50) and ran it once on the real data (9.2 s), after one dry run on made-up errors; output `out_recount.txt` (sha256 4a56bb4056c1f3e58a6a2e7fabe760f81e6b684abe9b9060bdeeb9b5f2744ac0). Both copied here from /private/tmp/x18_recount/.

## Comparison with out_cut.txt (by the builder, after the recount returned)
Every value reported by the recount agrees with out_cut.txt to the printed precision: Gate L (4 values with intervals), the seven R4c-LOSO constants and pooled s2, Test A for all three runs (R4, R4c-LODO, R6(3), R6n(3), R4c-LOSO, R7 mean |e|; G and D with intervals for R6(3) and R6n(3); R6(3) over R4 and R4c-LOSO; R7 over R4c-LODO; other-day control; placebo; by day group; gap 30), the plant controls (added error, power shares .000 / .215 / .810 / .990, literal ratio .917 / .921, implementation share 1.000), X = +.0030, Test B (five mean |e|, four gains with intervals, 28 leave-one-set-out values, seven single sets with shrink weights, the subsets, the centred controls .064 / .403 / .369 / .889 and leakage, the literal KITTI controls .407 and −14.4), the three verdict lines of both tests, the MoGe-2 ladder, the other models' R5(5) gains, the later sets (48.2, 47.5) and the KITTI ladder. The drawn rungs agree exactly, because both programs follow the generators of R§3. No value differs; no verdict or control outcome differs.

## Points the recount raised (answered in RESULT.md)
- R7 is 0 by construction on iBims-1 (one photo per place), which flatters the seven-set R7 ceiling (.0613).
- The brief's ".0950 vs .1336" does not match this count (.0920 vs .1301); the gain, 29.3%, matches "about 29%".
- Close calls: Test B shrunk over R4 upper end +0.2 (KILL mark < 5: not close); DIODE-by-scene upper end 0.0 (description); unik3d R6(3) over R4, D .0125 (description).
- "Added" in the literal ratio of A taken as in §5.3.3 (planted minus unplanted R4c-LODO score); same as the builder.

---

## The recount agent's report, verbatim

## X18 independent recount, P_cut. Every value is [E, P_cut]

**(1) Program and run**
- Program: `/private/tmp/x18_recount/recount.py`, sha256 `0f7da4b0f678cf5c899a70bd2f6ee47485e49ea2930774fa6ae174b1ce963c50`.
- Output: `/private/tmp/x18_recount/out_recount.txt`, sha256 `4a56bb40…44ac0`.
- Runtime: 9.2 s wall and 9.2 s CPU, 0.83 GB peak.
- It ran once on the real data. Before that, one dry run used made-up errors only (`dryrun` flag; output `/private/tmp/x18_recount/out_dryrun.txt`).
- Inputs:
  - HEAD 3e80172; RULES.md sha256 8e2940af… (matches).
  - npz sha256 3a4c1fb5…; X6 sha256 5f013bee…; zedd d3313343…, rellis 294ebf45…, fiord 1033e01d…, rellis_nocomp efd75818….
- Checks that held:
  - Same place partition as X6, and X6's U errors equal the npz to 5e-7.
  - Place counts 157/28/10/100/50/20/7; DIODE has 6 scenes.
  - All rows finite.
  - Kept-drive counts and dropped-drive names agree with §2.4: 20/19/16 at gap 100, 26/25/23 at gap 30, 195 photos dropped at n = 3.
- A separate brute-force loop reproduced the exact KITTI rungs for moge2: R4 .03754, LODO .03811, R6(3) .03990, R6n(3) .03986.
- I did not open out_cut.txt, `code/`, the builder's scratch, RESULT.md, or the REVIEW files. I wrote nothing in the repo.

**(2) Values**

**A. Gate L — holds**
- MoGe-2 U, photos equal: .1458
- MoGe-2 U, places equal: .1412
- +.0407 over MoGe-2, U: 7.88 [5.25, 10.66]
- +.0407 over MoGe-2, K: −15.25 [−19.57, −11.65]

**B. R4c-LOSO k for moge2 (K)**
- NYUv2 −.01736; KITTI −.01921; ETH3D −.01186; iBims-1 −.01834; DDAD −.01359; DIODE −.01233; HAMMER −.00274.
- Pooled s2: .02555 / .02586 / .02417 / .02373 / .02538 / .02047 / .01248.
- Own k_s (R5*): +.00680 / +.00233 / −.02558 / +.01491 / −.01064 / −.02388 / −.08243.

**C. Test A (19 kept drives: 13 from 2011_09_26, 6 from other days)**

Mean |e|:

| Run | R4 | R4c-LODO | R6(3) | R6n(3) | R4c-LOSO | R7 |
|---|---|---|---|---|---|---|
| moge2 | .0375 | .0381 | .0399 | .0399 | .0407 | .0309 |
| unidepth_v2 | .0323 | .0233 | .0271 | .0266 | .0242 | .0209 |
| unik3d | .0385 | .0258 | .0260 | .0263 | .0279 | .0206 |

- **moge2**
  - R6(3) over LODO: G −4.7 [−16.4, 7.3], D −.0018 [−.0060, .0030]. Not a pass; decisive non-pass.
  - R6n(3) over LODO: G −4.6 [−18.5, 7.5], D −.0018 [−.0066, .0031]. Not a pass; decisive non-pass.
  - R6(3) over R4: −6.3 [−17.4, 5.7]. Over R4c-LOSO: 2.0 [−10.3, 16.6], D .0008 [−.0041, .0074]. Neither passes.
  - R7 over LODO: G 19.0 [10.1, 27.9], D .0073 [.0035, .0115].
  - Other-day anchors over R6(3): −9.4 [−22.4, 0.6]; the control holds.
  - Placebo over LODO: G −18.7 [−25.5, −13.9], D −.0071 [−.0082, −.0061]; not raised.
- **unidepth_v2**
  - R6(3) over LODO: G −16.5 [−24.8, −8.7], D −.0038 [−.0061, −.0019].
  - R6n(3) over LODO: G −14.2 [−24.3, −5.0], D −.0033 [−.0057, −.0011].
  - Both not a pass and decisive non-pass.
  - R6(3) over R4: 15.9 [3.3, 27.4], D .0051; does not pass because D < .010.
  - R6(3) over R4c-LOSO: −12.2 [−21.3, −2.2].
  - R7 over LODO: G 10.1 [6.3, 14.6], D .0024 [.0015, .0034].
  - Other-day: −0.9 [−11.0, 7.1]; holds.
  - Placebo: G −20.5 [−29.0, −13.8], D −.0048 [−.0058, −.0037]; not raised.
- **unik3d**
  - R6(3) over LODO: G −0.6 [−12.3, 11.2], D −.0002 [−.0032, .0028].
  - R6n(3) over LODO: G −1.9 [−15.8, 11.2], D −.0005 [−.0042, .0028].
  - Both not a pass and decisive non-pass.
  - R6(3) over R4: 32.5 [17.8, 45.0], D .0125 [.0061, .0191] — this one passes the brief's marks.
  - R6(3) over R4c-LOSO: 6.7 [−8.2, 20.8].
  - R7 over LODO: G 20.4 [12.8, 28.3], D .0053 [.0032, .0074].
  - Other-day: −12.2 [−27.8, −0.7]; holds.
  - Placebo: G −16.7 [−22.6, −12.3], D −.0043 [−.0051, −.0036]; not raised.
- Extra, R6(3) over LODO by day group (G):
  - 13 drives of 2011_09_26: moge2 −14.3, unidepth_v2 −20.5, unik3d −5.3.
  - 6 drives of other days: moge2 14.0 [−9.4, 31.1], unidepth_v2 −6.6, unik3d 10.3.
  - Gap 30, 25 drives: moge2 −4.5, unidepth_v2 −3.3, unik3d 0.5.

**D. Test A controls (moge2)**

| d | Mean added error | Share passing | Literal ratio (mean / of sums) |
|---|---|---|---|
| .04 | .0046 | .000 | 1.987 / .610 |
| .06 | .0093 | .215 | .721 / .808 |
| .08 | .0155 | .810 | .872 / .885 |
| .10 | .0227 | .990 | .917 / .921 |

- At .10 the implementation-check share is 1.0000; R6 was recomputed on the planted errors and carried 0.
- Implementation check holds. Power control holds (.990). The brief's literal positive control holds (.917).
- Verdicts:
  - (i) Brief's marks: **KILL** (0 of 3 runs pass).
  - (ii) Read literally: **KILL**.
  - (iii) Qualified: **KILL, decisive** (all three runs are decisive non-passes for both R6(3) and R6n(3)).
- **X = .0030 ln** (moge2's upper end of D).

**E. Test B (moge2_withK, n = 5, seven sets)**
- Mean |e|: R4 .0920 [.0758, .1109]; R4c .0930; R5 shrunk .0985; R5 raw .1029; R5* .0849.
- Gains:
  - Shrunk over R4: −7.1 [−16.5, 0.2]
  - Shrunk over R4c: −5.9 [−14.9, 1.1]
  - Raw over R4: −11.9 [−23.2, −3.1]
  - Raw over R4c: −10.7 [−21.5, −2.2]
- Better baseline: R4 (.09197 vs .09300).
- Leave-one-set-out point gains (set removed: NYU / KITTI / ETH3D / iBims / DDAD / DIODE / HAMMER):
  - Shrunk over R4: −7.1 / −6.7 / −8.3 / −6.8 / −7.9 / −7.2 / −5.6
  - Shrunk over R4c: −6.5 / −6.3 / −6.6 / −6.2 / −6.5 / −5.4 / −3.4
  - Raw over R4: −12.0 / −11.8 / −12.4 / −11.3 / −12.1 / −11.3 / −12.5
  - Raw over R4c: −11.3 / −11.4 / −10.7 / −10.7 / −10.6 / −9.5 / −10.1
- Removing ETH3D lowers the gain most: −8.3 [−19.9, 0.2]. Removing HAMMER raises it most: −5.6 [−7.6, −3.8].
- Each set alone, shrunk over R4 (mean shrink weight):
  - NYUv2 −7.6 [−11.3, −3.9] (.009)
  - KITTI −14.4 [−26.3, −4.1] (.001)
  - ETH3D 0.2 [−5.9, 5.0] (.050)
  - iBims-1 −9.5 [−15.7, −4.8] (.078)
  - DDAD 0.8 [−2.0, 3.5] (.007)
  - DIODE −7.0 [−10.1, −4.5] (.224)
  - HAMMER −10.5 [−70.0, 8.8] (.784)
- Subsets (shrunk over R4):
  - Without DDAD and iBims-1: −7.6 [−20.2, 1.3]
  - Without HAMMER: −5.6 [−7.6, −3.8]
  - DIODE with scenes as places: −7.3 [−16.6, 0.0]
- Positive control (centred, −.080), recovered share:
  - Seven sets: shrunk .064, raw .403 — **fails** (needs .70)
  - KITTI alone: shrunk .369, raw .889
- Leakage check (centred, plant 0): seven sets −13.88 [−23.96, −6.05], KITTI −11.85; holds.
- Brief's literal KITTI controls (uncentred): recovery .407 (raw .894); gain at 0 −14.45. The literal control **fails**.
- Verdicts:
  - (i) Brief's marks: **KILL**.
  - (ii) Read literally: **NO VERDICT**.
  - (iii) Qualified: **not shown (positive control fails)**. All the KILL conditions over R4 hold: shrunk upper end 0.2, raw −3.1, largest leave-one-set-out shrunk −5.6, raw −11.3.

**F. Description (moge2 ladder, seven sets)**
- R1 .1412; R2 .1301; R4 .0920; R4c .0930; R5* .0849; R7 .0613. R4 over R2: 29.3 [21.8, 37.3].
- R5(n, shrunk) over R4, seven sets: n = 1 −21.4 [−32.7, −12.4]; n = 3 −10.8 [−20.5, −3.3]; n = 5 −7.1 [−16.5, 0.2].
- On the five sets that give 10 labels: n = 1 −16.7; n = 3 −9.3; n = 5 −7.1 [−9.2, −5.2]; n = 10 −5.2 [−7.0, −3.4].
- Other models, R5(5, shrunk) over R4 / over R4c:
  - metricanything: 0.1 [−8.6, 6.9] / 3.6 [−4.2, 9.9]
  - foundationgeo: −3.8 [−16.6, 5.1] / −4.9 [−16.8, 3.4]
  - unidepth_v2: 2.5 [−11.6, 12.1] / 3.7 [−9.6, 12.9]
  - unik3d: 4.8 [−13.2, 16.5] / 4.4 [−12.5, 15.7]
- Later sets, moge2 R5(5, shrunk) over R4 on ZEDD + RELLIS-3D:
  - Gate 1 records: 48.2 [42.4, 53.3]. RELLIS alone 74.9, ZEDD alone −2.1.
  - With rellis_nocomp: 47.5 [41.7, 52.6].

**G. KITTI ladder (moge2)**

| | n = 1 | n = 3 | n = 10 |
|---|---|---|---|
| Gap 100: drives kept, R6 | 20, .0468 | 19, .0399 | 16, .0373 |
| Gap 30: drives kept, R6 | 26, .0470 | 25, .0383 | 23, .0339 |

**(3) Readings I chose where the rules leave it open**
1. **"Added" in Test A's ratios** is the rise in the R4c-LODO score from the plant (planted minus unplanted). All plant scores are over the 19 kept drives. LODO is refitted on all 27 other drives, planted ones included.
2. **Power control** uses the same W(1, 19) draws for every plant.
3. **DIODE with scenes as places** keeps the per-photo R5/R4/R4c values and every constant from the main run. Only the weighting changes (photos equal within a scene), with fresh W(5, 6).
4. **s2** is the population variance (no n−1): uniform place, then uniform photo, around the place-weighted mean.
5. **Shrink weight** is 0 when Y equals c0. The mean shrink weight averages over draws, then over places.
6. **Random draws**: a random order is the argsort of uniforms, and a photo is floor(u × count), from the rules' generators. A drawn R6 subset is the first n of an argsorted uniform row. The exact stream use may differ from the builder's.
7. **Test B controls**:
   - The literal KITTI controls use KITTI alone with W(1, 28), and c0, s2 and the labels of the main run.
   - R5* is refitted on the planted errors in both controls.
8. **Later sets**:
   - The pool for c0 and s2 is the other nine sets.
   - rellis_nocomp replaces RELLIS everywhere, including ZEDD's and FIORD's pools.
   - Its label draws reuse j = 8.
9. **Placebo raised** compares point values for the second condition.
10. **Qualified B**: when more than one reason applies, the order is the one I wrote. Only "positive control fails" applies here.

**(4) Issues in the rules**
- None impossible to follow.
- §5.3.2 does not define "added"; I took §5.3.3's meaning. At d = .04 some plants add a negative amount, so the mean of per-plant ratios (1.987) is unstable, as the rules expect.
- R7 is 0 by construction on iBims-1, because each place is one photo. This flatters the seven-set R7 ceiling (.0613).
- The brief's ".0950 vs .1336" does not match this count (.0920 vs .1301), though the gain (29.3) matches "about 29%".
- **Close calls against the tolerances:**
  - Test B shrunk over R4 has an upper end of 0.2, near the KILL mark (< 5) only through the tolerance of ±1 point. It stays below 5 either way.
  - "DIODE with scenes as places" has an upper end of 0.0.
  - In Test A, unik3d's R6(3)-over-R4 D of .0125 is 2.5 points (.0025 ln) above the .010 mark; only a descriptive line.
