# X18 review 2 of 2 (fresh agent, design of the rules), returned 2026-12-24, before anything was scored

Saved word for word from the reviewer's report. Answers: RULES.md §11.

---

# X18 design review: reviewer 2 of 2

**Verdict.** The rules mostly follow the brief, but as written four verdict paths could mislead the team lead:
- **Test A:** a KILL is not decisive, and the memo sentence for it overstates what was measured.
- **Test B:** a PASS can be carried by one set (HAMMER), or by the constant instead of the labels.

Both controls of Test A cannot fail in practice: one is true by construction, the other cannot see the problem it is named for. Several faults come straight from the brief. Where I recommend changing a mark, it goes to the team lead as a deviation. Most fixes only add a printed arm, or change the wording of a verdict.

**What I ran.** Only `selftest` and `dryrun`, with output in scratch. I also ran structure-only checks, and simulations on made-up errors laid on the real structure: KITTI drives, frames and days, and the places of the seven sets. I computed no statistic from real errors.
- The made-up sizes are loosely based on the cited documents: KITTI K cut mean |e| ≈ .036 (X17); KITTI K offset on whole photos −.080 (S6); HAMMER K offset ≥ +.104, middle run +.242 (S8).
- Scripts are in `/private/tmp/claude-501/s/457653932754/scratchpad/x18rev/` (`simA.py`, `simA2.py`, `simPow.py`, `simB.py`, `simB3.py`, `simCov.py`).
- I checked every structure claim in R§2.4 from the frame numbers, and all are right. The median step between stored frames runs from 1 to 181, and 9 drives have a step of 8 or less. At gap 100, n = 1/3/10 keep 20/19/16 drives; at gap 30, 26/25/23. The list of drives dropped at n = 3 is right.

## Findings

**1. BLOCKER: R§4.5 (R4c-LODO), R§5.3.1–2 and the memo sentence. Test A's baseline is not "sensor-free" in the way the memo will be read.**
- **Problem.** R4c-LODO is fitted with laser truth on the other 27 drives of the same car, camera and truth pipeline (for 2011_09_26 drives, the same day too). That is about 600 labelled photos of this deployment: rung (b) at its strongest, not a sensor-free constant.
  - So Test A measures what (c) adds beyond the best case of (b).
  - "Even a perfect per-drive anchor buys < X beyond one constant" will be read as "beyond something like .0407".
- **Scenario** (simA.py, scenario 4, like P_whole): KITTI set offset −.08 with K, drive spread sd .015, frame spread sd .035.
  - R4 .0784, R4c-LODO .0304, R6(3) .0334. So G = −9.7% and D = −.003: KILL.
  - The same anchor over K alone (or over a constant from other sets near 0) gains +57%, D = +.045.
  - A new deployment without labels of its own car would get that 57%, while the memo would say the sensor buys less than 0.
- **Change.**
  - (i) Everywhere, call R4c-LODO "a constant fitted with laser truth on the other 27 drives of the same car (about 600 labelled photos of this camera)".
  - (ii) Print R6(3) over R4 and over R4c-LOSO with the same marks, next to the verdict, and quote them in the memo.
  - (iii) KILL sentence: "Beyond a constant fitted on about 600 labelled photos of the same car, a truth-based anchor from 3 frames of the same drive at least 10 s away buys at most X ln (upper end) [E, feeding]. Beyond the camera alone it buys Y% [..]; beyond a constant from other sets, Z% [..]."

**2. BLOCKER: R§5.3.2 (marks) and the end of R§4. "Only a KILL is decisive" does not hold for Test A.**
- **(a) KILL means only "not PASS".** A run with G +24.1 [−1.2, +43.5] and D .0107 [−.0005, .0239] (simA, correlation time 20 s) fails on the lower end and counts toward KILL. The memo would then say "< .011" while the data allow .024.
- **(b) X is a point value.** X is the largest point value of D, and D has no interval anywhere (`d = c[0]-x[0]`).
- **(c) Power.** On made-up KITTI errors at P_cut size (R4 .034), I added +d to a random half of the drives (40 plants per d).
  - Share of plants in which a run passes: 0% at d = .04, 3% at .06, 100% at .10 (simPow.py).
  - The brief's +.10 plant sits exactly where power reaches 1. A KILL rules out only a spread between drives of about .05 ln or more, not a useful metric source.
- **(d) R6 is not an upper bound in every respect** (finding 3), so the argument "a KILL carries over to a real sensor" fails.
- **Change.**
  - Compute an interval for D from the same paired redraws.
  - "A run is a decisive non-pass if the 97.5% end of its G is below 10, or the 97.5% end of its D is below .010. KILL (decisive) if at least 2 of 3 runs are decisive non-passes. Otherwise, if fewer than 2 runs pass: 'KILL by the brief's mark, not decisive (upper end of D up to …)'."
  - X = the largest 97.5% end of D over the three runs.
  - Print R7's D over R4c-LODO, with its interval, as "the ceiling of any per-drive anchor". Use R7, not R6(3), for the word "perfect": R6(3) is a three-frame anchor.

**3. MAJOR: R§4.8 (which frames anchor) and R§2.4 (drive drop). Both push R6 toward KILL, which is the direction that has to be safe.**
- **Structure** (no error read):
  - Kept drives span 25–435 s of stored frames.
  - With random 3-subsets, an anchor lies a median of 25 s (mean 36 s) from the scored frame; 86 s on 2011_09_30_drive_0018 and 151 s on 2011_10_03_drive_0027.
  - The 3 nearest eligible frames lie 13 s away (24 s at most).
  - The 9 dropped drives are exactly the 9 shortest (spans 1–20 s, 195 photos, 30% of KITTI). These are the drives where a calibration would be closest in time.
- **Scenario (simA).**
  - Drive sd .02, frame error that drifts over about 60 s (sd .04): random R6(3) gives G +14.8 [−5.2, +31.2], D .0056, and fails. The 3 nearest frames give G +35.1, D .0132.
  - Drives with a slow trend (±.003 ln/s, no offsets): random anchors −31.9%, nearest +54.9%.
  - Visual odometry with an IMU carries scale forward continuously, so "nearest" is the closer model of a sensor.
- **Change.**
  - Add R6n(3): the 3 eligible frames nearest in frame number (ties go to the earlier frame), with the exact expectation.
  - A KILL is decisive only if both R6(3) and R6n(3) give it; otherwise "depends on which frames anchor".
  - Print Test A also at gap 30, n = 3 (25 drives).
  - In R§9, replace "R6 … is an upper bound" with: "optimistic about noise (truth, no drift), pessimistic about timing (anchors 13–151 s away, the 9 shortest drives dropped); the net direction is unknown."

**4. MAJOR: R§5.3.3. The re-read positive control of Test A is true by construction.**
- **Problem.** The error R6 carries over from a per-drive plant is always 0: the plant cancels exactly in e_i minus the mean of the anchors. The dry run prints "carried +0.0e+00, share not carried 1.000".
  - So the control fails only on a code error, and the selftest already checks that ("R6 must ignore a per-drive plant").
  - The rules' objection to the literal reading is correct: it would mix in the clean comparison and could turn a real KILL into "no verdict". But the replacement does not check what a positive control should check: whether the marks can see an effect of a size that matters.
- **Change.** Turn the power line into the control, and let it gate only a KILL:
  - "Power control (moge2_withK): 200 plants of +d on a random half of the 28 drives, d = .06 (or d set by rule so that R7's expected extra drop over R4c-LODO is .015). If fewer than 80% of plants would pass the run, a KILL is reported as 'not decisive: the marks cannot see a spread of d/2 between drives'."
  - Keep the +.10 plant as description.

**5. MAJOR: R§5.3.4. Test A's negative control cannot detect what it is said to detect.**
- **Problem.** A per-day calibration or truth offset makes anchors from another day *worse*, not better. So the control holds most clearly exactly when that confound is present.
- **Scenario (simA2).** No per-drive offset at all; the other days are +.10 against 2011_09_26; frame sd .03.
  - The run passes: G +38.0 [+14.8, +52.4], D .0177 [.0050, .0312].
  - Other-day anchors over same-drive anchors: −245% [−274, −217], so the control "holds". The whole gain is a day offset.
  - Trends up to ±.005 ln/s did not make the control fail either (lower end −0.0). It is almost impossible to fail.
- **Change.**
  - Add a placebo that gates only a PASS: anchors are one uniform frame from each of 3 *other drives of the same day*.
    - 2011_09_26 has 20 other drives; the other days have 0–2, so this covers the 13 kept 09_26 drives.
    - If their drop over R4c-LODO is at least half that of R6(3) on the same drives, or its lower end is above 0, a PASS becomes "PASS, not specific to the drive (day-level calibration or truth)".
  - Print G and D separately for the 13 drives of 2011_09_26 and the 6 of other days. The LODO median is set by 09_26 drives, so a day offset shows up only in the other 6.
  - Keep the brief's other-day comparison as description.

**6. BLOCKER: R§5.4.1–2. One set can carry Test B's verdict.**
- **Problem.** Sets count equally. HAMMER (7 places) has an unexplained offset with K in all 23 published runs with K (S8; its focal file was checked and is right).
  - The offset is shared by all 7 places, so redrawing places gives a tight interval.
  - The builder's own forecast in R§7 names this risk ("one set in seven can carry the average"), but no rule guards against it.
- **Scenario** (simB.py, all offsets 0 except HAMMER):
  - HAMMER +.24: seven sets +23.2 [+18.8, +27.0], PASS; without HAMMER −5.7 [−7.1, −4.3], KILL.
  - HAMMER +.15: +9.1 [+3.6, +13.6] over R4, not shown; but +10.7 [+5.6, +15.0] over R4c, PASS.
- **Change.** "PASS only if the seven-set gain passes AND the point gain is at least 10 with each single set left out of the average (c0 and s2 unchanged). Otherwise 'PASS on seven sets, carried by <set>', which counts as not shown in the memo." Print the seven leave-one-set-out gains. At the least, require "and without HAMMER".

**7. BLOCKER: R§4.6 (shrinkage target) together with R§5.4.1 (baseline R4). Labels can be credited with the constant's work.**
- **Problem.** When labels are weak, R5(shrunk) falls back to c0, the R4c offset. So R5 over R4 contains R4c over R4.
  - If a constant from other sets helps with K on a feeding, Test B passes without any label information.
  - If it hurts (on P_cut, .0407 is −15.3% with K), Test B is pushed toward KILL.
  - This also feeds "depends on feeding".
- **Scenario (simB.py).** A common offset of −.05 on every set, nothing specific to a set:
  - R5(5, shrunk) over R4: +15.2 [+9.8, +20.0], PASS.
  - R5(5, shrunk) over R4c: −3.9 [−5.4, −2.4], KILL.
  - R4c over R4: +18.4.
- **Change.** "PASS needs the marks over R4 *and* over R4c. KILL needs the 97.5% end below 5 over the better of R4 and R4c on that feeding (the lower point score)." R5 over R4c then stops being description only. Also require KILL on the raw estimator, so the decisive call does not hang on the one free choice.

**8. MAJOR: R§5.6 and the program. Any control failure voids both verdicts.**
- **Problem.** A power or positive control protects a KILL; a null or placebo protects a PASS.
  - As written, a failure of Test B's positive control from the shrinkage rule (finding 9) would void a clear B PASS.
  - Test A's negative control can only fail when same-drive anchors are useless, which is a true KILL, and it would then void that KILL.
- **Change.** "A failed positive or power control removes only KILL (it becomes 'not shown'). A failed null or placebo removes only PASS (it becomes 'not shown'). Both are reported."

**9. MAJOR: R§5.4.3. Test B's positive control can fail for a reason unrelated to labels, and it tests only the easiest set.**
- **Problem.** The shrink weight uses s2 pooled over the other six sets. KITTI has the smallest spread, so the pooled s2 overstates the noise of its labels and over-shrinks.
- **Scenario** (simB3.py, KITTI spread sd .046, c0 = 0). Share of the oracle's reduction recovered by the shrunk estimate:

  | pooled s2 vs KITTI's own variance | 1× | 2.9× | 5.8× | 12× |
  |---|---:|---:|---:|---:|
  | recovered | .90 | .84 | .71 | .38 (fails) |

  - Over other values of c0, the 12× case runs .38–.66. The raw estimate recovers .92 throughout.
  - With KITTI spread sd .033 the control fails from about 11× (c0 = −.03).
  - The ratio on real data is unknown before the run. From K53's per-set errors with K it could be several-fold.
  - A pass on KITTI says nothing about power on the seven-set average, which the verdict uses.
- **Change.** Run the control on all seven sets: centre each set with its own R5* constant, add −.080 to every set, and require recovery of at least .70 on the seven-set average. Show KITTI alone as description, print the raw recovery beside it, and let it gate only KILL / not shown (finding 8).

**10. MINOR: R§5.4.3. Test B's null control is almost impossible to fail.**
- **Problem.** After centring, R4 equals the best single constant for the set. Labels from other places carry no information about the scored place, and leaving that place out pushes the label mean slightly away from its offset. So R5 can beat R4 only through leakage from the scored place, which the selftest already checks. Across my simulations the null gain ran from +0.0 to −121%.
- **Change.** The centring itself is justified. Call this control a leakage check. The nulls that matter for a false PASS are findings 6 and 7.

**11. MAJOR: R§4.6 (label pool) and R§3 on DIODE. "Other places" there are not independent.**
- **Structure.** DIODE's 20 scans come from 6 scenes (1, 4, 5, 5, 3 and 2 scans).
  - For a scan of scene_00021 or scene_00022, 4 of the 19 other scans share its scene, so about 1 of the 5 labels comes from that scene.
  - About half the labels come from the same half, indoor or outdoor. The R3 same-camera result shows the offsets differ by half: −.158 indoors vs −.056 outdoors, camera unknown.
  - The labels are then optimistic, and the 20 scans are redrawn as 20 independent places. The paper's S5 shows that counting DIODE's 6 scenes as places changes verdicts.
- **Change.** On DIODE, leave the scored scan's scene out of the label pool. Print the primary Test B gain with DIODE redrawn by scene, as description. State in R§9 that NYUv2 blocks of 8 and iBims-1 photos are not scenes.

**12. MAJOR: R§2.3 and R§5.5 (P_whole). Two handicaps specific to whole photos are not handled.**
- **(a) Principal point.** On whole photos the MoGe-like models get only an angle of view and assume the axis runs through the middle.
  - The axis is 6.8° off on DDAD and 4.3° on iBims-1.
  - D147 condition 1 makes X22 give its verdicts with K also without these two sets; X18 does not.
  - A Test B difference between feedings can then come from this handicap, which labels can fix, and would be called "depends on feeding".
- **(b) Padding of wide photos.** Two of Test A's three runs on P_whole (UniDepthV2, UniK3D) use 3.3:1 KITTI photos. X22 lists the padding step for such shapes under "Not covered".
- **Change.**
  - "On P_whole, Test B is also given without DDAD and iBims-1; if that differs, the verdict 'hangs on DDAD and iBims-1, where the MoGe-like models get no principal point'."
  - "Test A on P_whole is also given for moge2_withK alone."
  - Gate W checks only seven-set numbers for MoGe-2 and MetricAnything. Add a KITTI check of the Uni models' K errors if X22 commits one.

**13. MAJOR: the SCOPE_MEMO deliverable. RULES.md has no section on it.**
- **Problem.** Which 8 or fewer numbers go in the memo, and how outcomes map to recommendations on (a), (b) and (c), would be chosen after the results.
- **Change.** Add R§12 with fixed numbers. Suggested:
  - Test A, moge2: D over R4c-LODO with its upper end.
  - Test A: R6(3) over R4 and over R4c-LOSO.
  - Test A: the R7 ceiling.
  - Test B: R5(5, shrunk) over R4 and over R4c.
  - Test B: the same leaving one set out (smallest) or without HAMMER.
  - R4 over R2 on P_whole.
  - K53, cited.

  Add a table from outcome to recommendation (sketch below).

**14. MAJOR: R§3. Where the intervals are badly too narrow for the marks used.**
- **Test B holds the seven sets fixed.** The decision is about new deployments, that is, about which sets. In finding 6, a gain from one set got an 8-point-wide interval. Show the gains with one set left out.
- **KITTI.** The 19 drives come from 4 days, 13 from one, but are redrawn as independent; any day effect is ignored (finding 5).
- **HAMMER (7 places) and ETH3D (10).** Redrawing so few places gives intervals that cover too rarely, whatever is done with the label pool.
  - In my simulation of one set (simCov.py), the interval covered the true population gain in .84 / .91 / .92 of data sets at 7 / 10 / 28 places with the pool held fixed.
  - With the pool redrawn it covered .82 / .95 / .95 (40 repeats only).
  - So redrawing the label pool is not worth it: the fixed pool costs little, the few places cost more. Put these numbers next to the sentence "somewhat narrow".
- **Constants fitted once.** This ignores the uncertainty of c0 and of the LODO constant. The effect is small (LODO uses 27 drives); state it.
- **D has no interval** (finding 2).

**15. MINOR: R§4.6 wording and the curve over n.**
- "A set with n or fewer places besides p" contradicts the code, which drops a set only if P−1 < n, and the rules' own FIORD example (kept at n = 3). It should say "fewer than n".
- At n = 10, ETH3D and HAMMER drop out, so a fall from R5(5) to R5(10) can be HAMMER leaving. Also print R5(1, 3, 5) on the five sets of n = 10.

**16. MINOR: R§6 and R§9. On P_cut, the "camera unknown" rungs R1 and R2 were turned and cut with the true camera (X16).**
- They are not RGB-only, so R4 over R2 on P_cut is not what the focal buys.
- Say so beside the ladder and in the memo's line on (a), and use P_whole for (a).

**17. MINOR: R§9 is missing these points.**
- Visual odometry or SLAM with an IMU or GPS measures metric depth by triangulation, without a depth model, and can give scale at the scored frame itself. The ceiling for a per-frame metric source is all of R4's error, which this test does not bound. Test A measures only a drive-level correction of one monocular model (AGENTS §2 scope).
- HAMMER's offset with K is unexplained, and DIODE's axis-vs-ray question (3–4%) is open. Labels absorb such truth conventions of a set, and a gain there is not a gain for a deployment.
- Labels spread over n distinct places are optimistic for a deployment whose labels come from one or two sites.
- The 3 runs share truth, drives and days, so they are not three replications. A per-drive truth error lifts all three together.
- The LODO median is set by 2011_09_26 drives, so day effects show only in the other 6 drives.
- R6 uses a mean of 3 frames and LODO a median. Under the |e| score a mean is less robust, which is pessimistic for R6.

**18. MINOR: R§5.5. "Protocol-robust" is undefined when one feeding gives NO VERDICT.**
- DIODE is identical in both feedings (1/7 of Test B's average), so agreement is partly built in.
- A PASS carried by HAMMER would come out "robust" on both feedings.
- **Change.** "Protocol-robust only if both feedings give the same verdict under the same rules, with no control failing on either. If either gives NO VERDICT: 'one feeding only'."

**19. MINOR: R§7 forecast.**
- It is correctly labelled as not blind.
- Missing: forecasts for each control, for Gate W, for Test B's seven-set verdict on P_whole, and for how many of the 3 runs pass.
- "B on KITTI differs (whole: labels help, cut: they do not)" names no printed quantity or mark. Make it, for example: "KITTI R5(5, shrunk) over R4 ≥ 10% on P_whole and < 5% on P_cut, 80%".

**20. MINOR: R§4.6 naming.** With one coordinate this is not James–Stein, whose dominance needs at least 3. It is the positive-part empirical-Bayes rule c0 + max(0, 1 − SE²/(Y−c0)²)(Y−c0), which sets the step to 0 whenever |Y − c0| ≤ SE. Name it that way; the rule itself can stay.

**21. MINOR: R§8 and the brief's "prints the sha256 of each input".**
- In `whole` mode the X22 `*.jsonl` files are not hashed: the header lists only the npz, the place file and the Gate 1 files. Hash every file read, together with the X22 commit.
- `code/__pycache__/x18_ladder.cpython-311.pyc` appeared at 21:16:59. It was not created by me: I never imported `x18_ladder`; my simulations used a scratch copy with `-B`, and selftest and dryrun ran the script directly. `git add research_autonomy/experiments/X18_information_ladder` would commit it, so the builder should remove it first. I did not touch it.

## What each outcome would license (and where it would be mislabelled)

**Test A.**
- **PASS:** a truth-based correction per drive beats a constant from about 600 labelled photos of the same car by ≥10% and ≥.010 ln on 19 KITTI drives. That is worth a scope discussion of (c), not proof that a sensor works. With the current negative control, a day offset is not excluded (finding 5).
- **KILL:** at most "a drive-level correction from 3 frames at least 10 s away adds < X beyond a same-car labelled constant, on KITTI".
  - It does not license "a metric sensor buys little" for (c): over K alone, or over a sensor-free constant, the anchor is not tested (finding 1); nor is local or per-frame scale (findings 3 and 17).
  - It is mislabelled whenever the upper end is above the marks (finding 2).
- **NO VERDICT:** as written, almost unreachable. In practice Test A always gives a verdict.

**Test B.**
- **PASS:** "labels from 5 other places of the same exposed set remove an offset that K leaves". It is mislabelled if carried by HAMMER (finding 6), by the constant (finding 7), or helped by DIODE scene leakage (finding 11). It says nothing about new cameras (R§9).
- **KILL:** the strongest statement it can make: labels add less than 5% beyond K on these seven sets. On P_cut it can be pushed there by shrinking toward a harmful c0 (finding 7).
- **Not shown:** no information, and the likely outcome given the few places of HAMMER, ETH3D and DIODE.

**(a) the true focal:** no test, only the ladder, and on P_cut it is confounded by the cut made with the true camera (finding 16).

**"Depends on feeding" for Test B** can come from c0 changing sign between feedings (finding 7) or from the principal-point handicap on whole photos (finding 12), not from the labels.

## Design choices I checked and consider sound
- Gate L with its stop rule.
- Paired redraws: the same generator and draws for every arm, draw 0 = the data, and Table 5's seeds and set order.
- Exact enumeration of anchor subsets for n ≤ 3. The same label draws are used across models, n and estimators, and the half-draw check is there.
- c0 and s2 come only from other sets, and labels never come from the scored place (checked by the selftest).
- Centring KITTI in Test B's controls; the stated reason (the −.08 offset on whole photos) is right.
- The rules' objection to the literal reading of Test A's positive control is right; the problem is only the replacement.
- The correction to the brief on KITTI frame spacing (verified), and drive drops decided from frame numbers before any error is seen.
- LODO uses all 27 other drives, the dropped ones too.
- DIODE taken from the npz in both feedings; X22 read only after its RESULT is committed; `read_whole` as the only function that may change, behind Gate W.
- Test B's KILL mark (upper end below 5) is a real "shown small" test.
- Comparing Test B against R4 rather than R2 is right as far as it goes (finding 7 adds R4c).
- Places taken from Table 5, with assertions against Table 4's place file and the locked ETH3D scenes.
- The recount plan with stated tolerances.
