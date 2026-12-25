# X18 review 3 (fresh agent, the revised code against RULES.md version 2), returned 2026-12-24, before anything was scored

Saved word for word from the reviewer's report. Answers: RULES.md §11.D.

---

# X18 review 3: does the revised program carry out the revised rules?

I scored nothing. I ran `selftest` (exit 0) and `dryrun` twice. The outputs are in `/private/tmp/x18_review3_dry.txt` and `/private/tmp/x18_review3_dry2.txt`. Every other test fed made-up numbers to the program's own functions; those scripts are in `/private/tmp/x18r3/`. The real npz was read for structure only (`ds`, `fn`, `pl`), never `E`. I wrote nothing in the repo, and no `__pycache__` was created.

**Summary.** I found two BLOCKERs, both in the qualified verdicts. In Test A, a pure day offset still gets a qualified PASS. In Test B, the qualified KILL breaks the rules' own claim that the guards never create a verdict. There are also two MAJOR points (one rules wording, one label of the brief's verdict) and a list of MINOR fixes.

## Findings

**1. BLOCKER: the same-date placebo cannot see the confound it was added for, so a pure day offset gives a qualified PASS.**
- **Where.** R§5.3.4 (placebo bullet) and R§5.3.5 PASS line. Code: `test_a` lines 331, 346-347, 362-364, and `far_anchors`.
- **Why.** The placebo only scores the 13 drives of 2011_09_26. LODO's median is set mostly by drives of that day. So an offset carried by the 6 other-day drives never shows in the placebo.
- **Failing case** (`t_dayoffset.py`). This is review 2's simA2 scenario, which §11.C.5 says is now answered.
  - Set-up: KITTI e_K = N(0, .03) per frame, plus .10 on every drive not of 2011_09_26, with no per-drive offset. Three seeds.
  - All three runs: G about +38 to +44, lower ends +16 to +22; D .018 to .021.
  - On 2011_09_26 alone G is −2 to −6; on the other days alone it is +68 to +72.
  - The brief's other-day control gives −237% to −304%, so it holds.
  - The placebo gains −2 to −5, and R6(3)'s drop on the 09_26 drives is below 0, so it is not raised.
  - Result: **qualified PASS** in every seed.
- **Fix.** Use a day-group placebo on all kept drives:
  - For a 2011_09_26 drive: 3 distinct other 2011_09_26 drives.
  - For any other drive: 3 distinct drives from the other 6 drives not of 2011_09_26.
  - One uniform frame each, 2,000 draws, generator [20261224, 5, photo index].
  - Score it over R4c-LODO on all kept drives (19 on P_cut) with the same raised rule.
  - Checked on the same scenario (`t_groupplacebo.py`): placebo drop .0175 to .0193 against R6(3)'s .0176 to .0192, raised in all three runs.
  - Optionally, PASS could also require a point G ≥ 10 on the 2011_09_26 drives alone in at least 2 runs.
  - Add to R§9: the other-day group mixes four dates, so an offset that differs by date is caught only in part.

**2. BLOCKER: Test B's qualified KILL can come from a brief's PASS (or not shown), against the Status paragraph.**
- **Where.** RULES.md l.7 says the guards "never create one". R§5.4.5 bullet 2 and §11.A.4 allow it. Code: `test_b` lines 400, 428, 433.
- **Failing case** (`t_verdict_b.py`). Every set has offset −.05 (place sd .01, photo sd .02).
  - R5(5, shrunk) over R4: +63.7 [+62.1, +65.2], so the brief's mark is PASS.
  - The better baseline is R4c. Over it: shrunk −2.9 [−3.6, −2.3], raw −8.7 [−10.2, −7.4]. Every leave-one-set-out gain over R4c is below 0. The positive control holds.
  - Output: "brief's marks: PASS; qualified: **KILL, decisive**".
  - A recount that follows l.7 gives "not shown" instead.
- **Fix: the team lead chooses one.**
  - (a) Make `kq` also require `brief == 'KILL'`. Otherwise print "not shown (labels add nothing beyond a constant from other sets)".
  - (b) Recommended, since it is review 2's design and is sound. Reword l.7: "…never create one, except Test B's decisive KILL. It is judged over the better baseline and can stand where the brief's mark over R4 is PASS or not shown; the memo then says labels buy nothing beyond a constant from other sets." Name this case in §11.A.4 and in the §12 (b) row.

**3. MAJOR: "at least 2 runs are decisive non-passes for both R6(3) and R6n(3)" can be read two ways (R§5.3.5).**
- The code counts runs that are decisive for both anchors in the same run: `dec = sum(dn and dnn)`.
- **Failing case** (scripted marks, `t_verdict_a.py` S3). R6(3) decisive in runs 1 and 2; R6n(3) decisive in runs 2 and 3; power .9.
  - The code gives "not shown".
  - The reading "2 runs decisive for R6(3) and 2 runs decisive for R6n(3)" gives "KILL, decisive".
- **Fix (wording).** "at least 2 runs are each a decisive non-pass both for R6(3) and for R6n(3) (the same run for both)".

**4. MAJOR: the "brief's verdict" line ignores the brief's own controls, so the memo can misreport it.**
- **Where.** l.7, R§5.5, R§12. Code `test_a` line 361 and `test_b` line 400.
- The brief says "If a control fails: no verdict for that test".
- The brief's literal positive control for A works out to 1 + (R4c-LODO − R6(3)) / mean added. It falls below .80 whenever R6(3) is worse than R4c-LODO by more than 0.2 × the added error: about .0028 ln at the dry run's added .0138. The builder's forecast (D between −.004 and +.006) includes that region.
- In that case the brief's procedure gives "no verdict for A", while the program prints "brief's marks: KILL".
- **Fix.**
  - Label the line "brief's marks (no controls applied)".
  - Add one line "the brief's procedure read literally: <verdict | NO VERDICT (which control)>". Use the literal ratio as a mean of per-plant ratios ("on average"), the other-day control, and Test B's KITTI-only plants on uncentred errors.
  - Use that line in the memo's "names the brief's where they differ".

**5. MINOR: Test B prints a wrong reason when only the positive control fails.**
- **Where.** `test_b` line 431.
- **Case** (`t_reason_b.py`, no offsets, photo sd .16). Every leave-one-set-out gain, both estimators and both baselines are KILL; recovery is .235.
- The program prints "not shown (positive control fails; a KILL leans on one set, one estimator or one baseline)". The second reason is false.
- **Fix.** Condition `brief == 'KILL' and pos and not kq`, or test the leave-one-set-out, estimator and baseline parts separately.

**6. MINOR: "DIODE redrawn by its 6 scenes" also changes the point weights (R§5.4.4; `test_b` line 412).**
- `Sc` makes photos equal within a scene. Scans hold 18 to 73 photos (scene_00022 has 261), so the point value moves, not only the redraw unit.
- **Fix.** Either say "scenes as places, photos equal within a scene (as in S5)", or average scan means within each scene.

**7. MINOR: wording an independent recount needs.**
- **(a) Place order.** Labels are strings sorted as strings: NYUv2 `str(photo//8)`, DDAD `str(clip//80)`, HAMMER 'scene10' before 'scene2'. This matches e28, but "photo number // 8" reads as numeric.
- **(b) Percentiles.** Say numpy's default (linear interpolation).
- **(c) B's positive-control share.** It is a ratio of seven-set average scores, not the mean of seven per-set shares (made-up: .8899 vs .8893).
- **(d) The brief's literal ratio** is a ratio of sums in the code; the rules don't say so.
- **(e) R§5.4.5 PASS.** Write "every leave-one-set-out point gain of R5(5, shrunk)…".
- **(f) Photo index on P_whole.** R§2.4 defines it as the npz row, but on P_whole the code uses the row among kept photos. One lost KITTI photo makes index 0 = npz row 1 (`t_whole.py`). That changes the R6(10), other-day and placebo draws. Carry npz rows through `read_whole`, or reword.
- **(g) R§5.6 "the implementation check removes both".** Say that it removes PASS and KILL from the qualified verdict, and that the brief's-marks line is still printed.
- **(h) R§5.5 "protocol-robust".** Label the case "same verdict, a control failed on one feeding", and say which controls apply to the brief's-marks verdict.
- **(i) R§12 (b).** Say what "on both feedings" means when only P_cut exists.
- **(j) "X22's last commit"** is actually the last commit touching RESULT.md.
- **(k) "brief's version on KITTI" in Test B** uses centred errors; call it "KITTI alone (centred)".
- **(l) P_whole "moge2 run also reported alone".** Define what that verdict is, and print a line for it.

**8. MINOR: `read_whole` robustness (tested in `t_whole.py`).**
- A W record without `n` or `n_truth` silently skips the 99% rule: KITTI records with n=10 and no n_truth are all kept. judge.py would raise. Stop instead.
- '7.9%' and an en dash ('–15.3') crash with an uncaught ValueError; strip '%' and accept U+2013.
- `*.jsonl.gz` files are not read, and the program stops with a misleading "GATE W FAILS: no complete X22 photo in NYUv2".
- Record hashes are printed only after `read_whole` returns, so a stop inside it leaves them unprinted. Print them before parsing.
- The record files are not checked against X22's committed hash list. `stage1_sha256.txt` exists, presumably a stage-2 one will too. Check against it, and print how many W records match no npz photo.

**9. MINOR: selftest gaps.**
- Nearest-frame anchors are tested only at n = 1 and without ties. On the real KITTI structure, 152 of 457 photos have a tie between the 3rd and 4th nearest eligible frame.
- Add a tie case: frames 0, 100, 200, 300, 400, scored at 200, should give 100, 300, 0.
- There is no selftest for the 99% rule, the >1% stop, the verdict functions or the centring.

**10. MINOR: `read_gate1` tests `a in 'UK'` as a substring,** which accepts '' and 'UK'. Use `('U', 'K')`.

## Checked and found correct
- **Determinism and cost.** Two dry runs are identical apart from the start time and runtime. 10 to 12.5 s, 0.34 to 0.35 GB peak. HEAD fad5e46; program sha256 08c71bd0…; RULES.md sha256 798822125a…; both shown as not committed, as expected.
- **Test A verdict code** (`t_verdict_a.py`, scenarios S1-S6):
  - Order: NO VERDICT, then PASS (≥ 2 runs clean of both negative controls), then decisive KILL (power ≥ .80; 160/200 counts as holding), then not shown with the right suffixes.
  - X = largest upper end of R6(3)'s D. The brief's A and B marks are exact.
- **Plants.** Generator [20261224, 4, i, t], `permutation(28)[:14]`, LODO refitted, R6 recomputed. Implementation share = 1 − Σcarried/Σadded. Power share = the moge2 run passing the brief's marks. Curve at .04 to .10 printed.
- **Generators.** Keys 1 to 5 as in R§3. Fresh bootstrap weights per (set, P′).
- **R6 and R6n.** R6(3) is exact for every photo. Kept and dropped drives match R§2.4 (19 kept; the 9 named drops). R6n equals a brute force with ties to the earlier frame for all 457 photos.
- **Other-day and placebo anchors.** Other-day pools are 7 drives (for 2011_09_26) and 21 (for the rest), distinct drives, all 652 photos. The placebo pool is 20 drives, only for 2011_09_26. Its rule matches "lower end > 0, or R6(3)'s drop there > 0 and placebo drop ≥ half of it".
- **Labels.** DIODE has 6 scenes (1, 4, 5, 5, 3, 2 scans). The smallest label pool is 15 places, and 15 to 19 depending on the place. Labels never come from the scored scene, every row has distinct places, and place choice is uniform. nmax = min(10, the smallest label pool). Drop rule as stated: ETH3D and HAMMER out at 10, FIORD out at 5 and 10, DIODE stays.
- **Test B controls.** Centring is exact (`k_set(e_c + d) = −d`). R5* = |e_c| and R4 = |e_c + d|. c0, s2 and the label draws are unchanged.
- **Brute-force checks.** R5 shrunk and s2 both match a brute force.
- **Test B qualified PASS.** The HAMMER-only case gives "not shown (one set carries it)".
- **`read_whole`.**
  - The 99% rule matches judge.py `value()`: n = 989 of 1000 is lost, 990 is kept. `e` None or NaN is lost.
  - The >1% stop equals X22's C4: 2 of 100 iBims-1 photos stop the run, 1 does not.
  - A set with no records stops cleanly. The alternative field names work, KITTI frames and days are carried over, DIODE comes from the npz, and a Unicode minus is accepted.
  - The fields read match X22's `run.py`; frames R and X and the model moge2_normal are skipped.
- **Other checks.** The X6 place file holds the five models; the commit check and the refusal of `cut` and `whole` when uncommitted work.
