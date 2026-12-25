# A3 follow-up S1: the place part with the seven benchmarks as units. Rules

**Status:** written 2026-12-25 by session A3. Frozen when committed together with `s1.py`; the commit id is the freeze. Nothing has been run on real errors before the freeze; only `s1.py selftest` (made-up numbers) has run.

**Approval:** the team lead, under D146, message of about 01:15 EST on 2026-12-25 ("A3-S1: APPROVED"). Scope: CPU only, stored errors only, one reviewer, a blind recount of the verdict-bearing numbers only. Budget: at most .1 CPU hour for the run. Commits by path in `research_autonomy/audits/A3_claims/followups/S1/` only.

**Where it comes from:** idea A3-S1 in `team_lead/inbox/ideas/IDEAS_a3.md` (cycle 1), answering A3 findings F003 (the "five of seven" count: a bar chosen after the data, and HAMMER counted as shown at a lower end of .04), F002 (vote counting) and in part F007 (dependent NYUv2 and DDAD blocks).

## Question
With each of the seven benchmarks counted once, what is the mean place part c_place of the two lines, camera unknown, on cut and on whole photos? Does an exact sign-flip test over the sets exclude 0, also with any one set left out? Does the pooled lower end reach the bar of .15 that section 4.1 of the paper fixed before any test?

## What is known before the run, and the mark
- The per-set point values are printed in `experiments/X22_table5_uncut/shared.out.txt` (Table 4 and S8 of draft 10). The desk pooled value, cut, camera unknown, is .54, t(6) [.29, .79], and was known when these rules were written (it is in the ideas file). **So everything here is [E] and post hoc: a description with a registered rule for its wording, not a confirmatory test.** The paper must say so if it uses it.
- **The pass marks are already known to be met (reviewer, point 1).** From the printed values, camera unknown: cut, sign-flip p .0156 (its floor), lower end .290, worst leave-one-out lower end .213, leave-one-out p .031; whole, p .0156, lower end .265, worst leave-one-out lower end .193. P1 with P3 amounts to a count of seven positive values of seven: any one negative value gives p ≥ 4/64. **So only the reproduction gate, the controls (N1, N2, PC) and K4 can change the class.** The paper must not present the p value as a test that could have failed; it is a description of seven positive values with a pooled estimate, checked for validity by the controls.
- What the sign-flip test means here: conditional on these seven sets (it treats the sign of each set's value as exchangeable under "no shared place part"), it asks whether the seven values are jointly positive beyond what sign symmetry allows. It does not make the seven sets a sample of benchmarks; the prediction interval for one more set is printed for that.

## Data (stored only; no model run, no download)
- Whole-photo errors are used raw, as `code/x22/shared.py` uses them (not with `judge.value`'s 99% coverage rule). A missing one becomes NaN and fails the reproduction gate, which VOIDs the run.
- Cut photos: `results/dimed_errors/errors_44runs.npz` (sha256 prefix 3a4c1fb5, checked by `e28_without_diode.read_public`), runs `moge2`, `metricanything_pointmap`, `unidepth_v2`, `unik3d`, with suffix `_withK` for the true camera.
- Whole photos: `results/x22/*.jsonl` read by `code/x22/judge.py::load` (X22, D152). DIODE was not run again; its whole-photo errors are its cut ones, as in X22.
- Places (primary): the paper's places from `read_public` (NYUv2 index // 8: 157; DDAD frame // 80: 50; KITTI drives 28; ETH3D scenes 10; iBims-1 photos 100; DIODE scans 20; HAMMER scenes 7).
- Real units (sensitivity and kill item K4): DDAD's 23 drive groups (`experiments/X20_ddad_second_truth/scene_drives.json`, sha256 9a452c53…, as the team lead fixed) via PU1's frozen `pu_lib.DdadScenes` and `pu_lib.drive_groups`, also DDAD's 50 scenes; DIODE's 6 scenes (the `scene_…` part of the file name). NYUv2's 215 real rooms are not on this machine's record paths; NYUv2 stays at the paper places here, and PU1's room value replaces it when PU1 reports (see K4).

## Definitions
- Line error at a place: the mean over the line's two models of the mean over the place's photos of the signed size error e (section 3.1). MoGe line = MoGe-2, MetricAnything; Uni line = UniDepthV2-L, UniK3D-L.
- c_place of a set: c after each line's set average is taken away, 2·mean(a·b)/(mean(a²)+mean(b²)) over places (section 3.3; `code/x22/shared.py::share`).
- Set-level statistics of one condition, from the seven values x_s (sets equal): mean m; sd; 95% t interval with 6 degrees of freedom; exact two-sided sign-flip p = share of the 2^7 sign patterns whose |sum| is at least the observed |sum| (its smallest value is 2/128 = .016; the test's size at .05 is 3/64 = .047); leave one set out (7 times: mean, t(5) interval, sign-flip p over 2^6, smallest 2/64 = .031); between-set sd; 95% prediction interval for one more set, computed on the Fisher-z scale and turned back (so it stays within −1 and 1; reviewer, point 9); a Fisher-z interval for the mean (description).

## Conditions
- **Primary:** camera unknown, cut photos (A) and camera unknown, whole photos (B), paper places. The reason is the scope of the claim: the front matter's "five of seven" is a camera-unknown statement.
- **Description only:** true camera, cut and whole. Known from the printed values (reviewer, point 3): with the true camera P2 fails (lower end about .08) and P3 fails (worst leave-one-out lower end about −.06, leave-one-out p .094); DIODE is −.52 there. **Any use of a PASS must say that the true camera fails P2 and P3.** the ten sets of Table 4 from their printed point values (ZEDD, RELLIS-3D and FIORD are [P]); real units.

## Reproduction gate (before anything is read)
The per-set c_place on the paper places must equal the values printed in `X22_table5_uncut/shared.out.txt` to within .0051, for U and K, cut and whole (28 values). If not, the run is VOID.

## Pass marks (each primary condition)
- **P1:** sign-flip p ≤ .05 over the seven sets.
- **P2:** t(6) lower end ≥ .15. The number .15 comes from section 4.1, where it was set for values corrected for errors of the measured depth, on each of two new sets. Meeting it here, uncorrected and pooled over exposed sets, does **not** meet that plan's bar, and the paper must not say it does (reviewer, point 2).
- **P3:** every leave-one-set-out sign-flip p ≤ .05 and every leave-one-out t(5) lower end > 0.

## Controls (each primary condition; seed 20261225)
- **N1, null medians:** 5,000 replicates in which, within every set, the Uni line's place errors are shuffled across that set's places. In each set the share of null c_place above 0 must lie within .50 ± .05. (The null mean is 0 by construction under a shuffle, so it cannot check anything; the share above 0 checks the median, a part of the sign symmetry that the test assumes, most of all on HAMMER, 7 places, and ETH3D, 10. Reviewer, point 4.)
- **N2, false positives:** in the same replicates, the share with sign-flip p ≤ .05 must be at most .06 (the test's size under symmetry is 3/64 = .047). This is the real validity check: on made-up skewed (lognormal) lines the reviewer found a size of .065, so skewed real place errors can VOID the run here. The share meeting P1 to P3 together is printed.
- **PC, positive control:** 2,000 plants (reviewer, point 8: 200 plants make the recount tolerance fail by chance). In each, every set's two lines are centred, the Uni line is shuffled across places, and one shared place component, normal with variance .40/(2−.80)·(var a + var b), is added to both, which gives c_place = .40 in expectation. The plant is found if sign-flip p ≤ .05 and the t(6) lower end > 0 (the test's own rejection); it must be found in at least 80% of plants. Printed as description: the share that also reaches the bar of .15, and the share found at a planted .25.
- *Chosen on made-up numbers before the run, and said here:* on made-up lines with the real place counts, the test's own rejection finds a .40 plant in 84 to 89% of cases, and with the bar of .15 as well in about 64%. So the bar stays a pass mark on the estimate (P2) and is not part of the control. 5,000 null replicates (not 1,000) keep a false VOID from N2 below 1%.

## Kill marks (from the idea, unchanged in substance)
Keep A3's wording ("four of seven, HAMMER on the border") and drop the pooled sentence if any of these happens:
- **K1:** a pass mark P1, P2 or P3 is not met in a primary condition;
- **K2:** N1 or N2 fails (the run is then VOID, not a result);
- **K3:** PC fails (VOID);
- **K4:** with DDAD's 23 drive groups and DIODE's 6 scenes as units, the pooled t(6) lower end is 0 or below in a primary condition. Later, when PU1 reports: the same with PU1's NYUv2 c_place at real rooms, camera unknown, cut and whole (from PU1's rerun of `code/x22/shared.py` at room units), and PU1's DDAD drive-group value if it differs, DIODE staying at its scenes. Until PU1 reports, a PASS is **provisional**. The duplicate DDAD photo (`val/001879/CAMERA_05`) gets the unit of `val/000148/CAMERA_05`, as in PU1 (`pu_lib.DDAD_DUP`). `s1.py` checks the sha256 of `scene_drives.json` and that there are 50 DDAD scenes, 23 drive groups (PU1's `drive_groups`, its file rule) and 6 DIODE scenes, and stops otherwise.

## Classes
- **PASS** (both primary conditions): the paper may replace the vote count in the front matter by the pooled estimate, marked [E], camera unknown, cut and whole, described as computed after the per-set values were known, with the prediction interval beside it and the truth confound sentence unchanged.
- **FAIL:** a pass mark or K4 fails: keep the vote count with A3's wording.
- **VOID:** the reproduction gate or a control fails: no reading. If the gate fails, `s1.py` stops before computing anything else and exits 1; a VOID control makes S1 as a whole VOID (exit 3), not FAIL.
The result per primary condition is printed; S1 passes as a whole only if both do.

## What S1 cannot answer (to be said with any use of it)
A wrong measured depth that scatters from place to place also makes c_place (section 3.4; A3 F039): S1 does not touch this. On DDAD the place part hangs on UniDepthV2-L (A3 F095). The sets are fixed and chosen, not a sample. Units are the paper's, dependent within NYUv2 and DDAD; K4 checks coarser units for DDAD and DIODE only.

## Run and recount
- `python s1.py selftest` (made-up numbers) must pass first; then `python s1.py run` once, output to `run.out.txt` in this folder, with `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I`.
- **Blind recount** of the verdict-bearing numbers only, by a fresh agent that reads this file and the data, writes its own program and does not see `s1.py` or `run.out.txt`: the 14 per-set values of the primary conditions, the pooled means, t intervals and sign-flip p of both, the 14 leave-one-out results, the real-unit pooled rows, and (with its own seed) N1, N2 and PC. Agreement: deterministic numbers within .005 (p exactly); rates within ±.02 (N1 shares, N2) and ±.04 (PC, 2,000 plants); the same class.
- **Review:** one fresh reviewer reads these rules and `s1.py` before the freeze; points and answers are listed below.

## Review
One fresh reviewer (2026-12-25, about 01:35 EST) read these rules, `s1.py` and the code it imports; it ran only the self-test and its own check on the printed per-set values and on made-up lines. Verdict: "freeze after the fixes". All 11 points are taken over:
1. P1 to P3 are known to be met from the printed values; only the gate, controls and K4 can change the class: said under "What is known".
2. .15 is not the bar of section 4.1 as applied there: P2 reworded.
3. The primary condition was chosen knowing the true-camera result: justified by the scope of the claim; a PASS must say that the true camera fails P2 and P3.
4. N1 held by construction: replaced by the share of null c_place above 0 (median check); N2 named as the real validity check.
5. Bug: the printed "P1 to P3 all met" checked only P1 and P2: fixed.
6. The duplicate DDAD photo now gets PU1's unit.
7. Pinned inputs are checked (sha256, 50 scenes, 23 drive groups, 6 DIODE scenes); unit labels are no longer cut to a fixed width.
8. 2,000 plants instead of 200.
9. The prediction interval is computed on the Fisher-z scale.
10. VOID: a failed gate stops the run (exit 1); a failed control makes S1 VOID, not FAIL (exit 3).
11. The later K4 check names PU1's numbers; raw whole-photo errors and NaN handling are stated.
After the fixes the self-test passes again.
