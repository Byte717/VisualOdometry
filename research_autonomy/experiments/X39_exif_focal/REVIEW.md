# X39 stage 0: pre-registration review

**Reviewer:** an independent pre-freeze reviewer, 2026-12-29. I read `RULES.md`, `x39/stage0.py`, `x39/test_x39.py`, `acquire.py` (§ formulas), ACQUISITION §6, SHARD_FORMAT, X40 RESULT, `targets.py` and `train_student.py` (focal loss). I did not edit any file.
**Tests:** `OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -m pytest -q research_autonomy/code/nextgen/x39/` → **12 passed in 28.55 s**.

## Verdict: FREEZE AFTER THE LISTED CHANGES (F1 to F4 are required; F5 to F9 are recommended)

The formula and the readout code are correct. As written, the decision rule can return GO from EXIF-side systematic error, and the mark (ii) has a rationale that the trainer does not implement.

## What was checked and found correct
- `acquire.py:302-307, 321-339`: tan(fov_x/2) = 21.63 mm · w/√(w²+h²) / f35.
  - For 3:2 landscape this is exactly 18 mm/f35, the same as the width convention.
  - Portrait photos use the short side automatically.
  - When the crop factor comes from the sensor table, the code uses the diagonal crop factor and requires the native aspect (`:326, :334`). That makes it exact for those bodies.
  - A 4:3 crop of a 3:2 body is not handled by the formula; M4 catches it (ILC default 3:2, `stage0.py:477-481`). Orientation is handled consistently, because the labels and EXIF both use the stored upright w × h, and the aspect checks ignore rotation.
- ρ_ens matches the trainer's consensus focal (`targets.py:126-131, 190`): an equal-log mean over the five pool teachers in `base.json`.
- The worked example, PC1, PC2, the lower medians and the cluster bootstrap all check out.
- Keeping consensus-flagged photos in T is **correct**: dropping them would select on the outcome. Because the marks are a median and a share, they are robust to a few % of gross outliers anyway. No change is needed.

## Findings (ranked)

**F1 (required): a 4:3 convention offset can fake a GO.** RULES §9 (lines 174-180); `stage0.py:184-191, 921`.
- **Why it matters:**
  - On 4:3 photos (phones, Micro Four Thirds, compacts), a vendor that writes a width-based f35 shifts every ρ by exactly ln(18/17.307) = +.0392.
  - ACQUISITION §6 says the number of such vendors is unknown. The iPhone check covers Apple only, not Android.
  - This is a systematic offset, not noise. RULES §5 only *describes* it as a floor, and T∩3:2 is only a sensitivity.
  - If the teachers carry a same-sign bias of about .04 on phones, the 4:3 stratum alone sits at |ρ| ≈ .08.
- **Fix:** compute (F, S) on T twice: as stored, and with ρ_t − ln 1.04 on 4:3 photos (the width convention). GO requires both marks under **both** conventions. Also add per-class median signed ρ_ens to the mark block.

**F2 (required): mark (ii) is nearly redundant, passes a pure constant bias, and its depth rationale is not the trained mechanism.** RULES §3 "Student H4 signal" (line 38), §9 (ii) (lines 175-177).
- **Why it matters:**
  - **The trainer does not move depth with focal.** In `p3x_exif_focal`, EXIF replaces only the focal target (`targets.py:196-197`). That target enters a 0.1-weighted focal loss (`train_student.py:614-619`), while the depth targets stay as U labels. So m_H4 = a_s·ρ_ens is a hypothetical K-mode response, not the student's training signal.
  - **(ii) adds almost nothing.** It reduces to "P70 of |ρ_ens| ≥ .0871". For a half-normal |ρ|, P70/P50 = 1.54, so (i) at .08 already implies P70 ≈ .123.
  - **(ii) binds only for concentrated |ρ|, and a constant offset passes it.** PC2 case 1 (a constant ±.12) is GO. A constant can be fixed by one scalar recalibration, so it is not per-photo EXIF value.
- **Fix:**
  - State (ii) honestly as a focal-only threshold.
  - Add a de-biased mark (iii): median |ρ_ens − b_class| ≥ .05, where b_class = the per-camera-class median signed ρ_ens. Pick .05 now, before any number exists.
  - If GO holds only without (iii), the RESULT must say "bias-driven", and P3 must add a constant-recalibrated teacher-focal control.

**F3 (required): close focus and macro make EXIF wrong in one direction.** RULES §7 (line 117 onward); `acquire.py:108-112` (no SubjectDistance, FocusDistance or LensModel are captured).
- **Why it matters:**
  - Commons is heavy in macro photos (insects, plants, museum objects).
  - At magnification m, a unit-focus lens has an effective focal of about f(1+m). The true field of view is narrower than EXIF says, so a *correct* teacher shows ρ < 0. At 1:2 that is |ρ| ≈ .41.
  - The result inflates F and S, and puts wrong EXIF targets into the H4 cells.
- **Fix:**
  - Before freezing, check whether the dump's EXIF JSON carries SubjectDistance, SubjectDistanceRange or LensModel. If it does, add soft rule M10 `close_focus`: macro range, distance < 1 m, or a lens matching /macro|micro/.
  - Otherwise, use the ensemble's median depth < 1.5 m, labelled as teacher-informed by depth, not by ρ.
  - Report the mark on T−M10, and require GO to survive it.

**F4 (required): the threshold .08 has no stated basis, and F is not an upper bound on the signal.** RULES §1 (line 14), §5 (lines 101-103), §9 (i).
- **Why it matters:**
  - F measures teacher error and EXIF error combined: rounding .5/f35, the convention, focus breathing, undetected aspect-preserving crops, and distortion-correction crops. EXIF noise therefore *raises* F.
  - X37 gives an ensemble mean error of .070 against the true focal [E], so the expected F sits near .08. The verdict is close to a coin flip decided by the EXIF error terms.
- **Fix:**
  - Justify .08 by P3's minimum detectable effect, or by X37 plus a margin, in the RULES.
  - Reword §1: F is an upper bound on H4's signal only up to EXIF error, and EXIF error raises F.
  - Report F − (median floor) next to F.

**F5 (recommended): `camera` is treated as firmware.** `stage0.py:85-87`.
- **Why it matters:** the bare `camera` in FIRMWARE marks third-party apps ("Open Camera", "Camera+", "ProCamera") as firmware. Those apps can digital-zoom or crop, yet they escape M5.
- **Fix:** drop the bare `camera` token, or require the maker's name or a phone OS token next to it.

**F6 (recommended): fisheye and distortion-corrected wide photos.** `acquire.py:42` (the 14 mm floor).
- **Why it matters:** fisheye lenses with an equivalent focal of 15-17 mm pass the 14 mm floor. Their pinhole field of view is undefined.
- **Fix:** add a mark sensitivity with f35 < 20 mm excluded, and list it in §4.

**F7 (recommended): the focal35 mismatch with the candidates file is counted but never acted on.** `stage0.py:932-937`.
- **Why it matters:** `candidates_focal35_mismatch` is counted, but nothing happens if it is high. A mismatch means the manifest's EXIF differs from what the trust rules read.
- **Fix:** make the mismatches part of M1 (`acq_breach`), or add a guard of ≤ .1%.

**F8 (recommended): the deployment mismatch should be stated in the RESULT.** RULES §12 Representativeness.
- **Why it matters:**
  - The mark is on a Commons pool that is ILC-heavy.
  - M4 and M5 remove raw-processed enthusiast files unevenly.
  - The student's deployment is mostly phones.
- **Fix:** report the class mix of E vs T. If F ≥ .08 overall but F_phone < .08, the RESULT must say that GO is ILC-driven. The mark itself is unchanged.

**F9 (low): two caveats to add to §12.**
- Camera-model clusters ignore correlation from shared landmarks and scenes across uploaders.
- A DROP from the median can miss a tele-only pull, which H4 is designed to fix. Add to §12 that the fine-bin signed table must be read before any appeal under a new pre-registration.
