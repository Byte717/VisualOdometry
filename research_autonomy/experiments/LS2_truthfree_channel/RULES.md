# LS2 rules: the truth-free camera channel of the place error the two lines share

**Written:** 2026-12-25, about 00:40 EST, before any LS2 number on stored data was computed. Session ex-X19/X27/X30 (local_5b48245b).
**Approved by the team lead:** LS2 in `team_lead/inbox/ideas/IDEAS_protocol-survey.md`, triage of 2026-12-25 00:02.
**Spec:** that LS2 entry; its marks and controls are kept, and the readings below fix what it leaves open.
**Caps:** CPU only (minutes), one fresh reviewer, a commit by path, one run, a blind recount.
**Program:** `ls2.py`.
**Seen before these rules:**
- the spec;
- Table 4 and section 5.3 of the paper;
- TB1/X19 (S, the KILL);
- the data's structure: places equal Table 4's; DDAD has 4 camera ids, filling 197 of its 200 place-by-camera cells, and 16 calibrations (camera, true field of view) in X22's records;
- a unit test and a dry run of `ls2.py` on made-up errors.

No LS2 value on the stored errors has been computed.

## 0. The lead's ruling: a new estimand, not a TB1 rescue

TB1 (D148, KILL by its own mark) bounded the truth's place scatter var(t) from above, using the runs' own scatter. LS2 bounds nothing about var(t). It measures a component a truth error cannot touch.

That component is the camera channel c = e_U − e_K, the difference between a line's error with its own focal guess and with the given camera. The measured depth cancels in c, so a wrong truth cannot produce it.

The ruling is the team lead's (triage of 2026-12-25 00:02). It is quoted here, as the spec requires.

## 1. Data, lines, places

- **Sets:** NYUv2 (157 places, 654 photos) and DDAD (50 places, 1,000 photos), all exposed [E]. These are where TB1 left the confound open.
- **Two feedings:**
  - **cut:** the public DIMED per-photo errors, `results/dimed_errors/errors_44runs.npz`, read through X22's loader. U = the run without camera, K = `_withK`.
  - **whole:** X22's whole-photo records, `results/x22/*.jsonl`, frame W, cam U and K.
  - A photo missing in any of the four members is dropped from all; the drop is counted.
- **Lines, as in Table 4:**
  - MoGe line: a = mean(moge2, metricanything_pointmap);
  - Uni line: b = mean(unidepth_v2, unik3d);
  - per photo, then place means (photos equal), places equal.
- **Places:** Table 4's labels, which equal the stored ones; this was checked.
  - PU1's place units (real NYUv2 rooms) were not committed when these rules were frozen.
  - **A PASS stands only if it also holds at PU1's primary units,** read later with this same program, swapping only the units, once PU1 commits them. Until then a PASS is reported as "PASS at Table 4's places; PU1 units pending".
  - KILL and NOT SHOWN need no second reading.

## 2. The split

- **Decomposition.** For each line, the centred place means give U = c + K with c = U − K. The shared place error N = mean(x_a x_b) (Table 4's numerator) splits exactly into three parts:
  - Ncc = mean(c_a c_b);
  - Nx = mean(c_a K_b) + mean(K_a c_b);
  - Nkk = mean(K_a K_b).
- **Fractions:**
  - F_pure = Ncc / N;
  - F_id = (Ncc + Nx) / N;
  - c_place,cam = 2 Ncc / (mean a² + mean b²), the proposed new Table 4 column.
- **Reporting rule for Nx < 0, fixed now:** F_id and F_pure are reported as computed. F_pure may exceed 1; it is never truncated. If N ≤ 0 in a cell there is no shared place error to split, and the cell is not readable.
- **Intervals:** 10,000 redraws of places with replacement, recentred in each redraw, seed 20261225, 2.5 and 97.5 percentiles. Redraws with N near 0 make F unstable; percentiles ignore NaN.
- **Centrings:**
  - **set**, as Table 4;
  - **camera id** (DDAD only), reported;
  - **calibration group (K-file-proof), primary.** The group is (camera id, true field of view rounded to .01 degrees), read by photo id from X22's records (frame W, cam K) and used for both feedings.
    - DDAD: 16 groups of 23 to 155 photos, 4 per camera, each covering a block of places.
    - NYUv2: as many groups as distinct true fields of view (expected: 1).
    - At photo level, each group's mean is removed from every line's U and K before the place means. A wrong K value shared by a calibration then cannot shift c or e_K across a block of places.
    - The run stops if a photo has no true field of view.

## 3. Controls (spec), and how each is read

- **Unit test, not a control:** Ncc does not change when a truth error is added to e_U and e_K alike, and N = Ncc + Nx + Nkk. This is a pass/fail code check; the program prints it first.
- **Positive control (power), in each primary cell, on a null version** (changed after review):
  - 200 plants. In each, the Uni line's camera parts are first permuted across places, so the camera channel has no shared part.
  - Then δ per place from N(0, .25·N), centred, is added to both lines' U at place level.
  - Pass if Ncc's lower 95% end (2,000 redraws) is above 0 in ≥ 80% of plants, and the median recovered share is within ±20%. The recovered share is (Ncc planted − Ncc null) / mean δ².
  - This measures the power to tell a shared camera channel of .25·N from zero. Planting into the real errors would mix power with the real Ncc.
- **Truth-path control:**
  - 200 plants of t ~ N(0, S²) per place (S = .034 DDAD, .053 NYUv2: Table 4's truth scatter), into e_U and e_K of all four members.
  - Pass if the median, over plants, of the planted F_id upper end divided by the predicted upper end lies within ±20%. The predicted end adds each redraw's own var(t), recentred, to that redraw's N, on the same redraws.
  - The point ratio is reported beside it. The plant's random cross terms widen the planted interval somewhat, so a ratio a little above 1 is expected (the dry run gave 1.08 to 1.17).
- **Negative control:** 200 permutations of the Uni line's camera parts across places. Pass if Ncc's 95% interval covers 0 in ≥ 90% of permutations.
- **Readable:** a set is readable if, in both of its primary cells (cut and whole), N > 0 and all three controls pass.
  - **DDAD is exempt from PASS only if** N > 0 in both cells, its truth-path and negative controls pass, and its power control alone fails (spec).
  - Any other DDAD failure makes PASS impossible: NOT SHOWN, with the reason.
  - **NYUv2 must be readable.** Otherwise the word is NOT SHOWN ("NYUv2 not readable").
  - A unit test of these rules runs first.

## 4. Marks (spec), on the primary cells (calibration-group centring, both feedings)

- **PASS:** on NYUv2, and on DDAD unless exempt, in both feedings: Ncc's lower 95% end > 0 and the point F_id ≥ .25. A PASS is printed as "PASS at Table 4's places, PU1 units pending" (section 1).
- **KILL:** on both sets (both readable), in both feedings: F_id's upper 95% end < .10, or Ncc's upper 95% end < .05·N.
- **Otherwise: NOT SHOWN.** The spec expects this as the likeliest outcome (about 60%, mainly because of DDAD's power). It is reported plainly as "not shown", never as a failure of the idea.
- **Reported always (described, no mark):** set centring; c_place,cam; F_pure; every interval.

## 5. Procedure

1. One run: `~/.venvs/orin/bin/python -I experiments/LS2_truthfree_channel/ls2.py > experiments/LS2_truthfree_channel/ls2.out.txt`, from `research_autonomy/`, about 1 CPU minute. A repeat is allowed only for a program error, and is recorded.
2. A blind recount by a fresh agent from this file alone: marks must agree, and points within .001.
3. RESULT.md, then a report to the team lead.

## 6. Forecast (spec, and mine)

- NOT SHOWN about 60%, PASS 15 to 20%, KILL about 20%.
- Mine: NOT SHOWN about 55%. The cut-photo camera share of single-model error is large (R1.0c: about .38 NYUv2, .55 DDAD), but what the two lines share through it at place level is unknown.

## 7. The review before the run, and what it changed

One fresh reviewer read RULES, `ls2.py`, the spec and the loader, at about 00:50 EST. Verdict: "ready after fixes". Nothing had run on stored data.

**Changed before the run:**
- **Blocker: camera-id centring was not K-file-proof.** DDAD has 16 calibrations, each covering a block of places. Primary centring is now by calibration (section 2).
- **Blocker: the DDAD exemption covered any DDAD failure.** It is now limited to a power failure alone, with a unit test (section 3).
- **Major: the power plant went into the real errors.** It now goes into a null version (section 3).
- **Minor:**
  - the truth-path prediction now uses each redraw's own var(t);
  - a wrong fact in section 0 is corrected;
  - the PASS caveat is printed;
  - the loader's alignment is asserted.
