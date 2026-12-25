# A1 replication, group G14a_records: notes

Replicator for the 95 rows of `G14a_records` (paper draft 10, sha256 bd938390...). Result: `recomputed.json` (85 computed, 10 cannot). Scripts here: `records.py`, `table7.py`, `gate2.py`, `lens.py`, `pa1_classes.py`, `x11_runs.py`, `assemble.py`; their outputs `*_out.json`. Raw files copied read-only from iLab are in `raw/`; their checksums were compared with iLab and, where the repository holds a hash, with that hash. Every Python call used `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I`, CPU only, each run under 10 s.

## N1. Readings fixed before comparing
Every reading below was chosen from the paper text and the pre-run plans before I looked at how close a value came to the printed one. No reading was changed afterwards. Alternatives are listed per row in `recomputed.json`.

## N2. Counts of ideas and tests (section 1, Table 6, S5)
- **First round, written (51):** 33 ids in `experiments/R3_explore/ideas_agents.json` plus 18 numbered ideas (`### N.`) in `context/driver/R3_ideas_driver.md`. The R3 README states the same split.
- **First round, tested (33):** the ideas named in the per-test records `R3_explore/*/result.json`: 26 ideas in 15 CPU tests, 6 in `gpu-sweep`, and 1 in `normal-head`. All 33 are among the 51 written ids.
- **Outcome classes (26 / 5 / 1 / 1):** the tester's verdict from `result.json`, replaced by the second agent's final verdict in that test's `CHECK*.md` where the two differ:
  - driver-5: killed
  - architecture-3: test-invalid
  - distillation-1 and weak-supervision-1: inconclusive
  - driver-6: inconclusive
  - distillation-2: "survived, as a ceiling only"

  *Ambiguity:* with the testers' own verdicts the classes are 27 / 3 / 0 / 3. The primary reading uses the checked verdicts, because the R3 README requires a second-agent check of every test.
- **Later search, tests (23):** the ledger rows whose id starts with X. The other X test folders (K10a, K10c, K10d, K11b, K13c, K16, K26, K38, K39) hold only a pre-run `AMENDMENT_1.md`, so they were never started. K46 was closed on paper by a ruling.
  - Classes by ledger status: killed/KILL = rejected (5); `stopped` = stopped at its gate (1); `not shown`, `between`, `OPEN` = not shown (3); `number only` (1); `not valid`, `not read` = not valid or not readable (3); passed, part passed, PASS or shown = met at least one mark (5); `described` (3); `STOPPED, NOT FINISHED` (2).
  - *Ambiguity:* placing `between` (X1.K5) and `OPEN` (X3.K24 part 0) under "not shown" is my reading.
  - Not registered: only X7.CAMERA (`registered: false`).
  - "Missed most of their others": X3.K23 and X4.K1b. "Only explain or open a further test": all five, a judgement from the ledger findings.
- **Later search, ideas (76):** distinct ids X1.1-X1.17, X2.1-X2.17, X3.1-X3.20, X4.1-X4.4, X5.1-X5.5, X6.1-6.2, X7.1, X8.1-8.2 and X9.1-9.2, contiguous in each file (70). Add the 6 proposals listed under "The judge's verdicts" in `X10_fresh_ideas.md`. The running totals in the batch files agree (63, 66, 68, 70).
- **16 further ideas:** in `X12_reasoned_ideas/IDEAS.md`, 2 are listed under "Kept" and 14 in the table "Rejected, one reason each". IDEAS.md is the stage-C write-up and the only record of these ideas.
- **Five fixes:** X12 `SPEC.md` 2.4 (pre-run) defines Fix A(s) for s = .25, .5, .75, 1, plus Fix B. I did not recompute the claim that all five made MoGe-2 less steady.
- **S5 two tries:** the paper numbers them (1) and (2). Try (1) is backed by the X11 rows (N6).

## N3. Table 7 and the first versions (L335-L341, L318.w1, L343.w1)
- **Per-photo source records:** `results/r4_B/{b1,b2,b2_qwen,b3}_stage1.jsonl`, with md5 equal to the iLab copies. The first version of B1 is iLab `results/r4/B/b1_variants/first.jsonl`. The first version of B3 is in the fields `c_v1` and `covered_v1` of `b3_stage1.jsonl` (PROTOCOL Amendment 3).
- **Ensemble error per photo:** `e_ens` from iLab `data/r4/B/truth/truth.jsonl`.
- **Photo set:** the 100 photos with `stage1 = true` in `data/r4/B/full/index.jsonl`, 10 from each of the ten Table 4 sets.
- **Rule** (R4_final/PROTOCOL.md, Amendment 1):
  - source error = e_ens + c
  - on covered photos, spread = sd(source error) / sd(e_ens), each around its own mean
  - correlation = Pearson r
  - photos count equally
  - coverage = covered / 100
- **Ambiguity:** the paper defines neither statistic. Alternatives in the JSON: sd of e_ens over all 100 photos; families equal; for B2, the error at the photo centre.
- **The `score/*.json` files are aggregates.** I opened them for structure only and did not use their values.

## N4. Many views and one shared size (L313, L314)
- **Records:** iLab `results/g2/{eth3d,arkv,av2}/labels.jsonl`, one row per frame and arm.
- **Arms** (R2/PROTOCOL.md, Amendment 1):
  - L1 = frozen four-model ensemble per photo
  - L2 = one consensus size per scene ("sharing one size")
  - L3 = L2 with the members run at the scene's SfM focal ("labels from many views")
  - Uncovered frames carry the L1 value; I checked this.
- **Gain:** |e| is averaged over the frames of a scene, then scenes count equally; gain = 100(1 − M_new/M_ref).
- **Interval:** whole scenes redrawn with replacement, with the same draw for both arms, percentile method, 10 seeds × B = 1000.
- **ETH3D:** primary reading is one set of 10 places. The paper calls only Table 4's intervals exact, so the primary interval is the bootstrap. Alternatives in the JSON: exact enumeration over all 10^10 draws (the five percentile definitions coincide), and indoor/outdoor as two strata.
- **Place counts:** ETH3D has 10 scenes (= Table 4); ARKitScenes video has 20 visits; Argoverse 2 has 20 logs.
- **L313.w1:** both ETH3D halves reach 15% for L3 over L1 (30.8% and 46.6%). With L2 as the baseline, only the outdoor half does.

## N5. The 43-test review behind D151 (PA1)
- **Files used:** `reasonedIdeas/other_directions_checks/power_audit/units.csv` (128 failed conditions in 43 units) and `units.json` (the unit list).
- **Files not opened:** `RESULT.md`, `recount.json`, `classify.py` and `classify_out.txt`.
- **Method:** I recomputed the classes from the bar, failing side and interval columns by the pre-run RULES.md. A condition is informative if its whole interval lies strictly on the failing side of the bar. A unit is informative if any of its conditions is. I did not use the file's own class columns.
- **Counts:** 31 informative, 8 borderline, 4 unreadable; 17 of the 31 carry the cited proxy flag.
- **Ambiguities:**
  - The bars and intervals are the auditing agent's extraction; I did not re-extract them from the 43 tests' own files.
  - If an interval end equal to the bar counts as failing, the counts become 32 and 18.

## N6. X11 grouped training (S5)
- **Records:** iLab `results/x11/stage2/{ordinary,target,tune,edges}.1.jsonl`, whose sha256 equals `stage2_results/ROWS.sha256`.
- **Run counts by arm:** OR 50, CP 46, R1 50, LY 50 (146 grouped runs); LS 49 is local SGD and not a grouped arm.
- **Target (SPEC 9.2):** T_A = mean over seeds 1 to 4 of the best dev-A accuracy of the OR setting with the highest mean, minus .3 points. That setting is batch 128, rate 2.5e-4, τ 300, giving T_A = .90825.
- **"Held":** dev-A ≥ T_A at two scorings in a row (SPEC 3), with any of the three averaging times.
- **Result:** OR 14 of 50; grouped runs 0 of 146.
- **Ambiguity:** a single crossing instead of two scorings in a row gives 21 of 50 and 1 of 146.

## N7. Narrow lens (L317)
- **Records:** iLab `results/r4/lens/<model>.jsonl` and `lens_repair/unidepth_v2_DIODE.jsonl`. The repaired rows are primary.
- **Rule** (A_lens/PLAN.md, pre-run): a model counts only if crop effect ≥ .10 with its interval above 0, crop above masked with interval above 0, and lens slope ≥ .10 with interval above 0.
- **Averages:** images within a scene, scenes within a set, sets equally. HAMMER is grouped into 7 physical scenes; DDAD, NYUv2 and iBims-1 count one site per image.
- **Crop effects:** .020 to .075, so no model passes. The count is 0 with all sets and 0 without DIODE.
- **Ambiguity:** the plan does not give the weighting for the lens-slope regression. It does not change the count.

## N8. Locked ETH3D photos (L359.1, L505.2)
- **Source:** iLab `data/moge_eval/ETH3D/.index.txt` lists 454 photos in 13 scenes. I only counted names; no photo was opened.
- **Locked scenes:** delivery_area 44 + pipes 14 + terrace 23 = 81. The scenes are named in `research_reset/manifests/LOCKED_PARTITION_DISCLOSURE.md` and R2/PROTOCOL.md.
- **Cross-check:** `results/dimed_errors/errors_44runs.npz` holds exactly the other 373.

## Cannot (10 rows)
- **L323.2-L323.4 (half-cell shift) and L323.w2 (offset):** the faulty reading exists only in `experiments/R3_explore/lib.py`, which is code and forbidden. No per-image pack-read errors are stored, and no pack file was found locally or on iLab. The only statement is a narrative note in `R3_explore/relief/CHECK.md`, problem 2.
- **L323.w1 (training lists):** the lists are in the makers' papers (no internet). The project's own record is `research_autonomy/code/train_overlap.md`, which is forbidden.
- **L327.2-L327.3 (279 and 147 looks):** the per-look log is `experiments/R3_explore/judge_log.jsonl`. Its name contains "judge", which the blindness rules forbid.
- **L359.w1-L359.w3:** these are event counts recorded only in DECISIONS.md (D47, D104, D111) and NUMBERS.md, which are forbidden. No raw event log exists.

## Place counts against Table 4
These match Table 4 where the units are the same:
- ETH3D: 10
- HAMMER: 7 (lens test)
- KITTI: 28 (lens test)
- Table 7: the ten sets of Table 4

The lens plan uses its own units: DIODE has 6 scenes there (Table 4 counts 20 scans), and DDAD and NYUv2 count one site per photo there (Table 4: 50 and 157).

## Blindness log
I did not open NUMBERS.md, code/, `*.out.txt`, any repository `.py` file, or any file named RESULT, RULING, judge, verdict, SUMMARY, summary, recount, numbers or audit. Two exceptions, both allowed by the task:
- I used the per-unit records `units.csv` and `units.json` inside the PA1 folder `power_audit/`, which the task hint pointed to.
- I opened the lower-case per-test `result.json` files of R3.

Some name-only searches (`grep -l`) listed forbidden files such as NUMBERS.md and DECISIONS.md by name; their contents were not displayed.

Seen before computing:
- the ledger's aggregate values for B1-B3 and C1
- the shift in relief/CHECK.md
- the counts written in IDEAS.md and in the X idea files

The aggregate gate2 and score JSON files were read for their structure only.

## Files read
See `files_read` in `recomputed.json`.
