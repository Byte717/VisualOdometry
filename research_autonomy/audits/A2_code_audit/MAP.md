# MAP: which script produces which printed number of paper draft 10 (frozen 2026-12-24 ~23:55 EST)

Made by 8 mapping agents, one for each range of paper lines (workflow wf_1051cf05-aa1). They resolved 699 map rows, covering every printed number in `reports/PAPER_DRAFT.md` lines 1 to 667, each back to its source tag, file and key, then the producing script. They also checked the transcription. The full rows are in `map/p01.md` (abstract to section 3) through `map/p08.md` (S8). The raw output of the workflow is in `data/map_workflow.json`. All 106 transcription notes and 42 unresolved items are in `data/map_mismatches.md`.

## Main findings of the map
- **No printed value differs from its source at the printed precision, with one exception.** NYUv2, cut, U, the constant: the paper prints −8.2 [−15.4, −1.1], but its cited row N620 holds [−15.4, −1.2]. The paper's value matches CLAIM2_RULING.md, which uses 2,000 draws. The verdict ("hurts") is the same either way. Almost all of the other 106 notes are citation gaps: right values whose comment names no source, or names a row that does not hold them. They are listed in `data/map_mismatches.md` for the main lead. None changes a number.
- **Verdict-bearing counts that check_numbers.py cannot see.** "5 of 18" (abstract, 1, 5.5, 7) and the seven-of-ten and four counts with K (5.3) have no NUMBERS row of their own. The cited rows (N393, N461) hold the six-set or single-set value. The counts are right as printed today, but a change would go unnoticed.
- **Table 5 columns 1, 2 and 4 rest on scripts outside the repository.** So do the abstract's 7.9% [5.4, 10.7] and −15.3% [−19.7, −11.7], 8.8% [−6.0, 21.0], .234 to .479, and the NYUv2 and ETH3D values with U.
  - They come from `CLAIM2_RULING.md`, which was made by `recount.py` and the `judge_x7/*.py` scripts in another session's temporary scratchpad (`/private/tmp/claude-501/s/926784174036/scratchpad/`).
  - A2 copied the scripts (not their data) into `preserved/` with sha256 sums (`preserved/PROVENANCE.txt`).
  - Rerun on the stored DIMED errors with only the paths changed, `recount.py` gives an `out0.txt` byte-identical to the one stored. So the numbers reproduce, but only from a copy that A2 made. The main lead should move these scripts into `code/`.
  - The Table 3 line scripts (`lines_A/`) were in the same scratchpad; their code is preserved too.
- **Other provenance that cannot be rebuilt on this Mac:** gate1.json, block_d.json, the gate2 JSONs, X16 cutouts and X17 points need cluster folders. `odds_exposed_errors.json.gz`, the input of the truth-scatter column of Table 4, has no writer script in the repo. N443 needs adviser pickles that are kept outside the repo. Several SPEC and RESULT tables were copied by hand from JSON files.
- **Hard-coded paths.**
  - `code/paper_numbers*.py` and `code/driver_x8/x8_recount.py` default to a DIMED folder in another session's scratchpad that no longer exists. They run when the folder from `dimed_store.py unpack` is passed as an argument.
  - `lines/D/final.py` and `code/driver_x5/x7_k46.py` put that scratchpad on `sys.path`.
  - `python -I` drops the script's own folder from `sys.path`, so `paper_numbers_2.py`, `paper_numbers_3.py` and `e28_without_diode_2.py` fail on import unless they are wrapped (see README.md).

## Producing scripts, by count of printed numbers fed
The counts are summed over the map parts. A number used in several places is counted once in each part. Verdict-bearing means a number that decides shown or not shown, pass or fail, a sign, or a count.

| Producing script | Printed numbers fed | Verdict-bearing | Map parts |
|---|---:|---:|---|
| `experiments/X14_old_truth/table.py` | 133 | 110 | p01, p03, p05, p07 |
| `code/x22/judge.py main(), table(), controls(), side(), value() -> experiments/X22_table5_uncut/judge.out.txt` | 79 | 70 | p08 |
| `code/paper_numbers_3.py faults()` | 72 | 15 | p02, p07 |
| `code/paper_numbers.py main() part 1` | 61 | 28 | p03 |
| `code/x16/same_photos.py main() -> experiments/X16_benchmark_cutouts/same_photos.out.txt` | 47 | 31 | p08 |
| `records / by hand` | 46 | 4 | p07 |
| `code/x12/last_checks.py part_a / part_b / part_c` | 45 | 41 | p07 |
| `none: reading of other authors` | 43 | 0 | p01 |
| `code/paper_numbers_3.py truth()` | 40 | 25 | p03, p05 |
| `experiments/R2/gates.py gate1 table()` | 38 | 17 | p02 |
| `recount.py in /private/tmp/claude-501/s/926784174036/scratchpad/recount_x7/` | 33 | 25 | p04 |
| `code/c1_score.py` | 31 | 26 | p01, p06 |
| `experiments/X14_old_truth/size.py` | 31 | 14 | p07 |
| `code/x12/e28_without_diode.py main() parts 1-2` | 30 | 25 | p04 |
| `none: hand-kept records` | 29 | 8 | p01, p05 |
| `code/x17/judge.py judge() via main() -> experiments/X17_feeding_steps/judge.out.txt` | 27 | 15 | p08 |
| `code/x16/cutouts.py main() -> line(), geometry view()` | 26 | 0 | p08 |
| `code/b_score.py stage1` | 24 | 22 | p05 |
| `code/x17/after.py main() -> experiments/X17_feeding_steps/after.out.txt` | 24 | 1 | p08 |
| `code/paper_numbers.py` | 23 | 8 | p01 |
| `code/x22/judge.py main()` | 21 | 14 | p04 |
| `experiments/X14_old_truth/count.py` | 19 | 14 | p07 |
| `code/x22/after.py main() -> experiments/X22_table5_uncut/after.out.txt` | 19 | 7 | p08 |
| `code/paper_numbers_2.py` | 18 | 12 | p01 |
| `code/x12/e28_without_diode.py` | 18 | 16 | p01, p06 |
| `code/paper_numbers_2.py parts A8, A18, A19, B4, B5, B5b, B11` | 15 | 15 | p04 |
| `code/x22/shared.py main(), share() -> experiments/X22_table5_uncut/shared.out.txt` | 14 | 10 | p08 |
| `code/x22/judge.py` | 13 | 10 | p01, p05 |
| `code/paper_numbers_2.py A17` | 13 | 12 | p03 |
| `code/x22/after.py main()` | 13 | 9 | p04 |
| `code/x16/beside_constant.py main()` | 13 | 9 | p08 |
| `code/paper_numbers.py main part 2` | 12 | 11 | p02 |
| `code/c1_score.py main()->score(), show()` | 12 | 8 | p04 |
| `experiments/X15_benchmark_check/lens.py run` | 12 | 3 | p07 |
| `experiments/R2/gates.py` | 11 | 7 | p01, p05 |
| `code/paper_numbers_2.py B9` | 11 | 5 | p03 |
| `code/paper_numbers_2.py B7` | 10 | 8 | p02 |
| `by hand` | 10 | 2 | p03, p08 |
| `by hand / literature / records` | 10 | 0 | p04 |
| `code/x16/hammer_lens.py main(), pair(), load() -> lens_eth3d.out.txt, lens_hammer.out.txt` | 10 | 5 | p08 |
| `code/x22/after.py` | 9 | 7 | p01, p05 |
| `experiments/R1/r10_dimed.py main` | 9 | 3 | p02 |
| `code/x12/e28_without_diode.py main parts 1-3` | 9 | 8 | p05 |
| `code/x12/e28_without_diode.py and e28_without_diode_2.py` | 9 | 9 | p07 |
| `code/x16/cutouts.py` | 8 | 0 | p01, p04 |
| `code/x12/diode_width.py` | 8 | 4 | p01, p05, p07 |
| `code/driver_x8/x8_recount.py part 1` | 8 | 8 | p02 |
| `none: literature readings in context/online/ANSWERS.md` | 8 | 0 | p03 |
| `code/x12/e28_without_diode_2.py parts 1-3` | 8 | 8 | p04 |
| `reports/c1_sets.py` | 8 | 8 | p06 |
| `code/x22/shared_after.py main() -> experiments/X22_table5_uncut/shared_after.out.txt` | 8 | 8 | p08 |
| `PROTOCOL.md` | 7 | 5 | p02 |
| `experiments/X6_claim1/lines/D/final.py main('U_corr') + lines/D/tables.py` | 7 | 1 | p03 |
| `reasonedIdeas/other_directions_checks/power_audit/classify.py` | 7 | 7 | p05 |
| `unresolved: reviewer's settings measurement` | 7 | 0 | p05 |
| `UNRESOLVED: X11 RESULT.md table` | 7 | 3 | p07 |
| `experiments/R2/g1_side.py main` | 6 | 0 | p02 |
| `reports/c1_sets.py data()` | 6 | 1 | p04 |
| `code/paper_numbers_2.py part A18` | 6 | 6 | p06 |
| `experiments/X6_claim1/lines/D/final.py` | 6 | 3 | p06 |
| `experiments/R4_final/power.py` | 6 | 0 | p07 |
| `code/x16/tumref_two_ways.py main() -> tumref_two_ways.out.txt` | 6 | 0 | p08 |
| `experiments/X15_benchmark_check/lens.py` | 5 | 0 | p01, p05 |
| `experiments/R2/g1_post.py` | 5 | 5 | p01, p05, p06 |
| `none: definition or worked arithmetic` | 5 | 0 | p01 |
| `experiments/R4_final/PROTOCOL.md text` | 5 | 2 | p06 |
| `experiments/X14_old_truth/SPEC.md section 8` | 5 | 0 | p07 |
| `record text` | 5 | 0 | p08 |
| `code/x12/e28_without_diode_2.py` | 4 | 1 | p01 |
| `code/x22/shared.py` | 4 | 4 | p01, p05 |
| `experiments/X6_claim1/repair_trial/judge_checks/chance.py` | 4 | 4 | p01, p02 |
| `code/x16/cutouts.py line()/view()` | 4 | 0 | p02 |
| `code/x16/tumref_two_ways.py main` | 4 | 0 | p02 |
| `code/x22/shared.py main()` | 4 | 2 | p03 |
| `code/paper_numbers.py main() part 2` | 4 | 4 | p04 |
| `code/x12/ray_axis_made_up.py` | 4 | 0 | p05, p07 |
| `code/x8_floor.py` | 4 | 3 | p06 |
| `experiments/R2/gates.py gate2` | 4 | 3 | p06 |
| `code/driver_x5/x7_k46.py` | 4 | 0 | p06 |
| `experiments/R2/parity.py main() -> experiments/R2/parity.json` | 4 | 1 | p08 |
| `code/paper_numbers_3.py` | 3 | 1 | p01 |
| `code/x12/e28_without_diode.py main part 2` | 3 | 3 | p02 |
| `experiments/R2/g1_post.py main` | 3 | 3 | p02 |
| `code/paper_numbers_3.py lists()` | 3 | 0 | p02 |
| `code/paper_numbers_3.py drives()` | 3 | 3 | p02 |
| `fault_hunt/readers.json reader notes` | 3 | 1 | p02 |
| `code/paper_numbers_2.py B6` | 3 | 3 | p03 |
| `experiments/X14_old_truth/SPEC.md` | 3 | 1 | p03 |
| `code/x12/last_checks.py part_b, part_c` | 3 | 2 | p04 |
| `code/x4_constant.py score` | 3 | 0 | p04 |
| `code/paper_numbers.py main part 1` | 3 | 3 | p05 |
| `code/x12/last_checks.py part_b` | 3 | 3 | p06 |
| `code/c1_audit.py` | 3 | 3 | p06 |
| `code/x16/shared_error.py main() -> shared_error.out.txt` | 3 | 3 | p08 |
| `/private/tmp/claude-501/s/926784174036/scratchpad/recount_x7/recount.py` | 2 | 2 | p01 |
| `experiments/X6_claim1/lines/D/extras.py main('pairs')` | 2 | 0 | p03 |
| `unresolved: CLAIM2_RULING.md scripts` | 2 | 2 | p05 |
| `code/x1_swap.py` | 2 | 2 | p05 |
| `experiments/R3_explore/relief/check.py` | 2 | 0 | p05 |
| `experiments/R3_explore/lib.py` | 2 | 0 | p05 |
| `experiments/R2/a_dimed.py` | 2 | 2 | p06 |
| `code/x22/after.py part 2` | 2 | 2 | p06 |
| `code/c1_overlap.py` | 2 | 0 | p06 |
| `UNRESOLVED: judge's temporary scripts behind CLAIM2_RULING.md Table 1` | 2 | 2 | p06 |
| `code/x12/last_checks.py` | 1 | 1 | p01 |
| `code/x22/shared_after.py` | 1 | 1 | p01 |
| `code/x16/same_photos.py` | 1 | 0 | p01 |
| `experiments/R1/r10c_camera_size.py main` | 1 | 0 | p02 |
| `code/paper_numbers_2.py B12` | 1 | 0 | p03 |
| `code/x12/e28_without_diode.py main()` | 1 | 1 | p03 |
| `code/x17/judge.py judge()` | 1 | 0 | p04 |
| `experiments/R2/g1_side.py` | 1 | 1 | p05 |
| `experiments/R2/block_d.py` | 1 | 1 | p05 |
| `code/c1_score.py score()` | 1 | 1 | p05 |
| `experiments/R4_final/A_lens/analyse.py` | 1 | 1 | p05 |
| `code/x12/stage_a_a.py run` | 1 | 1 | p05 |
| `code/x12/e28_without_diode_2.py part 1` | 1 | 1 | p05 |
| `code/x12/last_checks.py part_a` | 1 | 1 | p05 |
| `code/paper_numbers_2.py part B5` | 1 | 1 | p05 |
| `experiments/X6_claim1/lines/D/extras.py leave` | 1 | 1 | p06 |
| `experiments/X6_claim1/lines/C/nums2.py` | 1 | 1 | p06 |
| `experiments/R1/r10c_camera_size.py` | 1 | 1 | p06 |
| `UNRESOLVED: K50 reviewer coverage simulation` | 1 | 0 | p06 |
| `experiments/X14_old_truth/table.py -> X14_old_truth/result/table.txt` | 1 | 0 | p08 |
| `code/x12/last_checks.py part_b()` | 0 | 1 | p02 |
| `code/x12/e28_without_diode_2.py main` | 0 | 1 | p02 |
