# G13_test_not_run__b: notes of the blind replicator

41 rows, 31 computed, 10 cannot. The values are in `recomputed.json`. Paths below are relative to `research_autonomy/` unless they are absolute.

## Method per row family

**The trial scenes (L16.16, L16.17, L20.w1, L42.w1, L182.1, L182.2, L508.w1, L508.w2, L508.w4).** Source: `experiments/X6_claim1/fault_hunt/readers.json`, which holds 9 drawings and two readers.
- The 9 drawings come from 4 scenes: 1 Wanderland walk and 3 truck scenes. These are the same scenes as in `groups/truck_dropped.txt` and `groups/wanderland_seen.txt`.
- Both readers call the same 7 drawings wrong, so they agree on all 9.
- Those 7 come from 3 scenes: the walk, 0044384a and 30b0fa9f.

**Plan counts (L133.1, L133.2, L508.w6, L508.w7).** Script `wander_groups.py`, run on `groups/wanderland_times335.json`.
- It rebuilds the 60-minute groups from the raw photo times. A gap of more than 3600 s after the latest last photo starts a new group.
- The 166 planned scenes fall into 104 groups. The stored labels give the same partition. With all 169 scenes before the three removals there would be 106 groups.

Script `truck_places.py`, run on `groups/truck_scored.json`:
- 75 places are not on motorways. No two are closer than 1000.5 m, and they fall into 55 cells of 5 km.
- The 3 dropped truck scenes are not in the list.

Walking scenes that left the list: times335 marks 169 scenes as planned and scored166 keeps 166, so 3 left.

**ETH3D photos (L505.1).** The index of the MoGe benchmark on iLab has 454 lines in 13 scene folders. I counted the lines only. The local per-photo file has 373 rows, which leaves 81 for the locked scenes.

**13 seconds (L513.1).** Both times are commit times in the git history of `experiments/R2/PROTOCOL.md`:
- Commit 1955010 at 23:45:56 adds the rule for unclear cases.
- Commit ee973a9 at 23:46:09 restores the directive's rule.

**30 of 391 (L513.2, L513.3).** Source: `results/g2/ark_sparse_unusable/sfm/info.json` on iLab, the raw structure-from-motion output. It covers 20 visits with 391 frames, of which 30 were registered.

**Nine reasons (L510.w1).** Source: `reports/PAPER_ENDINGS.md`, which was written before the run. In section 2, the slot WHY of ending E lists 9 causes, and section 9 says "the nine causes above".

**Leave-one-out (L512.w1).** Script `loo_avg5_truecam.py`, output `loo_avg5_truecam.json`.
- Data: `results/dimed_errors/errors_44runs.npz`, true-camera runs of MoGe-2, FoundationGeo, Depth Pro 2 L (`depthpro2`; the `_h` run is the largest), UniDepthV2-L and UniK3D-L.
- The plain average is the mean of the five per-photo e. Photos count equally within a set, and sets count equally.
- Places are redrawn within each set. Photos of NYUv2, DDAD and iBims-1 count as their own places. 10 seeds, B = 1000.
- All seven sets: 10.01 [.64, 17.29].
- Benchmarks other than DIODE whose omission puts the seed-mean lower end at or below 0: ETH3D (−.98), iBims-1 (−3.47) and DDAD (−1.81). Count 3.
- Without NYUv2 the lower end is .21 (sd .51), so single seeds count between 2 and 4.

**S7 "fits" (L512.w3).** Script `s7_fits.py`.
- Data: the raw answers in `experiments/X14_old_truth/answers/` (a* = reader 1, b* = reader 2), the key `result/key.json`, and the common move in `result/shift.json`.
- The rule comes from paper S7 and SPEC sections 5 and 6.
- The direction code (90/270) is read with image axes. The readers' sides match 63 of 84 planted readings under these axes and 0 of 84 under the other axes.
- Sets that fit: NYUv2, iBims-1 and DIODE. Count 3.

## The odds (L509.*)

Script `odds_sim.py`, with `odds_sim_r5.py` for R5. `odds_aggregate.py` writes `odds_summary.json`.

The place labels of `odds_exposed_errors.json.gz` give the place counts of Table 4 on all ten sets.

**Primary reading R1.** I fixed it in the docstring before running:
- The on-foot sets stand in for Wanderland: NYUv2, ETH3D, iBims-1, DIODE, HAMMER, ZEDD and FIORD (FIORD because the comment says "FIORD on foot"). Their places are pooled, and each trial draws 104 of them.
- The vehicle sets stand in for TruckScenes: KITTI, DDAD and RELLIS-3D. Each trial draws 75 of their places.
- The plan's rule is applied with 2000 redraws and τ_total = τ_place = the bound.
- Pass: the lower bounds of M1, M2 and all three versions of M3 are each at least .15.
- Refuted: the upper bound of c_place or of c, without correction, is below .25. Refuted beats pass.
- 10 seeds × 300 trials.

| Reading | P(hold on both), .020 | P(hold on both), .025 | P(refuted on at least one), both bounds |
|---|---|---|---|
| R1 (primary) | 0 | 0 | .991 |
| R2: each set alone, kind-matched, 104/75 places | 0 | 0 | .703 |
| R3: each set alone, kind-matched, own number of places | 0 | 0 | .700 |
| R4: all ten sets pooled, no kind split | .363 | .307 | .001 |
| R5: each set alone, no kind split (added after R1–R4) | .119 | .088 | .461 |

Why R1 comes out this way: the pooled vehicle places have c = −.09, so the TruckScenes stand-in is refuted almost always. When sets are taken one at a time, no vehicle set ever passes: KITTI and RELLIS-3D are refuted, and DDAD fails M1 because its centred place scatter (.046) is small next to τ.

How the odds parts are returned:
- L509.1 = 8P
- L509.2 = 1/P. This is unbounded under R1, so its point is null.
- L509.3 = 3Q
- L509.4 = 2/Q

## Rows marked cannot

- **L133.w1:** no stored texts of the papers [10] to [14] on this Mac or on iLab.
- **L505.w1 to L505.w3, L506.w1, L508.w5, L508.w8, L510.w2, L511.w1, L512.w2:** these are process facts. They are kept only in the decision log, final report or write-ups, all out of bounds, and no raw record holds them.
- **L505.w4:** returned as the paper-internal sum 1 + 2 = 3 only.
- **L137.w1 and L182.w1 (computed, 0):** the zero rests on finding no stored prediction for either set. The iLab folders `vo/code/x6_build/*/reh*` hold code and were not opened.

## Ambiguities

All of them are listed in `recomputed.json` under "ambiguities".

## Files read

They are listed in `recomputed.json` under "files_read". Forbidden files I did not open include `ruler_check/ODDS.md`, `OWNER_PAGE.md`, `code/x6_odds.py`, `X14_old_truth/result/table.txt` and `words*.json`, and the `fault_hunt/*.md` pages.
