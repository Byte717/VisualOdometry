# What still blocks the registration of the main test (kept current; 15:12 EST, 2026-12-23)
Order fixed by the owner (D83). No depth model has run on fresh photos. No ruler number exists.

| # | Step | State |
|---|---|---|
| 1 | Ruling: ruler error | **done** 15:05, in the protocol (D84) |
| 2 | Ruling: which Wanderland photo carries the marks (51 of 168 scored scenes exist only at quarter size, against 1 of 40 ruler scenes) | **done** 15:07, in the protocol (D85). The 12 more ruler scenes are on disk, all 36 photo sizes as predicted (`groups/wanderland_extra12_photos.csv`; headers read a second time by the lead) |
| 3 | One last code change: `x6_truth.py`, `x6_tau.py`, `x6_score.py`, detector masks, photo table, prediction step with the shape check | **at work**; list in `PHOTO_SIZES_FINAL.md`, `RULER_READINGS_FINAL.md`, D66, D68, D69, D79 |
| 4 | Independent review of 3, repair, commit | after 3 |
| 5 | Dry run on four scenes that are in no list; two readers judge the drawings | after 4 |
| 6 | Cuts, masks and truth for all photos; list of missing scenes; hashes committed | after 5 |
| 7 | Ruler error, measured once. **Above .025 in either set, or another stop of section 5: no run, the owner is asked** | after 6 |
| 8 | Fill the slots: ruler values, cut bands, final counts of places, seed, hashes of models and code, Depth Pro 2 giant left out (licence) | after 7 |
| 9 | Odds computed again with the measured ruler error, 75 truck places in 55 cells, 104 Wanderland groups with levelling; the owner hears them | after 8 |
| 10 | Text points: claim with the distances left, section 8 row 4, endings for "no run", paper draft and endings frozen | with 8 |
| 11 | Registration in a commit of its own | after 9 and 10 |
| 12 | Rehearsal on exposed DDAD and Argoverse 2, then the one run | after 11 |

Old odds, for orientation only (75 places in 55 cells, ruler error .02): both sets pass .18, at least one passes .69, at least one refutes the claim .53. They must be computed again: rulings 1 and 2 change the test.
