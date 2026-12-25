# Notes for `code/x6_tau.py` and `code/x6_lists.py` (section 5, the ruler error τ)
2026-12-23, after the rulings D84 and D85. Built and tested on made-up data only. **No τ exists yet. No photo, laser file, mask or truth of a real scene was opened.** The rules stand in `PROTOCOL.md`; this file says how the code does them. The eleven open points of the first version are settled there.

## 1. Order of the steps
```
python x6_lists.py check                                        # the scene lists against the committed tables
python x6_lists.py stored ../experiments/X6_claim1/groups/wanderland_extra12_photos.csv       # header sizes of the 12 new scenes; "cells" stops without them
python x6_truth.py cut ... ; python x6_masks.py ... ; python x6_truth.py truth ...     # ALL photos, all kinds of cut
python x6_tau.py cells <root> <ruler work dir> <mask dir> <base>/cells [1/8]           # once per set, same cells dir
python x6_table.py list <photo table> <kind>=<base>/<kind> (all five kinds of scored cuts)
        commit groups/ruler_missing.csv, also if it is empty
python x6_tau.py hashes <base>                                  # groups/ruler_files.sha256, commit it
python x6_tau.py tau <base>/cells <photo table> <base>/<scored trucks> <base>/<scored Wanderland>       # ONCE; commit ruler_tau.json
python x6_tau.py bands <base>/<work dir> <new dir>              # for each of the five kinds of scored cuts
python x6_table.py make ...
```
- **One base folder.** All work, mask and cells folders lie side by side: `<base>/<folder>/<file>`. `hashes` takes every file below it. A log or a table in there counts too, so keep them elsewhere. The masks of `<folder>` lie in `masks_<folder>`. Any change, new file or lost file after `hashes` stops `tau`.
- **`hashes`** first compares every truth file and both masks of every photo, of all kinds of cut, with the hashes in `truth.jsonl`. It stops if one differs or is missing, or if a folder has masks but no `truth.jsonl`.
- **`cells`** prints names, counts and error messages, no value. `1/8` is the first of eight shares that can run side by side. Run again, it makes only what is missing, and stops if a file that is there was made with other truth or masks. It takes the 65-degree cut only (`kind` = `set`), as `tau` does for the scored photos. A photo that fails is named; its scene must then stand in `ruler_missing.csv`, or `tau` stops.
- **`tau`** has no output name to choose: `experiments/X6_claim1/ruler_tau.json`. If it exists, `tau` stops. The file is written before anything is shown.
- **`bands`** needs RUN ALLOWED, the same hash file, the same `x6_truth.py` and the same detector. It keeps the answer of the 50 mm rule and asks the 10% rule again.
- **Counting places, groups and map cells again** after the cut is done by `x6_table.py make`, not here.

## 2. Files
**Cells,** one `<photo id>.npz` per ruler photo that has a truth file:

| Field | Meaning |
|---|---|
| `photo`, `set` (`trucks`, `wanderland`), `scene` | names |
| `ok`, `cover`, `lost`, `see_through` | from `truth.jsonl`: counts or not, share of true cells, why it has no truth, bands taken by the see-through rule |
| `truth` | 2 x 1,728: `seen` and distance of the stored truth |
| `a`, `b`, `c` | 2 x 1,728: change of ln depth, distance in metres. Absent if `ok` is false |
| `speed`, `masks`, `code`, `mask_sha256`, `fit_sha256`, `npz_sha256`, `detector`, `note` | m/s; always true; SHA-256 of `x6_truth.py`, of the two masks and of the truth file; detector; notes of `parts` |

In `a`, 0 means the strict filter keeps the point; nan with a distance means it empties the cell. In `b` and `c`, nan means the cell cannot be compared.

**`groups/ruler_missing.csv`:** `set` (`trucks`, `wanderland`), `scene`, `file`, `reason`, `message`; more columns are allowed. `reason` must be one of the six texts of `REASONS`. `x6_truth.py` writes such lines to `missing_cut.csv` and `missing_truth.csv`. Scored scenes stand in the same file.

**`ruler_tau.json`:** `verdict`, `why`, `slots`, `detector`, `truth_code`, `missing_scenes`, `missing_scored_scenes`, `sets`, `notes`, `sha256` (this script, the lists, the hash file, the photo table). Under `sets.<set>`: `tau_total`, `tau_place`, `n`, `bands_cut`, `scored_photos`, `added_to_squares`, `after_cut`, `whole`, `bands`, `beside`. The motorway bounds are in `sets.trucks.beside.motorway_slots`.

**`truth.jsonl` of `bands`:** the old fields, `cut` (band names), `cover`, `cells` and `ok` after the cut, `cover_full` and `ok_full` before it.

## 3. How a rule is read where the text leaves room
1. **A place that lost all its scenes:** each of its scenes lacks a photo, and no measured photo is left. A scene whose photos are all there but have no truth is not lost, and so its place is not. **Part (c), second reading:** every truth cell beyond 40 m enters with the 20 to 40 m value, also if there are fewer than 20. Without that value, 20 or more of them take (c) away; fewer are left out.
2. **Too many missing scenes:** the code stops and writes no output. The plan calls this "no τ is computed" and also a reason for "no run". Both hold.
3. **NO RUN:** every slot of both sets is null, the cut bands too. The numbers stay under `sets`.
4. **Exactly half** of the scored truth cells is enough. The share is compared after rounding to 12 digits, because an average of halves can miss .5 in the 16th digit.
5. **Areas and motorway after the cut** use the photos that pass the second 10% rule. If all bands are cut, they are printed over the whole range.
6. **The lift** needs a value of (a) on both sides. If one is missing, the bound cannot be read.
7. **The hash file** is written by one command, `hashes`, and not piece by piece by `cells` and `truth`. This way no file can be left out.

More than the ruling asks: the stored size in the place list must be that of the photo and come from a file header; every mask and truth file must still have the hash that `truth.jsonl` names; the photo table must agree with `wanderland_scored166.json` and `truck_scored.json`; part (a) must fit the stored truth cell by cell.

## 4. Lists (`code/x6_lists.py`)
`ruler_places.csv` has 217 scenes: trucks 125 in 26 places and 40 motorway scenes; on foot 50 in 31 groups and the two tagged `pose_scale`. New columns: `stored`, `lens`, `stored_from`. The old file is `ruler_places_before_D85.csv`. `wanderland_ruler40.json` is unchanged.
- **`lens`** is the smaller of the two focal lengths in the makers' table, in pixels at full size. It is only a name for a lens set.
- **`stored_from`:** `header`, or `predicted` (from bytes per photo) for the 12 new scenes. On a copy, `x6_lists.py stored` with `groups/wanderland_extra12_photos.csv` found all 12 predictions right. The list in the repo is still marked `predicted`.
- **Checked once, not by the script:** the tag `pose_scale` and version v1 against the public scene list, and the lens set of all 335 scenes against the public lens tables, both read again with own code. All agree with the lists. The rule for the new scenes was applied again: four lens sets are under half their share, and only 1191.57 has unpicked scenes left.
- **Overlap:** no scored scene is a ruler scene.

## 5. Tests
All on made-up data. "Cluster" = ilab1, Python 3.12, 16 processes; the Mac was too busy for fair times.

| Test | Result |
|---|---|
| `x6_tau.py selftest`: one case per rule with an answer worked out by hand, then all commands on made-up files, then every stop | pass |
| Faults put in one at a time: 57 old ones, the six named by the ruling and 76 more | 139 of 139 caught in four shares, 26 to 27 s each on the cluster |
| Section 5 written a second time with plain loops from the text of the plan (scratch, same author) | 1,200 random worlds: same bands, n, both τ (to 1e-9) and decision in all |
| Full size: the real scene lists with made-up photos, 217 ruler and 493 scored scenes | works; `cells` and `hashes` 2 s, `tau` 3 s, `bands` 1 s on the cluster |
| The newest `x6_truth.py` on its own made-up scenes: cut, masks, truth, cells, hashes, tau, bands for all five kinds of cut | works; "NO RUN", since 1 place is under 20. The verdict was set by hand to try `bands` |
| `ruler_file()` of `x6_score.py` on the output of the full-size test | accepted; a changed τ, changed bands and a changed motorway bound each stop |
| `x6_lists.py check` and `selftest` | 13 of 13 statements hold; ten spoiled lists are all caught |

**Old cases that a ruling changed:**
- One or two signed columns are passed to `tau()` with `size=False`.
- "New (a) fills the slot" uses 13 of 100 cells: (a) .018839, τ_total .025342 (no run), τ_place .026000 (band stays). The ruling prints .018856, .025365 and .026022. Its own formula gives the values here, and the outcome is the same.
- The case with ±.05 at 2 to 5 m has more cells left, so that 10% remain.
- A photo with half of its cells changed is a stop, and the list `photos_half_changed` is gone.
- With NO RUN the cut bands are null too. A motorway bound without a value is the text `cannot be read`.
- Known failures come from the list, no longer from the command line. Masks are required.

**Not checked:** real files; time and memory of `cells` on real scenes. The plain-loop version has the same author, so it cannot show a shared misreading of the text.
