# G08a_tableS7: blind recomputation of Table S7 (71 rows)

## Method (reading fixed from the paper before comparing)
- Per-photo size error e: field `e` of `results/x22/records.jsonl.gz` for whole photos (frame `W`, cam `U` = unknown, `K` = true camera), and the published per-photo errors in `results/dimed_errors/errors_44runs.npz` (runs `<model>` and `<model>_withK`) for cut photos. DIODE was not run again: its published errors go into every column.
- MoGe-2 plus the constant: per-photo e + .0407, then |.|.
- A = mean over sets (sets equal) of the mean over places (places equal) of the mean over photos of |e|. Gain % = 100 (1 − A_X / A_ref).
- Places are the X22 labels (NYUv2 8-number blocks: 157; KITTI drives: 28; ETH3D scenes: 10; iBims-1 photos: 100; DDAD 80-frame blocks: 50; HAMMER scenes: 7). They are joined to the published photos by (set, id). DIODE uses its 20 scans from the npz. The counts match Table 4, and the labels follow the stated rules (id//8, frame//80, drive, scene, photo) for all 3,554 photos.
- Intervals: whole places are redrawn with replacement within every set, with sets fixed. One draw is shared by all models, both feedings and all four columns. Ends are numpy `percentile` (linear) at 2.5 and 97.5, over 20 seeds × B = 1000. lo/hi are the means over seeds, and lo_sd/hi_sd are the standard deviations over seeds. These are not exact intervals, because they are multi-set redraws.
- Whole minus cut: the difference of the two gains on the same draw (paired). As an alternative, `alt_unpaired.json` gives the interval with independent draws, which is much wider.
- Harm rows (L16.7, L297.1, L353.2) are −(gain of L627.2), with the interval ends swapped.
- L623.1 (kind A): taken from the printed numbers. It is the largest |S7 cut-column end − matching Table 5 end| over 14 rows = .7, at line 630 (FoundationGeo-1.1, true camera, upper end). All 14 printed points are equal in the two tables. Side check: my own recomputed cut ends differ from the printed Table 5 ends by at most .69.
- L623.w1: 7 sets (the 6 sets in X22 + DIODE).

## Checks on the data
- Frame `L` (the loader's cut photo, every 20th photo, 179 photos) reproduces the published errors. The median |diff| is .0002–.0005 for all 5 models × 2 cameras. Frame `W` misses them by .018–.040. So `W` = whole, `L` = cut.
- Frame `R` (resized whole photo, KITTI, Uni models only) and cam `X` (the 179 loader photos only) are not used.
- The npz and the X22 whole photos have the same 3,554 ids in the six sets.

## Ambiguities
1. The paper does not say how the whole-minus-cut interval pairs its draws. Primary reading: paired (one draw for every model in a comparison). The unpaired alternative is reported.
2. The paper does not give B. I used 20 × 1000.
3. The records hold `e` (all measured pixels, n = n_truth) and `e_in` (a subset of pixels, not defined in the paper). I used `e`, which matches the paper's definition.
4. The S7 intervals are treated as random redraws, not exact ones. The paper calls exact only the per-set intervals of sets with 10 places or fewer.

## Files
Scripts: `prep.py` (place aggregates → `place_means.npz`), `boot.py` (→ `boot_out.json`, `boot.log`), `alt_unpaired.py`, `arith_L623.py`, `assemble.py` (→ `recomputed.json`).

Files read: TASKS.json, LIST.json, LIST.md (lines 1–36 and headings); PAPER_DRAFT.md (lines 14–18, 60–130, 227–246, 255–305, 350–355, 505–530, 600–650); results/x22/records.jsonl.gz, moge2_1.jsonl (first 600 bytes), SHA256.txt, .gitignore, log.txt (first 1500 bytes, a Slurm run log); results/dimed_errors/README.md and errors_44runs.npz.
