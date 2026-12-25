# Diagnosis G09_s8_cuts (7 rows that the blind comparison classed DIFFERS)

Paths are relative to `research_autonomy/`. The checks are in this folder:
- `check_shares.py` and `check_shares.out.txt`/`.json` cover Table S5.
- `check_s6.py` and `check_s6.out.txt`/`.json` cover Table S6 and L607.2.
- `same_photos_rerun.out.txt` is a fresh run of the source program `code/x16/same_photos.py`. Its lines 1–71 are byte-identical to the stored `experiments/X16_benchmark_cutouts/same_photos.out.txt`. The rest of the stored file needs iLab `results/mb`. So the stored data still give the source's numbers, and DATA_DIFFERS is ruled out for the S6 rows.

All runs were on CPU with `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I`.

| id | printed | source | replicator | cause | verified | change to the paper |
|---|---|---|---|---|---|---|
| L99.5 | 81 | 0.81 (N536) | 83.97 | SOURCE_ERROR | 83.97 | 81% → 84% |
| L585.4 | 90 | 0.90 (N535) | 91.37 | SOURCE_ERROR | 91.37 | 90 → 91 |
| L585.5 | 81 | 0.81 (N536) | 83.97 | SOURCE_ERROR | 83.97 | 81 → 84 |
| L604.1 | −.182 | −0.182 (N543) | −.1791 | SOURCE_METHOD_DIFFERS_FROM_PAPER | −.1791 | −.179 |
| L604.3 | −.001 | −0.001 (N544) | +.0045 | SOURCE_METHOD_DIFFERS_FROM_PAPER | +.0045 | +.005 |
| L604.4 | −.080 | −0.080 (N544) | −.0786 | SOURCE_METHOD_DIFFERS_FROM_PAPER | −.0786 | −.079 |
| L607.2 | 50.1 worse | −50.1 (N548, N563) | 50.035 | REPLICATOR_ERROR | 50.134 | none |

No row changes a verdict of the paper.

## Table S5: L99.5, L585.4 and L585.5 (share left after turn and cut, iBims-1 and DDAD)

**Source.**
- iBims-1: `reports/NUMBERS.md:699` (N535) is 0.90. It comes from `experiments/X16_benchmark_cutouts/cutouts.out.txt:7`: "share of the photo kept, middle 0.90".
- DDAD: `reports/NUMBERS.md:700` (N536) is 0.81. It comes from `cutouts.out.txt:4`: "middle 0.81".

The paper transcribes both faithfully: 90 and 81 in Table S5 (line 585), and "81% on DDAD" on line 99.

**Source method.** `code/x16/cutouts.py:16-26`, `view()`, repeats the loader's own steps (`moge/test/dataloader.py`, `_process_instance`), and it repeats them correctly:
1. It finds the ray through the middle of the photo and the rotation R that turns this ray onto the axis.
2. It finds the largest centred cut (w, h) of the set's shape inside the turned photo.

It then returns `kept = w*h/(H*V)` and takes the median over photos. Here w·h is the cut's width times height at depth 1 in the **turned** camera. H·V = 1/(fx·fy) is the stored photo's width times height at depth 1 in its **own** camera.

**Cause: SOURCE_ERROR.** The two areas lie in different image planes. When the photo is turned, the ratio also counts the foreshortening between the two planes as lost field. At the centre that factor is about cos³(turn): .979 on DDAD (6.84°) and .991 on iBims-1 (4.34°). Even a cut that lost nothing would score below 1.

So the number is not what the program's own docstring says it computes ("kept: share of the photo's area that is left"). It is not what the paper says either ("share of the field of the stored photo, after turn and cut"; line 99: "leaves 59% of a photo").

Every consistent reading is higher than the printed value. For the middle photo:

| Reading | iBims-1 | DDAD |
|---|---:|---:|
| Share of the stored photo's pixels inside the cut | 91.37 | 83.97 |
| Share within the turned plane | 90.72 | 82.51 |
| Share of solid angle | 92.41 | 87.24 |
| Source's mixed-plane ratio | 90.28 | 80.72 |

Only the mixed-plane ratio gives 90 and 81. The pixel reading is the one that also reproduces every other cell of Table S5: 95, 59, 99, 100, 87, 99, 97 and 100. Only iBims-1 and DDAD change, to 91 and 84. The solid-angle reading would also change KITTI, to 69, and so would contradict "59% of a photo". The replicator's primary reading is therefore right.

The project's own check already had the correct numbers. `experiments/X16_benchmark_cutouts/CHECKS.md:182` ran the real loader on a made-up picture and reported "Share of raw pixels kept ... true: DDAD 0.8397; iBims-1 0.9137". The same file, at lines 190–195, also has the mixed-plane "field left at depth 1": 0.8072 and 0.9028. The paper took the second one.

**Verification** (`check_shares.py`):
1. I ran the source's own `view()`, imported unchanged from `code/x16/cutouts.py`, on the stored meta.json intrinsics: 100 iBims-1 photos with 4 cameras, and 1000 DDAD photos with 16 cameras. The medians are 90.28 and 80.72, which reproduces the source.
2. I pushed a 1500×1500 grid of stored pixels through the loader's turn and tested each against the source's own cut (w, h). The medians of the pixel share are 91.37 (iBims-1) and 83.97 (DDAD). These match the replicator's 91.367 and 83.968, and CHECKS.md:182.

The turn values (4.34° and 6.84°) agree in all three: source, replicator and my check.

**Correction.**
- Line 99: "The cut leaves 59% of a photo of KITTI, 81% on DDAD and 87% or more elsewhere." → "The cut leaves 59% of a photo of KITTI, 84% on DDAD and 87% or more elsewhere."
- Line 585, Table S5: "| What is left, % | 95 | 59 | 99 | 90 | 81 | 100 | 87 | 99 | 97 | 100 |" → "| What is left, % | 95 | 59 | 99 | 91 | 84 | 100 | 87 | 99 | 97 | 100 |"
- Optional: in the caption, "share of the field of the stored photo, after turn and cut" → "share of the stored photo's pixels that lie inside the cut".
- NUMBERS.md needs the same change: N535 0.90 → 0.91 and N536 0.81 → 0.84, with the rule "pixel share" stated.

**Does it matter?** No. These sentences still hold:
- "87% or more elsewhere" (iBims-1 is now 91).
- "on KITTI almost all of the loss comes from the shape of the cut, on DDAD and iBims-1 most of it from the turn". A plain centre cut to the set's shape would leave about .99 on DDAD and .997 on iBims-1 (CHECKS.md:194-195).

No result depends on these two cells.

## Table S6, last row: L604.1, L604.3 and L604.4 (mean signed error of MoGe-2 with normals on the 40 KITTI photos)

**Source.**
- `reports/NUMBERS.md:707` (N543) gives −0.182 (cut, unknown camera) and −0.097 (uncut).
- `reports/NUMBERS.md:708` (N544) gives −0.001 (cut, true camera) and −0.080 (uncut).

Both come from `experiments/X16_benchmark_cutouts/same_photos.out.txt:4-5`, which `code/x16/same_photos.py:27` printed as `e[...][s == q].mean()`. That is a **plain mean over the 40 photos (photos equal)**, not a mean over the 28 drives.

**Cause: SOURCE_METHOD_DIFFERS_FROM_PAPER.** The paper states its counting rule in section 3.1 (line 79): "Photos count equally within a place, places within a data set ...; exceptions are named". Table S6 does not name an exception.

The same section S8 then reports the same quantity with drives counted equally. "What does it" (line 611) says "all measured points, drives counted equally" and "the whole difference of −.082 ... +.083". These are X17's drives-equal numbers (N569: "old feeding −0.097, published feeding −0.179"; X17 judge.out.txt: "old feeding −0.079, published feeding +0.005"). So the table and the text two paragraphs later disagree:

| Counting | Difference, unknown camera | Difference, true camera |
|---|---:|---:|
| Photos equal (Table S6) | .085 | .079 |
| Drives equal (line 611) | .082 | .083 |

The replicator's primary reading, drives equal, follows the paper's own rule. Its photos-equal alternative reproduces every printed value: −.1819, −.0966, −.0009, −.0798. Neither the source nor the replicator made a numerical mistake. The text fails to state the source's exception, and that exception is inconsistent with the text nearby. The row could also be classed AMBIGUOUS_TEXT, because the 3.1 rule is stated under "Gain". The internal inconsistency with line 611 is the reason for the stronger class.

**Verification** (`check_s6.py`). It loads the data exactly as same_photos.py does: 191 photos, of which 40 KITTI photos in 28 drives. Results, photos equal against drives equal:

| Row | Photos equal | Drives equal |
|---|---:|---:|
| L604.1 | −.1819 | −.1791 |
| L604.2 | −.0966 | −.0974 |
| L604.3 | −.0009 | +.0045 |
| L604.4 | −.0798 | −.0786 |

The drives-equal differences (cut minus uncut) are −.0816 and +.0831. These equal the paper's −.082 and +.083 on line 611.

**Correction.** Line 604: "| *MoGe-2, mean signed error on KITTI* | −.182 | −.097 | −.001 | −.080 |" → "| *MoGe-2, mean signed error on KITTI* | −.179 | −.097 | +.005 | −.079 |".

This counts drives equally, as in section 3.1 and in "What does it". N543 and N544 would then be recomputed the same way. If the authors prefer to keep the printed values, add "(photos counted equally)" to the row label, and say on line 611 that the −.082 and +.083 there count drives equally.

**Does it matter?** No. The shifts are .006 or less. The contrast stays: without the camera the cut photos come out about .08 more too near than the uncut ones, and with the camera they come out about .08 less so. The true-camera cut value changes sign, from −.001 to +.005, but it is about 0 either way. No sentence uses its sign.

## L607.2: KITTI alone, true camera, cut; "50.1% [20.4, 88.2] worse"

**Source.**
- `reports/NUMBERS.md:712` (N548) and `:727` (N563) give −50.1 [−88.2, −20.4].
- Both come from `experiments/X16_benchmark_cutouts/same_photos.out.txt:57` ("constant .0407: -50.1 [-88.2, -20.4]"). It is reproduced byte for byte by the rerun.

**Source method.** `same_photos.py` computes gain = 100·(1 − M(e + CONST)/M(e)). M is the mean |e| over drives, with photos equal within a drive. The interval comes from 10,000 redraws of whole drives. CONST is not .0407. It is the stored fitted shift, `results/r4_C1/verdict.json` "shift" = 0.0407435742, loaded at `code/x12/e28_without_diode.py:20`.

**Cause: REPLICATOR_ERROR.** The cause is the precision of an input, not the method. The replicator used the rounded printed value (`recompute/G09_s8_cuts__b/compute.py:18`, `C = 0.0407`). On these 40 photos with the true camera, MoGe-2's mean |e| is only .036. So the gain is unusually sensitive to the constant: about 22.8 points per .01 ln. The rounding of .0000436 moves the point by 0.099 points. The paper and the source agree with each other.

**Verification** (`check_s6.py`).
- With the stored constant: −50.134, printed as 50.1% worse.
- With .0407: −50.035, which is the replicator's value.

The interval ends already agreed within redraw noise.

**Correction.** None needed. Optionally, section 5.4 could give the constant as .04074, because some gains move by about 0.1 point with the fourth digit.

**Does it matter?** No.
