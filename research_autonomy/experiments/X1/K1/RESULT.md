# K1 (X1.1, X1.2, X1.3, X1.7): do depth models fail in a consistent way on random valid patch swaps?
**NOT VALID. The test was not scored.** Its main arm is empty: square tiles whose border depth agrees with the host while the inside differs by 15% were found in 0 of 80 pilot cases. The test needs 60%. The lead closed it in `RULING_2.md` before any score.

This is **not** a "kill" of the owner's idea. The question was not answered, because this kind of tile hardly exists in real photos.

## Question
Paste a tile from one measured photo into another, with the focal length corrected, so that depth and colour agree along the border but the inside is different. Are the models wrong there by more than seams explain, do they agree on the error, and can the error be foreseen?

## Data and protocol
- ARKitScenes, Hypersim, MetricScenes photos, PanoInfinigen indoor, TartanAir V2; only C1 sites with role `train`. No gate, stop, benchmark or reserved site was read.
- **Pilot only:** 40 hosts (8 per family) x 2 tile sizes = 80 cases, 2,745 donor photos, 12 random places per case. The pilot hosts are not among the 400 that were to be scored. Those 400 were never picked.
- Matching uses measured depth, no model output. Truth in metres, no alignment, no camera data given to the models.

## Why it is not valid
| Pilot, 80 cases | Border limit .05 | Loosened once to .08 |
|---|---:|---:|
| Candidates (donor, yaw, mirror, place) | 4,906,809 | 4,906,809 |
| Border depth agrees | 3,578 | 12,731 |
| of these, inside differs by >= .15, with the colour and coverage rules | **0** | **0** |
| Cases with two arm-5 donors (needed: 60%) | **0%** | **0%** |

- The reviewer found the same with his own matcher: 0 of 30 cases, also with no colour limit. The smallest border gap of any candidate with a different inside was .092.
- No case in 40 hosts means a true share of at most about 7% (95%, hosts counted as independent), far from 60%.
- **Reason:** surfaces are continuous. If the outline agrees, the inside is almost always the same wall or floor.
- It is not a fault of the matcher. In made-up rooms with boxes hanging free, the same code fills arm 5 in 20% (.05) and 47% (.08) of cases.

## Verdict against each mark
| Mark | Needed | Result |
|---|---|---|
| Two arm-5 donors | >= 60% of hosts | **0% in the pilot: fails, test not valid** |
| Arm 1 (re-paste) median host shift | <= .003 | pilot .0008, 80 pictures |
| Arm 2 (near-identical) median host shift | <= .01 | pilot .0094, 30 pictures: close to the limit |
| Arm 3 not larger than arm 5 | - | not measured, both empty |
| Q1 errors are real | X >= .03, 3 of 5 families | not measured |
| Q2 consistent (raw, and after the cubic fit) | >= .30 and >= .15 | not measured |
| Q3 foreseeable | R2 >= .10 and .05 above step only | not measured |
| Full against border | - | not measured |
| Measured against own output (X1.3) | - | not scored; closed by ruling 2 on pilot evidence |
| Travel | a_A >= .30 | not measured |
| X1.7 | correlation >= .30 | not scored |

**For the ideas:** X1.1 is neither supported nor killed by K1. The GAN rule (X1.2) has none of its first three conditions, so it stays closed for now. X1.7 has no result.

## Pilot evidence on X1.3 (choosing swaps by the models' own output)
| | Pictures | Median measured border gap |
|---|---:|---:|
| Full match by own output (arm 6) | 68, from 29 hosts | .16 |
| Border-only match by own output (arm 7) | 7, from 4 hosts | .46 (range .16 to .69) |

The limit was .08. Arm 7 is weak evidence: only 4 hosts, and the reviewer found that these pictures do not match by the models' own mean depth either (median gap .17). So the distance measure is part of the problem. Arm 6 is the better evidence: own-mean gap .060, measured gap .157.

## Checks
- **Geometry is correct.** Builder and reviewer checked it separately: offsets of a few hundredths of a pixel, median depth error at most .0002 in made-up rooms, nothing outside the tile changed in all 335 pilot pictures.
- **By eye:** I looked at 78 real pilot swaps (arms 2, 4, 6, 7, 8) with true depth, and in made-up rooms at 21 plain and 44 repaired swaps covering arms 2 to 9. I saw no upside-down, doubled or misplaced content. Real swaps of arms 3, 5 and 9 do not exist.
- **Three code faults fixed for the successor**, on made-up data only: the missing second Q2 condition, verdicts printed for an invalid test, and a wrong seam control in the Poisson repair. Table in NOTES.md.

## Deviations
- The scoring run was not started, by ruling 2. No mark or limit was changed.
- **One sentence in ruling 2 is not exact.** It says that no swap error was computed. The pilot file `rows.jsonl` on ilab1 does hold per-picture errors for arms 1, 2, 4, 6, 7 and 8. From the scored arms (4, 6, 7, 8) no error statistic was reported, and I counted the rows only. **To keep K1b clean, leave these 40 pilot hosts out of it.**
- After my fixes the full self test passed on the Mac in two parts, with a stand-in for scikit-learn's trees. The full run on the cluster has not been read, because the iLab login ran out. The copy of the script on the cluster is still the old one.
- The fixes have not been reviewed by a second person.

## What it shows, and what it does not
- **Shows:** border-matched *square* tiles are not a source of new training signal. They are either nearly the same surface or do not match.
- **Does not show** whether models fail on valid swaps, whether they fail alike, or whether size errors travel with the content.
- **Does not show** anything about whole objects cut along their real edges. That is the successor X4.4 (tests K41 and K1b).
- The pilot has 8 hosts per family and favours photos with dense depth.

## Files
- Code `code/x1_swap.py`; notes and choices `NOTES.md`; numbers `result.json`.
- Pilot counts and logs: `/common/users/$USER/vo/results/x1/K1`. Donors, five models' predictions on them and the pilot set: ilab1 `/freespace/local/$USER/x1/K1/out`, kept for K1b.
