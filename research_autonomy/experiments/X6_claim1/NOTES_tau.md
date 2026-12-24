# Notes for `code/x6_tau.py` (section 5, the ruler error τ)
2026-12-23. Built and tested on made-up data only. **No τ exists yet. No photo, laser file or depth file of a real scene was opened. The cluster was not used.**

## 1. For the lead: decide these before measuring
Where the text is open, the code takes the stricter reading. Points 1 to 4 can change τ or the run decision.

1. **Two codes now compute τ.** `x6_truth.py ruler` has its own draft of the same rules. Name one as the source of the slots. In 36 made-up worlds both gave the same run decision. They cut the same bands in 33. Known differences:

   | Case | `x6_tau.py` | `x6_truth.py`, file of 13:39 EST |
   |---|---|---|
   | Half of a photo's cells or more changed by the strict filter | no limit, so the bound cannot be read | capped at .206 |
   | Strict filter leaves under 20 cells | counts by the share it changed | photo has no value for (a) |
   | (c) over the whole range | larger of two readings (point 2) | roof cells up to 40 m only |
   | .025 rule | not rounded | rounded to 4 digits first |

   The table was not redone for later files. **New difference:** if 20 to 40 m is cut and 40 to 80 m stays, `x6_truth.py` (md5 d3624d91, line 283) still counts roof cells of the cut band. This gives a false "run allowed" in the made-up file E2 and in 7 of 24 made-up worlds with that cut. `x6_tau.py` had the same fault until its repair.

2. **(c) over the whole range.** The text does not say how the 20 to 40 m value enters a photo's median. Two readings are computed, and the larger τ counts:
   - `c`: only roof cells up to 40 m, from the bands still in use.
   - `c_far`: each true cell beyond 40 m also enters, with the photo's 20 to 40 m value. If that value is missing and there are 20 or more far cells, the photo has no `c_far`.
3. **(a) when half of the cells changed.** The formula then has no limit. One such photo cuts every band where it happens, and it stops the run if it happens over what is left. With the cap, one such photo among the 71 scenes at the terminal would hardly show (τ_total .013 in a made-up case). At a place with one scene the cap gives .053, so the run stops either way. The printout names these photos.
4. **(a) has no sign, but its average is taken off for τ_place.** The text says so, and the code does it. It is safe only if see-through pulls the same way everywhere. Made-up case with (a) = .019 at all places and (b) = ±.005: τ_place is .0067. If the direction changed from place to place, it would be .0261. M1 uses τ_place.
5. **Band edges are not in section 5.** Used: on foot .5, 1, 2, 4, 8, 16, 30 m; trucks 2, 5, 10, 20, 40, 80 m, as in `x6_truth.py`. The code stops if the two files differ.
6. **Fewest cells for a median: 20.** Not in section 5. Same number as in `x6_truth.py`.
7. **"Under 20 places for the whole range"** is tested before and after the cut. Failing either one means no run.
8. **If 20 to 40 m is cut and 40 to 80 m stays,** the far cells still borrow the 20 to 40 m value in `c_far`. In `c`, no cell of the cut band counts. A place with (c) only at 20 to 40 m then has no `c`, so n falls. If 40 to 80 m is the only band left, `c` is the 20 to 40 m value.
9. **Masks.** Section 5 does not say if ruler photos are masked like scored ones. The code accepts both, prints which, and refuses a mix.
10. **Broken files.** A scene may be named as a known failure only if photos are missing. Photos that are there still count. The speed of a place whose files are all missing is not known here, so it is printed as "speed not known".
11. **"Motorway ruler value".** `x6_score.py` now asks for `motorway_tau_total` and `motorway_tau_place`. The plan does not say if this is the measured value or its upper bound. The slots get the upper bound (same formulas, motorway places only, after the cut), and the value is printed beside it. It never changes the τ of the set. If it cannot be read, the slot stays empty and `x6_score.py` stops.

## 2. How to run
```
python x6_tau.py cells <root> <work dir> <mask dir|none> <cells dir>    # once per set, same cells dir
python x6_tau.py tau <cells dir> <out json> [known failure ...]         # both sets at once
python x6_tau.py selftest
```
- Before `cells`, run `cut` and `truth` of `x6_truth.py` **without** `cut=`, since bands are cut only after τ.
- `cells` refuses scenes that are not in `groups/ruler_places.csv` before it opens anything. If a photo breaks, it says so and goes on. Run again, it makes only the missing photos.
- `tau` stops if a listed scene lacks photos and is not named (2 per truck scene, 3 per Wanderland scene), if a named scene is complete, if the list no longer has 125, 40 and 40 scenes in 26, 40 and 26 places, or if the output exists.
- "Once" is guarded only by the output's name. Another name would give a second look.
- "RUN ALLOWED" covers only section 5 and the .025 rule. The other conditions of the plan are not checked.

## 3. Cell format
One `<photo id>.npz` per photo. The import of `x6_truth.py` is in one function, `geometry()`.

| Field | Meaning |
|---|---|
| `photo`, `set` (`trucks`, `wanderland`), `scene` | names |
| `ok` | enough truth (section 4); if false, no parts |
| `speed` | m/s, nan if unknown |
| `masks`, `code`, `note` | masks used; sha256 of `x6_truth.py`; its notes on the photo |
| `a`, `b`, `c` | 2 x cells: change of ln depth, distance in metres |

In `a`, 0 means the strict filter keeps the point, and nan with a distance means it empties the cell. In `b` and `c`, nan means the cell cannot be compared. A part that cannot be made is absent.

## 4. Rules in the code
- **Photo:** median over cells. For (a): .1 × z, where z is the bell-curve point of .5 / (share of cells not changed). 13% changed gives .019.
- **Scene:** mean over its photos. **Place:** mean of the squares of its scenes. **Set:** places equal, parts added, root.
- **Bounds:** as in the text, larger one counts. 2,000 redraws of whole places, seed 0. Places are sorted by name, so file order does not matter.
- **Slots with NO RUN:** every τ slot of both sets is null, also the motorway ones and also if only one set fails. `x6_score.py` then stops on an empty slot. The measured numbers stay in the output file under `sets`, and on the printout.
- **Not readable** (no value, no limit, or a value of exactly 0) is never a pass.
- **Printed beside, in no bound:** motorway, areas, each part and band, (a) as first written, (c) beyond 40 m with its shares, three largest places, places without a value with their speed, photos without enough truth.
- τ is printed rounded up to 4 digits. The output file holds all digits.

## 5. Tests
| Test | Result |
|---|---|
| `selftest`: one case per rule with an answer worked out by hand | pass |
| Faults put in one at a time | 57 of 57 caught |
| Section 5 written a second time with plain loops (scratch), 49 made-up worlds, and 24 more in which (b) is wrong at 20 to 40 m | same bands, n, τ and decision in all |
| 16 made-up files of another agent, who wrote section 5 from the text only | same run decision in 14. In `08` and `E1` this code says no run and the other says run, because of `c_far` (point 2). In `05` it finds 19 truck places, not 20 (point 6); no run in both |
| Files `01`, `05`, `06`, `E2` through the real command line, then the slot check of `x6_score.py` | `05` and `E2`: stops on empty slots, also with the motorway slots filled by hand. `01` and `06`: passes; `01` has no motorway data, so those slots were filled by hand |
| Real `parts()` on that file's own made-up scenes, one per set | runs; "NO RUN", since 1 place is under 20 |
| Full size, made-up cells for 204 of the 205 listed scenes, one named as a known failure | about 1 s, .14 GB |

The self test takes about 25 s. It found one bug, now fixed: the "no run" message crashed when τ could not be read.

**Two faults it did not see,** found by comparing with the other agent's version and repaired on 2026-12-23. Each now has a hand case and faults of its own:
1. Roof cells of the cut 20 to 40 m band still counted in `c`. File `E2`: before n = 26, τ_total .0135, trucks allowed; now n = 19, no run. In the other 15 files no run decision changed; only τ_place of the trucks in `E1` moved, .0092 to .0096.
2. With NO RUN the τ slots were still filled, and `x6_score.py` accepted them.

**Not checked:** real files; time and memory of `cells` on real scenes; how often (a) reaches half of the cells; how large point 2 is on real roads. The plain-loop version was written by the same agent, so only the other agent's files can show a shared misreading of the text.
