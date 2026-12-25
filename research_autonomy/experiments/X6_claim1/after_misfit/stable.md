# A stricter truth that does not care about a small misplacement

2026-12-23. One adviser, one question. **[M]** measured by me, **[Q]** quoted, **[E]** estimated, **[G]** guessed. "Too far" is positive in ln depth. The other notes in this folder were not read. Opened: only the four dry-run scenes. No depth model was run, nothing of the plan or code was changed.

## 1. Answer
**The rule works as a guard, but it does not save the test. My advice: do not make it the truth.**
- **On foot it leaves nothing.** [M] With 80 mm in any direction, 0, 8 and 0 cells stay at a limit of .025, and 0, 27 and 0 at .05 (173 are needed). Even 30 mm, half the fault found, leaves all three photos under 173 cells at .025 (76, 66, 0).
- **On trucks it leaves too little.** [M] At .025 all six photos fall under 173 cells (28 to 98 stay). At .05 five of six pass, with 26 to 45% of their truth cells, but .05 is twice what the plan allows the ruler.
- **"No easier" cannot be promised** (section 6). It holds only if every mark must hold on ALL cells AND on the stable cells, with tau taken from all cells.
- **Good use: as a meter, not as a sieve.** Keep every cell, move the cloud through the envelope, and count the largest move of the photo's median as one more part of the ruler error. That can only make the test harder.

## 2. The rule
1. Move the cloud to every placement of a stated envelope. At each truth cell's pixel, read the depth that the moved cloud shows.
2. Keep the cell only if ln(stored / shown) stays within the limit at ALL placements, and can be read at all of them.
3. A photo needs 173 kept cells, as in the plan. All older rules stay.

**What it guarantees:** if the real fault lies inside the envelope, each kept cell is off by at most the limit. Then no model's photo median can be off by more than the limit, whatever the model does (up to the gaps between the tried placements, tested in section 5). This also holds if the fault differs from row to row (read-out). So the limit that fits the plan is **.025**, its bound on tau_total.

| Envelope | Size | Reason | Weak point |
|---|---|---|---|
| Trucks, time | 0 to 50 ms late | photos come every 100 ms, so 50 ms is the farthest a photo can lie from a full tenth | "late, never early" is taken from three scenes; the reason alone gives -50 to +50 |
| Trucks, turn | 0.2 degrees, each axis | the side lasers differ by up to 0.12 degrees [Q] | from the same scenes |
| Trucks, height | 5 cm up or down | the pairs ask for 5.0 cm in common [Q], cause unknown | as above |
| Foot | 80 mm in any direction, 30 ms, 0.3 degrees | fault found 55 to 68 mm, up and down +- 11 [Q]; longest step inside the scanner (lens to laser) 90 mm | one scene |

## 3. Why so little stays: one line of geometry
At a fixed pixel, the depth of a flat surface changes by **(shift across the surface) / (distance of the lens from its plane)**, at every pixel of it alike.
- **Floor on foot:** 80 mm / 1.1 m = .073, near and far. No floor can pass .05 in any scene where the lens is under 1.6 m high; at .025 it would need 3.2 m. The same holds for walls and things closer than that.
- **Road:** 5 cm / 2.1 m = .024 alone. With 0.2 degrees of tilt added, the road beyond about 15 m is lost at .05 too [E].
- **Driving forward changes neither road nor walls along the road,** but a surface facing the truck at 16 m/s and 50 ms (.8 m) needs 32 m of distance at .025.
- **Smooth changes ARE caught here,** because the rule compares placements, not neighbours. A neighbour test would pass all of these. The price is that the whole floor goes at once.

## 4. What stays on the nine photos [M]
Kept cells. "Without vehicles" also leaves out the detector's people and vehicles, which move on their own; the guarantee does not hold on them.

| Photo | truth cells | .025 | .05 | .05 without vehicles | .10 | -50 to +50 ms: .025 / .05 | only time 0 to 50: .025 |
|---|---|---|---|---|---|---|---|
| 0044384a left / right | 801 / 929 | 98 / 28 | 360 / 149 | 281 / 148 | 541 / 324 | 75, 14 / 293, 97 | 477 / 306 |
| 30b0fa9f left / right | 631 / 656 | 33 / 63 | 179 / 201 | 137 / 198 | 352 / 407 | 8, 38 / 41, 103 | 322 / 349 |
| 23160c4b left / right | 833 / 816 | 81 / 54 | 225 / 210 | 174 / 176 | 537 / 497 | 57, 27 / 166, 153 | 464 / 410 |
| Foot 1 / 2 / 3 | 1438 / 1728 / 613 | 0 / 8 / 0 | 0 / 27 / 0 | same | 0 / 697 / 0 | - | 80 mm shift alone: 0 / 36 / 0 |

- **Photos lost at .025:** all nine. **At .05:** four (three on foot, 0044384a right); five if vehicles are left out (30b0fa9f left too). In every photo less than half of the truth cells stay at .05. The plan stops a run when cut bands leave less than half; that spirit would apply here.
- **Height and turn cost the cells, not the lateness.** With time alone all six truck photos live at .025. 11 to 24% of the truck cells fail because the laser rings are too sparse to read a moved depth. A better reader could win back a part of these.

## 5. Leftover error of the photo's median [M]
Largest value, "perfect model / model with 10% scatter from cell to cell". Inside and outside = 40 random placements each that did not build the rule. Outside: 50 to 100 ms, 5 to 10 cm, 0.2 to 0.4 degrees; on foot 80 to 160 mm, 30 to 60 ms, 0.3 to 0.6 degrees.

| | all cells | kept at .025 | kept at .05 |
|---|---|---|---|
| Six truck photos, inside | .026 to .037 / .030 to .047 | .003 to .014 / .003 to .014 | .012 to .025 / .011 to .023 |
| Six truck photos, outside | .044 to .085 / .051 to .095 | .010 to .031 / .010 to .044 | .038 to .062 / .038 to .051 |
| Three photos on foot, inside | .049 to .127 / .039 to .145 | 8 cells only | 27 cells only |
| Three photos on foot, outside | .145 to .746 / .096 to .712 | - | - |

**Where the fault really was (judge's values), all cells, signed:**

| Photos | perfect model | 10% scatter | note |
|---|---|---|---|
| Trucks at +30, +20, 0 ms | -.001 to -.012 | -.004 to -.032 | -.004 to -.013 of the last is there without any move |
| Foot 1 | -.13 to -.16 | -.14 to -.17 | by a second, simpler reading -.06 to -.52: sign sure, size not |
| Foot 2 / Foot 3 | -.02 to -.03 / -.03 to -.07 | -.02 / -.01 to -.06 | second reading -.01 to -.03 / -.02 to -.03 |

On foot the stored truth is **too near**, for every model alike. That looks like a shared model error. **What moves the median when all truck cells stay (largest over the six photos, perfect model):** lateness 0 to 50 ms .015, height 5 cm .025, turn 0.2 degrees .019, all together .051. So lateness is not the main danger for the median; an unexplained common height is.

**Made-up scenes, exact truth, 8 of each** (largest over 8; format as above):

| Fault | all cells | kept .025 (cells, fewest) | kept .05 (cells, fewest) |
|---|---|---|---|
| Street, 2 m/s turning, 50 ms | .016 / .012 | .018 / .012 (338, 269) | .018 / .013 (569, 510) |
| Street, 16 m/s, 50 ms | .001 / .069 | .012 / .008 (210, 125) | .004 / .002 (429, 269) |
| Street, 25 m/s, 50 ms | .026 / .097 | .000 / .005 (200, 98) | .000 / .004 (405, 271) |
| Street, 25 m/s, 100 ms (**outside**) | .068 / .111 | .000 / .071 | .000 / .025 |
| Room / hall / open square, lens 80 mm ahead | .047, .034, .007 / .033, .024, .013 | .010, .021, .021 / .011, .019, .013 (36, 265, 862) | .042, .034, .016 / .033, .024, .012 (538, 1026, 916) |

- **The guard holds inside:** at most 3% of the kept street cells and 0.2% of those on foot were off by more than the limit + .005.
- **All kept cells can lean the same way:** slow turning, or a lens that sits ahead, leaves as much in the median as without the rule. Only the limit protects then, not the choice of cells.
- **Outside the envelope nothing is promised,** and nothing gives a warning. Made-up streets keep 26 to 43% at .025, real photos 3 to 12%. Real surfaces and sparse rings decide, not my made-up ones.

## 6. What it does to the question asked
| Truck cells, mean of six photos | all | kept .025 | kept .05 | only time, .025 |
|---|---|---|---|---|
| Road (level, near the ground) | 35% | **1%** | 40% | 53% |
| Upright surfaces | 13% | 55% | 25% | 13% |
| Broken surfaces, edges, leaves | 23% | 5% | 4% | 8% |
| On vehicles, left / right photos | 9 to 26% / 0 to 17% | **27 to 57%** / 3 to 22% | 22 to 23% / 1 to 16% | 9 to 18% / 1 to 10% |

- **At .025 the photo becomes facades and vehicles**, median distance 11 to 56 m instead of 5 to 15 m. The road is gone, and with it the plainest sign of size.
- **At .05 or with time alone it becomes a road test,** plus some facades. Trees, hedges and thin things leave.
- **On foot whole kinds of places vanish:** small rooms, machine rooms, corridors, every floor. Only halls and open squares could stay [E]. How many scored scenes those are is not known, and I did not look.
- **Vehicles:** the rule takes the world as still. An oncoming car at 14 m/s moves .7 m in 50 ms, 7% at 10 m [E]. The rule keeps such cells gladly.

**Is "no easier" kept?**

| Part | Direction |
|---|---|
| Part (b) of the ruler moves the cloud. The kept cells were chosen because moving does not matter, so (b) must read small and the .025 gate opens more easily (reasoned, not run) | **easier** |
| Cells where each model errs in its own way (edges, leaves, near things) leave | not known; could raise the likeness of the lines |
| Lowering the 173 cells, or choosing .05 or a smaller envelope because photos would be lost | **easier**, needs the owner |
| Fewer places and cells, wider intervals; on foot probably under 60 groups [G] | harder, or no run |

## 7. Advice to the owner
1. **Do not replace the truth by stable cells,** in either set.
2. **Use the envelope as a meter** (all cells stay). The nine photos already say: trucks .003 to .015 for time alone, .035 to .051 with height and turn; on foot .056 to .185 for 80 mm. These are largest values per photo, not tau. On foot they are far above .025. If other scenes are like this one, no choice of cells makes these files fit for the test.
3. If trucks go on, stable cells for **time alone at .025** may stand beside the main result as a second hurdle (both must hold). It keeps 33 to 60% of the truth cells and lowers what 0 to 50 ms do to the median from .011 to .037 down to .005 to .010 (10% scatter). It does **nothing** against height and tilt: .026 to .037 before, .026 to .035 after (perfect model).
4. Find the common 5 cm on the trucks first (a tilt of 0.21 degrees fits almost as well [Q]). It pushes every model the same way, and only a choice of cells that empties the photos removes it.

## 8. Open
- Three truck scenes and one walking scene cannot show how large the envelope must be. A photo 75 to 150 ms late moves the median by up to .040, with or without the rule for time.
- Not tested: mirrored points on wet roads, passers-by, a wrong scale of the cloud. The rule sees none of them (a wrong scale moves all cells alike).
- The effect on the likeness of the two lines was not measured. It would need model outputs on already exposed photos, and those may not choose the rule. If the rule is wanted, the prototype needs tests and a review.

**Programs and logs:** ilab3 `/freespace/local/$USER/claim1/fault/stable_truth/` and `/private/tmp/claude-501/s/926784174036/scratchpad/stable_truth/`: `st.py` (rule, SHA-256 begins 2d5cd717), `rule.py` (sections 4 to 6), `comp.py`, `narrow.py`, `late.py`, `made.py` (made-up scenes), `chk.py` (second reading), `kept.jpg` (which cells stay: green .025, yellow .05, red lost). `x6_truth.py` was imported unchanged (3bd7a748).
