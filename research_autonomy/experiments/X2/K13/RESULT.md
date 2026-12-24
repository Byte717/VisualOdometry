# K13, result (scored once, 2026-12-23 15:48 EST): KILL
**A stop sign taken as 30 inches wide does not give a photo's size error well enough to serve as a training label.** The size error read from the sign scatters by .136 (ln) around the laser's. PASS needed .08 or less; the kill line is .12. X2.4 is closed, no prototype.

Setup: part B only (part A not run, D60). Argoverse 2, 332 training drives, 176 signs on the list, MoGe-2 with the true focal given, laser as reference. `code/x2_sign.py` md5 `fa1e5fe9a3586ab778cd7eb7321af3c3`, reviewed and committed before the run. Masks md5 `d0d1fbdc...`, maps md5 `2e4bd836...`.

**Count (before any map):** 71 signs usable (60 needed), 33 fronts (20 needed). Removed: 102 without a mask that fits an octagon, 3 by the shape check.

| Mark | Needed | Found (71 signs) | Without the shape check (74) |
|---|---|---|---|
| Size: near 30 or 36 in | >= 80% | 80.3%, met (57 of 71) | 78.4%, not met |
| Size: spread and offset, 30 in pile | <= .04, <= .03 | .029, +.013 (61 signs), met | .029, +.012 |
| S: spread of r, all | <= .08 | **.136** | .136 |
| S: spread of r, fronts | <= .10 | **.149** | .147 |
| S: median of r | <= .05 | -.005, met | -.004 |
| Kill line, all | > .12 | **crossed** | crossed |

"Size class needed" does not apply: with the class taken from the laser the spread is still .133.

**How sure**
- The kill line itself is not crossed for certain: 95% interval of the spread .09 to .18, above .12 in 70% of redraws. Five signs differ by more than .20 (largest .61); without the five largest it is .085.
- The pass mark is missed either way: .085 and the robust spread .086 are also above .08.

**Why (lead's recount, report only)**
- The signs are close to their legal size (spread of the size part .08, much of it from the few larger signs).
- The larger part is the map: MoGe-2's scale at the sign differs from its scale over the whole photo by .128. One small object says little about the photo as a whole.
- MoGe-2's own size error over these photos spreads by .096. The label would be noisier than the error it should repair.

**What may be said:** US stop signs, one car data set, MoGe-2, focal known exactly. MoGe-2 was trained on Argoverse 2. Nothing about other objects or about focal lengths read from photo files.

**Recounted by the lead** with own code from the rows of each sign (`recount.py`, `results/x2/K13/recount.txt`): all marks identical.
