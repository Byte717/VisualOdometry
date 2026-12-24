# K13, amendment 2 (2026-12-23, rules written 14:34 EST, checks added 14:47 EST; no scored photo has been fetched)

**Status: a proposal that carries out `LEAD_RULING.md`. It holds only once the lead has read it, somebody who did not write it has checked it, and it is committed.** Until then no `main` step may run. No mark, no count limit (60 signs, 20 fronts) and no list order changes. Everything not named here stays as in Amendment 1.

## What changes
| | Amendment 1 | Now |
|---|---|---|
| **1. Part A** | Part B runs only after a PASS of part A | Part B runs without part A. Part A was not run (D60: the site's robots file forbids the address); it did not fail |
| **2. Aim** | Two points .15 m left and right of the box centre, in the plane of the plate | The same two points, **1.0 m higher**: centre + 1.0 m x up |
| **3. Shape check** | None | A sign goes if ln(fitted width / height) - ln(cos(turn) / cos(bearing)) is below **-.10**. Same limit for fronts and backs |
| **4. Missing value** | Not named | If the map, the laser S or r of a sign is not a finite number, the run stops before any score and names the sign. The lead decides |

- **Up** = the direction at right angles to the plate's level axis (the box's y axis), as near to the picture's vertical as that allows. The formula uses box position and facing only. The box size is not read, nor is any laser point.
- **Bearing** = angle between the camera axis and the line to the box centre, level part. **Turn** is the angle Amendment 1 already limits to 40 degrees.
- **Unchanged:** two points, SAM's three masks, "the largest mask with overlap of at least .90 that stays 3 px off the edge", the octagon, the laser distance. The check looks at that one mask. If the mask fails, the sign goes; no other mask is tried.
- **Reported beside the result:** how many signs the check removes, and all marks without it. Report only.
- **Order:** `fetch`, `masks`, `count`, `maps`, `scoreB`, each with the word `partA-not-run-D60`. Without the word the script stops. The word replaces the old check for a PASS of part A, and the result file says "part A not run, D60".

## What a verdict means now
- **PASS:** the chain from stop sign to size works on US stop signs with laser distance and exact focal. It opens **no prototype**; X2.4 stays parked.
- KILL, INCONCLUSIVE, SIZE CLASS NEEDED and NOT READ keep their meaning.

## Why
- **Aim.** The data set's box holds the plate and its post, so the box centre lies on the post. With the old aim 0 of 16 spare signs were usable. The test would have ended as NOT READ because of the aim, not because of the idea.
- **Shape check.** An ALL WAY plaque that touches the plate can end up in the same mask. In made-up signs with such a mask the size reads .15 to .19 too large in ln, which is the step from 30 to 36 inches (.182).

## What was seen on spare signs
All on the same 16 spare backs. Judged by octagon overlap, share of usable signs and pictures only.

| Aim above the box centre | Tried by | Usable of 16 | Allowed by the ruling? |
|---|---|---|---|
| 0 m (Amendment 1) | builder | 0 | - |
| .7 m | reviewer | 6 | yes |
| **1.0 m** | reviewer | **8** | **yes, chosen** |
| 1.2 m | reviewer | 6 | yes |
| .4, .7, 1.0, 1.3 and 1.6 m, largest of all 15 masks | run agent | 9 | doubtful: five aims, not one formula |
| One height per sign from laser points | run agent | 7 | no: uses laser points |

- **More than three rules are on record.** The ruling allows three. The reviewer's three came before it. The last two were written and started at 14:19 EST, within seconds of the ruling and before the run agent had read it (14:28). No rule was tried after that.
- **Why 1.0 m and not the list with 9:** it is one formula, and it leaves "two points, three masks" as written. Taking the largest of 15 masks also favours masks that are too large. One sign in 16 is no real difference.
- **In the pictures of the five-height run,** all 9 accepted octagons lie on the stop plate. Lost: 3 plates behind a wooden post, 1 behind a DO NOT ENTER sign, 3 others. **About half of the backs will be lost whatever the aim is.**
- **Sizes:** no size, S or map depth of a spare sign was printed or looked at. The reviewer did print how high the laser points of these signs lie above the box centre (median of the wide part .98 m, of the highest point 1.48 m). From that a careful reader could guess at a size. The choice does not use it. The script no longer keeps the size of a pilot sign.

## Does a mark get easier?
- **No mark and no limit moves.** But the count of 60 signs and 20 fronts is now reachable, which it was not with the old aim. That is the purpose of change 2.
- **The shape check can help a PASS:** it takes out signs that read too large. It uses no size, and a true 36 inch sign passes it like a 30 inch one. The result without it is printed beside.
- **Made-up test, all signs 30 inches, 30 of 100 masks merged with a plaque:** the check removes 30 of 30 merged masks and 0 of 70 clean ones. The spread of r falls from .073 to .029. Without the check this set also ends in PASS, but with 30 signs wrongly read as 36 inches. With a larger map error the reviewer's draws give SIZE CLASS NEEDED in 98%.
- **What the check cannot see:** a plate turned 39 degrees or more near the picture's middle. There the narrowest allowed octagon (.70) is not yet .10 below what the facing asks for. A merged mask then has to fail on overlap.
- The fit allows a ratio up to 1.05. Plates far to the side show up to 1.12, so a clean plate can fall up to .07 below its facing. That stays inside the limit.

## Checks on the changed script (`code/x2_sign.py`, md5 `fa1e5fe9a3586ab778cd7eb7321af3c3`)
| Check | Result |
|---|---|
| Full self test (A, aim, B, odds) | SELFTEST OK |
| New: points on made-up signs, plate .8 to 1.2 m above the box centre | old aim 0 of 200, new aim 200 of 200 |
| New: width / height of true plates against their facing, ln | -.030 to .000, limit -.10 |
| New: `scoreB` without the word; a second `scoreB`; a missing map value | stops in all three cases |
| 16 spare backs again, new aim | 8 usable; the shape check removes none (-.084 to +.071); all 8 octagons lie on the stop plate |
| Fronts, picture check only | 6 of 7 usable; all 6 octagons hold the whole plate with its white border, not the letters and not the 4-WAY plaque |
| MoGe-2 on 8 spare signs, timing only | 102 s on the CPU of ilab2, all values finite |

- **The fronts are not independent of the scored signs.** They are the 7 fronts that the 5 m rule removed and that come from another drive than the sign that was kept. They are mostly the same signs in other photos. They were fetched after the aim was fixed above, chose nothing, and no size was printed or kept.
- The seventh is lost because the sign hangs crooked near the ground, far below the points.
- One made-up case first failed: I had expected SIZE CLASS NEEDED without the shape check and got PASS. The expectation was wrong, not the script. The test now checks the spread and the wrongly read signs instead.
- **Not used:** a window of original pixels for SAM. The whole photo stays, and the unused code is out.
