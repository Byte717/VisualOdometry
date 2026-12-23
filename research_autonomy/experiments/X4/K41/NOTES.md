# K41 notes, written before any real number (2026-12-23)

Rules: `AMENDMENT_1.md` (it rules), then X4.4 in `context/driver/X4_ideas.md`. Script: `code/x4_supply.py`. Objects and paste geometry are imported from `code/x1_size.py` (K2), nothing is copied from it.
**Status: built and self-tested on made-up rooms. No real photo, object or place has been counted.** The photos and K2's work folder are only on the cluster, and its login is closed.
No depth model is loaded or run. The only network that runs is K2's detector (`search`).
**One model number is touched:** the C1 filter, which the amendment asks for, drops training frames by MoGe-2's stored error in C1's index files (`train_c1.load`). It is used for nothing else and is never printed.

## Commands, in order (all on ilab1, where the photos are)

First copy the current `code/x4_supply.py` and `code/x1_size.py` to `$VO/code/ra`. K2's folder is read only; K41 writes to its own.

```
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; . $VO/env/bin/activate; cd $VO/code/ra
find /freespace/local/$USER/x1 -maxdepth 4 -name objects.jsonl        # shows K2's work folder
K2=<that folder>; W=/freespace/local/$USER/x4/K41; mkdir -p $W $VO/results/x4/K41
1  python x4_supply.py selftest /freespace/local/$USER/x4/K41_self 16
2  sbatch -w ilab1 -t 01:30:00 -J x4_K41 gpu.sbatch python x4_supply.py search $K2 $W/full
3  nohup python x4_supply.py place $K2 $W/full 16 > $W/place.log 2>&1 &
4  python x4_supply.py count $W/full $VO/results/x4/K41/result.json | tee $W/count.log
5  cp $W/full/{cuts,hosts,places}.jsonl $W/full/look.jpg $W/place.log $W/count.log $VO/results/x4/K41/
```

| Step | Where | Time | Memory |
|---|---|---|---|
| 1 selftest | CPU | 2 to 5 min (guess; the light version takes 26 to 35 s on the Mac) | below 10 GB |
| 2 search | 1 GPU | about .31 h for about 2,500 photos at K2's .45 s (the judge's numbers), plus loading | as K2: fits the 24 GB of `gpu.sbatch` |
| 3 place | CPU, 16 processes | 10 to 40 min | below 10 GB |
| 4 count | CPU | seconds | below 1 GB |

- The time of step 3 is an estimate. Measured on the Mac: .36 s to find the floor points of a photo, .6 ms for a place that is refused, 9 ms for a place that is accepted. The number of photos that will be tried is not known.
- The memory of steps 1 and 3 is estimated from .47 GB for one process. Disk use is not measured; I expect under 2 GB.
- Steps 1 and 4 run in the foreground. Steps 2 and 3 go on after a logout.
- Step 2 can be started again after a stop. Step 3 writes its lists only at the end and gives the same lists again if it broke before. Once `places.jsonl` exists it refuses to run.
- **Before step 4, look at `look.jpg`** (24 places: host, picture, pixel sets in green). If places look wrong, tell the lead; change nothing after the count.

## Choices the text leaves open

**Objects**
1. K2's folder must hold exactly 3,945 searched photos and 468 objects (K2's notes), else the script stops. So a pilot folder cannot be taken by mistake.
2. *Not yet searched* = train frames of the three families (role `train`, full view, C1 filter; PanoInfinigen indoor only) that are not in K2's list. Frames too small for the canvas are counted but not searched, because their objects could never pass the second-copy rule.
3. No smallest class: K2 used only words with 15 objects; here all 16 words count.
4. *Shrunken mask*: K2's mask, shrunk by 1.5% of the object's height (at least 3 px), where depth is measured. All other mask pixels take the depth of the nearest pixel of it. Z_A is the depth of the floor plane at the object's foot, as in K2.
5. *Second copy*: on K1's canvas of the object's own photo, by all the placing rules below, K2's visibility limit too. Every floor point is tried, in random order; the first valid one is kept. The original must lie fully on that canvas.
6. *One object in two frames*: K2's test (same word, same place, heights within 5%, another frame), over both searches. It runs **after** the second-copy rule, so a frame without room does not block a frame with room.

**Placing**
7. Candidates are K2's level floor points: every 7 rows and 14 columns, measured depth at the point. At most 60 random points are tried for one object in one host. K2 tried 12, but the new .15 rule refuses many more, and a low limit would hide places that exist.
8. "Covered" = more than half of the pixel. The 50% and the 1% are read as in K2. The .15 is the median over the covered, known pixels above the object's lowest 20%.
9. If the resized object would be larger than in its photo, the point is refused. K2 asked this for a 1.41 times larger object too; here there is only one size.

**Pixel sets (30 known samples each)**
10. Samples are counted at every second pixel in both directions, as K1 reads them. This is about four times stricter than counting every pixel.
11. *in*: pixels fully inside the shrunken mask. *band*: more than 7 and up to 42 px from any pixel the object touches (rows and columns, as K2's 7 px), above the lowest 20%. *foot*: a circle of 42 px in the untouched host, depth within 5% of Z_T, pixels under the object included. *out*: more than 7 px away.
12. Host: all four sets. Own photo: *in*, *band*, *out*, for the original and for the copy. For the copy, the original and 7 px around it are left out of the band.

**Hosts**
13. Five families as in K1 and K2; MetricScenes hosts from its photo part only. K1's canvas; photos too small for it are refused. K1's demand for 12 valid tiles is dropped, since there are no tiles.
14. In turn: each family takes its next photo (K1's hash order) in which an object fits. A site whose photo fails may offer another one. When a family has 120 hosts or no photos left, the others go on.
15. Which object: K2's order (word with the fewest pictures so far, then least used, then hash). The second round starts when all hosts have one object.
16. The second object is a second *picture* of the same untouched host, not a second object in one picture. Its place may overlap the first. It comes from another place than the first. It counts as a use.
17. The second copy in the own photo does not count as a use.
18. K2's hosts and pilot sites may be hosts here too.

**Count**
19. PASS: at least 240 hosts, at least 40 in each of 3 families, PanoInfinigen one of them. A host is a photo with at least one valid object. Else STOP.
20. `count` first checks the list again without the placing code: roles, place, real or rendered, uses, sites, cap, size, depth, step, samples. A broken list stops the count; that is a fault, not a verdict.
21. *Refusals*: for a photo in which nothing fits, the rule that its best try reached last. "Every fitting object used up" is counted apart: many of these would mean that the limit of 3 uses, not the photos, drives a STOP.
22. *Floor depth and viewing row*: for each photo the median over its level floor points. "Without" = tried, has a level floor, got no object. Photos without a floor have no such number and are only counted.
23. *Up to six objects*: the first object of the list, then others in hash order, 7 px apart, each from another place. **The limit of 3 uses is not applied here**, because the question is how much room a host has. With the limit the share would be smaller or equal. The median host is the plain median over all hosts.

## What K1b finds in the output

Node-local, so K1b must run on ilab1 or copy the folder first.

| File | Content |
|---|---|
| `places.jsonl` | One line a picture: host photo (`p`, family, site, role), object, `rank` 1 or 2, foot point `at`, scale `s`, Z_T, Z_A, canvas focal and size, true step, covered share, samples a set, family and place of the donor |
| `cuts.jsonl` | One line an object; `why` is empty for usable ones. `own` = its place in its own photo (arms 0 and 1), `copy` = the second copy (arm 2) |
| `cut/<key>.npz` | Colours, mask, shrunken mask, depth of the object |
| `hosts.jsonl` | One line a tried photo, with its refusal and the numbers for the tables |

- `load(line)` opens the canvas, `picture(canvas, object, arrays, place)` returns the picture, the true depth and the pixel sets of K1b. The same code made and checked the places.
- Arm 5: a line of `places.jsonl`. K1b's text says one object a picture, so both ranks can be used; arm 8 needs rank 1 only.
- Arm 2: pass the original as `skip` (`grown` of its cover), so that the band leaves it out.
- Not made here: arm 8's random places, the look gap, the relief, any statistic.

## Self test

`python x4_supply.py selftest <scratch dir>`: passed on the Mac, one process, 26 s, .47 GB. Script md5 `b81396089addf8e0e93863ce939a797e`. It empties only its own subfolder `x4_supply_selftest`.

| Part | Known answer | Found |
|---|---|---|
| Each placing rule just inside and just outside its limit (13 pairs) | taken, refused by the named rule | same |
| Pixel sets | plain square masks and a plain loop | same |
| Dealing: turns, one or two hosts a site, 3 uses, cap 120, second object from another place, rarest word first, hash order | by hand | same |
| Marks: 240 and 239, 40 and 39, without PanoInfinigen | by hand | same |
| Whole path, 40 made-up photos: hosts by family | ARKitScenes 3, Hypersim 3, MetricScenes 2, PanoInfinigen 4, TartanAir 3 | same |
| The same: refusals | wall close behind: step; wall only: no floor; small photo | same |
| The same: objects | 9 usable, 3 without room for a copy, 1 seen in two frames | same |
| Every placed picture against the same board drawn straight into the room | foot, height, width within 3 px; depth within 1% | same |
| Gate and stop sites, K2's folder | never used; unchanged | same |

**Would it notice a fault?** 20 faults were put into a copy, one at a time (focal ratio turned round, new depth not shifted, limit of 7 px off by one, 4 uses, real mixed with rendered, K2's photos searched again, and so on). The first version missed 3: samples counted at every pixel, the lowest 20% not left out, the second TartanAir host lost. I added a test for each. Now all 20 are caught. After that only small things changed: where the self test writes, its check that K2's folder stays the same, and the order in which `place` writes its files. The self test was run again, the 20 faults were not.

## Must run first on the cluster
- `selftest <dir> 16`: the 16 processes. It makes the lists with 1 and with 16 processes and compares them.
- The real detector through this script (`search`); in the self test a stand-in gives the masks.
- Everything on real files: the index files, K2's folder with its 3,945 photos and 468 objects, sensor depth with holes, real tilted floors. The made-up floors are level and their depth has no holes.
- Real run times and memory.

## Limits
- An object that got two different words in two frames is counted twice (K2's test compares the word).
- Dealing in turn does not look for the largest possible number of hosts. If STOP comes with many "used up" photos, a cleverer order might find more. The amendment fixes "in turn", so this stays.
- A PASS says that the places obey the depth rules. Light, shadow and sharpness are not checked.
- All rules read the depth files as they are. A wrong floor in a depth file gives a wrong place.

## Added by the lead after the review, before any count (13:13 EST)
Script reviewed, nothing blocking: `code/x4_supply.py`, md5 b81396089addf8e0e93863ce939a797e, with `code/x1_size.py`, md5 7b1e1ceb1f5889abe3991add5f109524.
- **Look at `look.jpg` before opening `place.log`**, because the log prints the number of hosts. If a fault forces a second placing, the result says so.
- **RESULT.md must say:** PASS shows only that valid places exist in photos with a visible level floor; STOP does not test the idea; K41 and K1b are explanation only (D44).
- A result counts only if the last line of `count` starts with VERDICT.
- Copy the folder `cut/` to the results folder too, after checking its size. K1b cannot load the objects without it.
- **Limits:** an object measured at two heights more than 5% apart counts as two (at most 37 of 387 in K2's list). MetricScenes hosts come from both source folders. Sixty random places are tried for each object and host; if the result is a narrow STOP, this limit is named beside it.
- If "every fitting object used up" is frequent, split those photos off before comparing "with" and "without" an object.
- **K1b leaves out K1's 40 pilot hosts** (`experiments/X1/K1/RESULT.md`).

## First run on the cluster: a fault in the self-test, corrected by the lead before any count (2026-12-23 13:56 EST)
- The self-test stopped with "depends on the number of processes" (1 against 16 processes). The search was not submitted.
- **Cause: the comparison, not the method.** `cuts.jsonl` holds the name of its own output folder in `dir`, without a slash at the end. The check only removed `k411/` with the slash, so the two folder names counted as a difference. The Mac test ran with one process, where this check is skipped.
- **Shown on the two saved outputs:** `hosts.jsonl` and `places.jsonl` identical line by line; `cuts.jsonl` identical once the folder name is replaced; all 10 cut pictures identical (checksums).
- One line of the self-test is changed. No rule, mark or line of the method is touched. New md5 of `code/x4_supply.py`: 4f26c3ea50ece4f9fb0e8a63006e0ced. The whole self-test is run again before the search.

## The lead's look at `look.jpg` (14:25 EST, before `place.log` was opened and before the count)
24 places seen (the sheet of the run, not chosen by hand).
- **Geometry: no fault seen.** Objects stand at the foot point, scale and depth fit the room, the green zones lie where the text puts them.
- **Two objects are only parts:** the backrest of a chair (ARKitScenes) and a lamp shade without its stand (Hypersim). The detector's outline is accepted as the object.
- **About three stand on a raised level surface,** not on the floor: a counter, a bed head, probably a table. The rule asks for a level surface with measured depth, not for the floor of the room.
- **Two look unnatural in light** (a black toilet, a pale bench). No colour change is made, as ruled.
- Depth and size are right in these cases too, so **nothing is changed**. RESULT.md must say that "valid place" means valid geometry, not a natural picture.
