# Raw ideas, angle "new sources of size in one photo" (X12, Stage C)

2026-12-23, finished. Reading, web search and small sums only. No model was run, no data fetched, no stored result opened beyond the reports named here.
Marks: **[here]** measured in this repository, **[paper]** reported by others, **[sum]** my arithmetic or simulation, **[guess]** my judgement.

## Answer
**I found no new source of size that would make a model better on ordinary photos.** Every physical cue is too weak, too rare, or already tested here. One idea is left. It does not improve a model. It gives a cheap *truth* for far indoor rooms, where the project has no test set with enough places.

## Why small rulers cannot carry the goal
A thing of exactly known size fixes the scale only at its own spot. The rest of the photo then depends on the model's shape.
- One perfect distance in the picture centre leaves a spread of .080 (ln) for the whole photo [here, R3 weak-supervision-1, ensemble with true lens, ARKit and ETH3D rooms; the result flipped with window size].
- A stop sign of known size leaves .136, of which .128 is sign against whole photo [here, K13, MoGe-2 with true lens].
- MoGe-2 with the true lens has a mean size error of .094 on seven sets [paper, DIMED], a spread of about .118 if errors are bell-shaped [sum].
- So a ruler read *without any error*, and independent of the model, cuts the error by 26 to 44% on photos that show one. If 12% of photos do, that is **3 to 5% overall**; at 5% of photos, 1 to 2% [sum, upper limit].

This closes exact products, plates, signs, printed sizes and plants together as test-time inputs. A useful ruler must run through the whole photo and come in one size.

## Idea 1. Office ceilings as the ruler for far rooms (a test truth, not an input)

**Claim.** Suspended ceiling grids have almost one size everywhere and run through the whole room, so ordinary open photos can show how wrong depth models are in far rooms, over 100 or more buildings, without a laser.

**Why it should work**
- *One size.* The grid step is 600 mm in metric countries and 24 inch (610 mm) in the US; 625 mm also exists, and long panels are double [maker's and dealers' pages, search summaries only]. 600 against 610 is 1.6%, against 625 it is 4.1% [sum]. Floor tiles come in a dozen sizes, some only 10% apart.
- *It spans the photo.* At 10 m one cell is 48 px wide in a 1,024 px photo and 188 px in a 4,000 px photo [sum, 65 degree lens].
- *No lens needed.* Square cells fix lens, camera height and distance together. In made-up photos with 20 marked corners, distances from 1 to 20 m came out within .3%; with the picture cropped 5% off centre, within 2 to 3.5% (rms) [sum, 10 to 60 photos per case, fit started near the truth, no lens curve].
- *The main number does not even need the size.* How the error changes from 2-5 m to 10-20 m in one photo is the same for 600, 610 or 625 mm.
- *Worked example.* If a model's own 3D map makes a cell .48 m wide at 15 m and .60 m at 3 m, it is 20% too near at 15 m (ln .48/.60 = -.22) and right at 3 m.

**What it would answer**
1. E61: no open set has enough far rooms (about 14 sites; the project's rule asks for 70).
2. The untested "range compression" guess of the ideas file (predicted size grows only as true size to the power .52). *Caution:* a careful guesser also pulls towards the middle, so the test must regress true on predicted, where a well-set model has slope 1.
3. Lens or size? The grid also gives the lens, so each photo can be scored with and without it.

**Nearest published work**
- SpatialArena, [2611.32816](https://arxiv.org/abs/2611.32816): beyond 20 m all ten models are too near, but on 30 scenes, indoor and outdoor mixed, after a scale and shift per image (as checked in LITERATURE.md). Here: raw metres, many buildings.
- MAGE, [2612.17342](https://arxiv.org/abs/2612.17342): known objects as *training labels*. The rulers I saw named are laptop, monitor, car, person, desk and the like; no ceilings in the part read (about two thirds). It is tested on seven captured sets.
- MetricScenes / WildMoGe, [2606.02379](https://arxiv.org/abs/2606.02379): metres for web photos from geotags and stereo.
- Four searches found nobody using ceiling grids as truth for depth models. That is weak evidence.

**Nearest ideas here**
- K13, stop sign (KILL): one small object, used as a label for the whole photo. Here 50 to 200 corners from near to far, each scored at its own place.
- X2.11 / K18 and R3 physics-3 (tiles, bricks, panels as a hint for the model): stopped before scoring, not negative. Their own estimate was .5 to 1.7% gain. Here nothing is fed to a model, and only the one kind with a single size is used.

**Kill test, in order**
1. *Is it a standard part?* NYUv2 test photos and their depth (exposed; should be on the cluster, I did not look). Mark the photos with a grid; 3 of 55 dev photos had one [here, K18 step 0], so about 36 of 654. Measure the step in the true depth. **KILL** if under 80% of rooms lie within 3% of 600, 610 or 625 mm (or double). A wrong step lands there 26% of the time; 7 of 8 rooms by luck: .05% [sum]. Under 8 rooms: not readable. *About 3 hours of one agent, CPU only.*
2. *Is there supply?* 300 random open-licence photos. **KILL** if fewer than 100 buildings with 10 m or more of visible grid are to be expected. Ten Wikimedia Commons categories (classrooms, laboratories, dropped ceilings, libraries, hospitals and so on) hold 2,352 files directly, more in subcategories [counted today; how many show a usable grid is unknown]. *About 3 hours, under 1 GB, needs the owner's yes for the download.*
3. *Is there a finding?* Marks fixed first. 100 or more buildings, eight models, under 1 GPU hour [guess]. With 100 buildings the 95% interval of a mean is about +/-.03 to .04 [sum]. **No finding** if the change of error from near to far is under .05 for most models.

**Weak points**
- The grid is itself a size cue. Rooms without it may be worse, so the result is a lower limit for far rooms, not an average.
- It scores ceiling points only.
- Lens curve must be fitted or such photos dropped. Hand marks need two readers.
- Showing an error is not repairing it.

**Honest odds [guess].** Step 1 passes 75%, step 2 50%, a clear finding after both 55%, so about 20% for a clear result. A paper on this alone: 5 to 8%. A better model from it: 1%.

**At best.** The first raw-metre far-room test over 100 or more buildings, a verdict on range compression, and a target for training that matters. It can also be repeated on new photos at any time.

## By-product for E28 (not counted as an idea)
E28_trace.md says the DIODE focal needs the 2.77 GB download. Maybe not:
- `code/prep_mogeeval.py` writes photo, depth and camera for each panel photo, and the dev half has 30 DIODE photos, 6 marked as tile or paving (scenes 22 and 24). If those files are still on the cluster, a square test needs no download, about 1 CPU hour.
- With axis depth, a wrong focal stretches the scene sideways by 1.49. Flat planes stay flat, so **the plane-curvature test alone cannot see the focal**; it only tells axis from ray. Right angles can: a paving corner seen on the diagonal comes out at 112 or 68 degrees instead of 90 [sum]. So "Check C" (right-angled corners) is not redundant with the curvature test. The rotation check also sees the focal.
- Do not use bricks: a US course of 67.7 mm times 1.49 is 100.9 mm, and 4 inch (101.6 mm) courses exist [memory].

## Looked at and dropped
| Cue | Why not |
|---|---|
| Blur, haze, flash light and flash shadow, sun shadows, drops, ripples, grain, thin beams, rain, sound, free fall | already judged here (K6, K7, X1.17, X2.14 to X2.17, X10); I found no reason to reopen one |
| One perfect distance or object per photo, as a limit | was my second idea; R3 weak-supervision-1 step 1 and K13 already measured it |
| Light spreading inside skin, marble, wax (1 to 3 mm [memory]) | 3 mm at 3 m is .8 px at network size [sum]; rare |
| Falling water with the shutter time from the file | height goes with the square of the streak, so 10% reading error is 20% in size; fountains only |
| Curve of the Earth at the sea horizon | dip is .0007 rad for a camera at 1.6 m, .6 px [sum] |
| Own phone in a mirror, its model known from the file | exact, but one small ruler, and it needs a mirror and file data |
| Printed sizes (clearance signs, screen inches) | exact, rare, one small ruler |
| Stairs (two risers + one tread is about .63 m) | already held here as too rare; no new reason |
| Railing gaps | the rule sets a largest gap, not a size |
| Unseen lamp from its soft shadow | gives lamp size in relative units, and lamps range from 3 cm to over 1 m |

## Limits of this search
- Panel sizes, SpatialArena and MetricScenes were not opened in full by me. Japan's grid size is not confirmed.
- The simulation script is in the session scratch folder only: `/private/tmp/claude-501/s/926784174036/scratchpad/grid_sim.py`.
- The shared Python environment named in AGENTS.md is not at that path on this Mac; I used plain Python without packages.
