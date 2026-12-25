# Wanderland dry-run scene: cause of the misfit, from pictures and geometry only

**Answer. No fault found in our program. The misfit is in the makers' data.** The given places of the left camera
are off by one constant amount in the camera's own axes: the real camera sits about 6 cm from the given place
(2-3 cm to the right, 5 cm higher, 2 cm further back). The photos also seem to be taken about 0.02 s after their pose.
- One shift for all three photos brings the misfit from 39 px to 9.5 px; with one moment added, to 6.8 px.
- The makers painted their cloud with the same error: border lines painted on the cloud lie beside the cloud's own
  edges, on the same side as in our drawings and by a similar amount. So our program reads the files as they do.
- This is NOT a repair. The numbers are fitted. They may be used only if the makers' documents give such a link
  between camera and laser. I did not see any documents.
- How sure: the shift is well measured (three photos). The same error in the paint is measured on two photos and visible
  by eye. WHY the place is off is not known.

All pixels are in straightened views with focal length 900 px; in the 65-degree cut they are 1.32 times larger.

## 1. Pairs
`walk_eyes_pairs.csv`, 122 rows on 75 things (35, 27, 13 per photo), 0.4 to 11.4 m, from 94 deg left to 78 deg right,
35 deg down to 81 deg up; 40 rows lie inside the cut. Photo 3 has nothing farther than 1.5 m.
sha256 `ccb8d58a03644d3a210f9f7b5b3602414fb11c94f5893585a8893475260cca37`, taken 21:33:44, first fit 21:34 or later.
- Before the hash I had seen the misfit of a few things at the given pose and suspected the camera place; no fit was run.
- **Seven rows are tied to the wrong thing** (seen after the first fit, then checked in the pictures; file unchanged):
  120a, 120b, 121, 122a, 122b (photo 1: the line read is the pillar's near OUTER corner, not the inner one) and
  214, 215 (photo 2: the nearer of two boxes on the wall, not the farther one). The table leaves them out. With the
  right partners for five of them (122a, 122b stay out: two candidate edges) the results are the same (shift 9.2 px,
  shift and moment 6.7 px). With the list exactly as hashed the shift still wins: 28.9 px against 34 to 44 px for turn,
  lens values and cloud scale, median 8.5 px against 18 to 28 px.

## 2. Each explanation alone, ONE value for all three photos
Misfit = root mean square in px, 143 numbers. "Left out" = each thing foretold by a fit without it.

| explanation | free values | all | photo 1 / 2 / 3 | left out |
|---|---|---|---|---|
| nothing | 0 | 38.8 | 32.6 / 29.3 / 55.8 | - |
| another moment | 1 | 38.7 | 32.6 / 30.5 / 54.6 | 38.9 |
| focal length | 1 | 37.1 | 32.6 / 29.6 / 50.8 | 37.3 |
| picture centre | 2 | 29.2 | 24.4 / 21.5 / 42.4 | 29.6 |
| lens curve (k1, k2) | 2 | 37.7 | 32.5 / 29.2 / 53.0 | 38.0 |
| all five lens values | 5 | 27.0 | 24.6 / 22.4 / 35.3 | 28.0 |
| scale of the cloud | 1 | 33.2 | 32.3 / 32.8 / 35.1 | 33.6 |
| turn of the camera | 3 | 30.4 | 26.9 / 20.7 / 43.8 | 31.1 |
| shift, constant in the cloud's frame | 3 | 25.0 | 23.6 / 28.1 / 22.6 | 26.4 |
| **shift, constant in the camera's frame** | 3 | **9.5** | 6.1 / 11.2 / 11.2 | 9.9 |
| the same, only along the line to the cloud's origin | 1 | 9.4 | 5.6 / 11.0 / 11.5 | 9.6 |
| camera shift and turn | 6 | 8.7 | 7.7 / 9.7 / 8.8 | 9.2 |
| **camera shift and one moment** | 4 | **6.8** | 5.9 / 6.6 / 8.3 | 7.2 |
| own shift and turn for every photo | 18 | 5.9 | 4.8 / 6.6 / 6.4 | 5.6 / 9.7 / 13.6 |

With "shift and moment" the misfit is 1.5 times the guessed errors of the pairs, with 18 values 1.0 times.
Set values, nothing fitted (photo 1 / 2 / 3, px):
- Motion. Photo 1 seems to be taken at rest, so no motion step can change its 32.6 px. Photos 2 and 3:
  one step of 53 ms back 32.9 / 65.8, half back 28.3 / 60.8, half on 35.4 / 51.0, one on 44.6 / 46.2, two on 66.9 / 36.9.
- Distance from the device's starting place (= origin of the cloud, my guess) to the camera, 9.1 cm as given:
  half of it 8.3 / 10.1 / 21.4; none 18.9 / 23.4 / 19.2; double 88 / 77 / 128; other sign 66 / 72 / 90.
- Place of the right camera instead of the left: 49.9 / 38.7 / 33.5. One axis of that distance mirrored: best case
  33.6 / 28.3 / 43.9. Two axes swapped: 36.7 / 32.7 / 50.0.

## 3. One set of values for all photos?
**In the camera's frame: yes, within 1 to 2 cm.** (x right, y down, z forward; cm)

| fit | x | y | z |
|---|---|---|---|
| photo 1 alone, shift | +2.1 +- 0.2 | -5.0 +- 0.1 | -1.6 +- 0.2 |
| photo 2 alone, shift and turn | +1.7 +- 0.5 | -6.6 +- 0.3 | -1.7 +- 0.3 |
| photo 3 alone, shift and turn | +2.5 +- 0.4 | -5.2 +- 0.7 | -2.8 +- 0.5 |
| all, shift | +2.2 +- 0.2 | -5.2 +- 0.2 | -2.5 +- 0.3 |
| all, shift and one moment | +2.7 +- 0.1 | -5.3 +- 0.1 | -1.8 +- 0.2 |

- Shift from two photos foretells the third: 10.9 / 13.2 / 24.1 px; with one moment (speed from the next pose)
  7.8 / 9.2 / 11.3 px.
- In the cloud's frame: no. Two photos foretell the third with 42 / 41 / 59 px, worse than no shift at all.
- In the device's frame: the same as the camera's frame, because the camera is fixed to the device.
- In time: photos 2 and 3 fitted apart want +23 +- 2 and +18 +- 5 ms (speed from the next pose) or +17 +- 1 and
  +37 +- 9 ms (speed from the right camera's pose 53 ms earlier). So about +0.02 s, two photos only, uncertain by
  0.01 s. It is far from the 53 ms between the left and right stamps.
- The turns left over are small: 0.2, 0.7 and 0.7 deg. Without a turn or a moment photo 2 alone wants x = -0.8 +- 0.5 cm.
- The shift points within 4 deg of the line from the camera to the cloud's origin and covers 0.68 +- 0.02 of it
  (0.67 to 0.70 with a moment). So the given distance looks about three times too long. I know no simple slip that gives this
  share; one half is clearly worse in photo 3 (21 px).
- One common value normally points to a wrong assumption. Here the makers' own cloud shows the same one (section 4).

## 4. Test with the makers' paint (no hand-read pair needed for the paint)
The cloud carries colours taken from the photos. If our reading were wrong, painted lines would lie ON the cloud's edges.
They lie beside them (place across the edge, px, seen from the given pose):

| thing | laser edge | line in the photo | line painted on the cloud |
|---|---|---|---|
| photo 3, step of the wall, outer corner | 0 | -57 | -50 |
| photo 3, wall and step, inner corner | 0 | -40 | -44 and -21 (two copies) |
| photo 3, left wall meets floor | 0 | +55 | +29 to +40 |
| photo 1, tank block, right border | 0 | -13 | -25 |
| photo 1, tank block, bottom line | 0 | +34 | +13 |
| photo 2, wall meets floor, near and middle | 0 | -2, +3 | 0, +5 |

- Painted lines come in several copies, as expected from several photos with a wrong camera place. In photo 1 they are
  faint. No clear painted line, so no answer: top border of the block (by eye about +30 to +50, photo +41), two wood corners.
- Fine colour pattern of things nearer than 1.2 m: agrees best with the photo at the GIVEN camera place, within 5 mm
  (7 of 9 views, likeness 0.11 to 0.19, against 0.03 or less at the shifted place). Weak, but smooth and repeated.
- No help: no point carries exact photo values; from 1.2 to 2.5 m the likeness is mixed (one view prefers the shifted
  place, on a wall with repeating slats).

## 5. Ruled out
Lens reading (our straightening equals the makers' own straightened pictures within 0.3 px at focal length 400),
a slip between `images.bin` and `transforms.json` (440 poses agree), focal length, centre, lens curve, turn, cloud scale,
right camera taken for left, mirrored or swapped axes, a moved cloud, another moment as the ONLY cause.
Separate and harmless here: the yes/no line "upright" in x6_truth.py has the wrong sign for this dataset.

## 6. What the pairs cannot tell apart
- A wrong place of the camera on the device and a wrong place of the laser on the device: the same picture.
- The late moment, a small turn, a camera that reads its rows one after another, and errors of the poses in between.
- Whether the shift holds for the whole walk or for other scenes: three photos of one scene, two of them 8 s apart.
- Shift and picture centre trade against each other: with a free centre the shift becomes (3.9, -6.1, -1.6) cm.
- Things nearer than 0.7 m are smeared by 5 to 15 mm in the cloud; that alone gives 5 to 20 px there.
- Not used: the black case under the device in photo 1 (probably moved after the photo).

## 7. Question for the reader of the documents
Do the makers give a link from laser to left camera? In camera axes the given one is (3.3, -7.8, -3.2) cm; the photos want
about (0.6, -2.4, -1.4) cm, +- 0.5 cm. Do they state an offset between photo stamp and exposure?

Scripts and pictures: `/private/tmp/claude-501/s/926784174036/scratchpad/walk_eyes/` (tri1.png, tri4.png show section 4)
and on ilab3 `/freespace/local/$USER/claim1/fault/walk_eyes/`.
