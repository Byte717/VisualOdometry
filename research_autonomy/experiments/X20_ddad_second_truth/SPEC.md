# X20: does the laser depth of DDAD fit its photos, judged by the car's own motion?
2026-12-24. Approved by the team lead (D146): first step only, 8 scenes. No depth model, no GPU, exposed set. Written before any DDAD file was fetched for this test. Background: `STEP0.md`. What the review changed: `REVIEW.md`.

## Terms
- **The two lines:** two averages of depth models in the paper's Table 4. V is the mean variance of their errors from place to place; c_place is the share of V that both have in common. On DDAD V = .00234 and c_place = .49.
- **S = .034:** if the laser's own error scattered this much from place to place, it would alone give all of c_place (S squared / V = .49). Half of c_place needs .0239.
- **Motion depth:** depth found from the parallax between two photos of the moving car.
- **d** = ln(laser depth / motion depth). With t the laser's error and m the motion depth's error, d = t - m.
- **Registration only:** the makers do not say where the driven distances come from. If they come from the laser, a wrong laser range cannot be seen here. Seen are: laser and photo that do not fit, wrong timing, laser points of hidden things. Every result carries this label.

## 1. Question
How large is the scatter of the filed laser depth's own error from scene to scene on DDAD? X14 could not judge DDAD; TB1 stayed open there.

## 2. Idea
The same camera's photos shortly before and after are searched for the same spots. From outside come only the lens and the distance driven (pose file). Turn and direction are found in the photos. The laser only says at which pixels to look.

## 3. Scenes, photos, neighbours (`choose.py`, frozen; uses names and the pose file only)
- **Hash of a text:** first 12 hex digits of its sha256, as a number.
- **Camera or car places?** At one time step two cameras are apart by their mounts (camera places) or at the same spot (car places). One decision for all; car places are moved to the camera with the mount.
- **Our photo number** counts the time steps of the set's own validation list (50 scenes, 3,950 steps) from 0. Gate 1 checks this.
- **Scenes:** rising hash of "X20 scene " + folder name. A scene counts if at least 5 of our photos in it have a neighbour. The first 8. Scenes passed over are listed.
- **Photos:** all Table 4 photos of these scenes, at most 20 each by rising hash of "X20 photo " + id.
- **Neighbours:** same camera; on each side the frames nearest to 1.5, 4 and 10 m straight distance, if within 40% of it. Up to 6.
- **Truth:** the depth file as filed for Table 4, nothing removed.

## 4. Measuring one photo (`motion.py`, `run.py`)
1. **Pixels:** measured pixels sorted by row, cut into 5 equal parts, 120 drawn from each (random start: hash of "X20 points " + id).
2. **Turn and direction** from SIFT points (up to 6,000; ratio .8; one partner each). Pairs that move less than 1 pixel are left out, because they are fixed to the car. Robust fit at 1 pixel, then least squares on pairs within 1.5 pixels; at least 100 needed. The pose file only guards: a neighbour whose direction differs by more than 5 degrees or whose turn differs by more than .5 is dropped.
3. **Search** along the line of possible places, parallax 1 to 35 degrees, at 1/4, 1/2 and full size (patches of 9, 11 and 15 pixels), with three slopes of the surface: facing the camera, ground, along the road.
4. **Which pixels may score:** parallax between **2 and 20 degrees**, depth 2.5 to 150 m, correlation of the patches at least .85 and at least .05 above the other two best places of the coarse search. The parallax is that of the motion depth, never of the laser. So pixels near the point the car drives towards are out.
5. **Value of a half** (neighbours before; neighbours after): a pixel takes its depth from the farthest neighbour that accepted it. Then the weighted median of d; each pixel weighs 1 / (scoring pixels in its fifth). A fifth with fewer than 5 is left out. Needs 3 fifths and 50 pixels.
6. **Value of a photo:** mean of its halves; one half is enough. **Value of a scene:** median of its usable photos, at least 3. The median, because one truck driving alongside can spoil a photo by a factor of 3. The scatter of the scene means is printed too.

## 5. Gates
| | Gate | Needed | If it fails |
|---|---|---|---|
| 1 | Right photo (a photo that fails is not usable): original against filed photo, mean difference at most 3 grey levels; focal lengths and horizontal centre within 1 pixel | 95% of photos | "files do not fit; nothing measured" |
| 2 | Turn and direction from the photos against the pose file, median over all pairs | at most .2 and 2 degrees | same |
| 3 | Usable photos | 60%, and 8 scenes with 3 or more | "method does not work" |
| 4 | Halves: for each scene the median of (before - after) over photos with both halves, at least 3; median of the absolute values | at most .012, at least 6 scenes | "method does not work" |
| 5 | **Planted up-down shift** of the laser by 5.5 pixels (up or down by scene: hash of "X20 up " + scene, odd = down in the photo) | slope .8 to 1.2, at least 6 scenes | "method does not work" |

**Gate 5 in full.** The laser moved by 5.5 pixels means: the laser's pixels are compared with the photo 5.5 rows further. For each pixel, two changes of ln depth from its place to 5.5 rows further:
- *measured*: motion depth here minus motion depth there;
- *expected*: laser here minus laser there. There, the laser is read between the nearest measured rows above and below (13 columns wide, 20 rows to each side; a row counts with the median of its points; straight in 1/depth). Pixels are left out if these two rows, or here and there, differ by more than .2 in ln depth (an edge).

**Slope of a half:** the straight line through 0 with the least sum of absolute misses. That is the weighted median of measured / expected, with weight |expected| / (such pixels in its fifth); at least 5 pixels in each of 3 fifths, together 50. **Slope of a scene:** median of its halves. **Gate:** median of the scenes. 
**"Gate 5 cannot be judged"** (then no verdict), tested in this order after gates 1 to 4:
1. fewer than 6 scenes with a slope: "too few scenes with a slope" (rows of the laser more than about 25 pixels apart never give one);
2. median size of the expected change below .005: "the shift changes too little";
3. slope below .8 and the laser's roughness above .4 of that size: "the laser is too rough". Roughness: median over a photo's pixels of |ln(laser here) - ln(laser read between the nearest rows above and below, own row left out)|, then median over photos. Reason: noise in the laser lowers the slope of a right method (made-up: .5% noise per point .89, 1% .75, 3% .02).

Gate 5 shows that the method follows a change of depth to within 20%. It does not show that the depth is right.

**A planted distance error of 3.4%** is no gate: all depths change by exactly 3.4% by algebra. **No gate tests whether the driven distances are right.**

Photos that cannot be read count as failed. If a chosen photo is missing from the results, there is no result.

## 6. What may be said
**First step:** a gate's word, or "method works; pilot, no verdict". The scatter of the 8 scenes is printed with its range. **All 50 scenes** are measured only with a new yes of the team lead (it would also need about 15 GB, more than today's limit). Condition, set on 2026-12-24 before any number: the scatter of the 8 scenes is about .015 or less, where the table below says that the full run can clear the laser. So a larger scatter ends X20 at the pilot, without a verdict on the laser.

**Full run, fixed now** (50 scenes, same programs; at least 40 scenes with 3 usable photos, and at least 40 in gates 4 and 5). Scatter: standard deviation of the scene values (n - 1). One-sided 95% ends: the wider of chi-square and redrawn scenes.
- Upper end at most **.0239**: "truth error gives at most half of the place part, if unrelated to the models' errors".
- Lower end, without the noise seen between the halves, at least **.0239**, for real scenes and for the paper's stand-in places (80 time steps each): "laser and motion depth differ enough to matter; which of the two is wrong is open".
- Upper end below **.0338**: "truth error cannot give all of it; whether it gives more than half is open".
- Else: "open".

All with "(registration only)", for these 50 scenes. Chance of each word by simulation (a reader of the review, 50 scenes):

| Laser scatter, motion noise | at most half | differ enough to matter | not all |
|---|---:|---:|---:|
| 0 or .01, up to .010 | 1.00 | 0 | 0 |
| .02, 0 / .010 | .48 / .14 | 0 | most of the rest |
| .03, 0 / .010 | 0 | .56 / .73 | |

So the full run can clear the laser only if its scatter is about .015 or less.

## 7. What it cannot show
- Laser range errors, if the distances come from the laser. Errors common to all scenes (they do not enter c_place).
- A large scatter is not proof against the laser: motion errors common to both halves (lens, distance) are in it. A small scatter clears only the fit of laser and photo.
- An error in the lens values can hide in both depths.
- Depths squeezed or stretched by up to 15% around 10 m would pass all gates. They widen the scatter (by .02 to .04 in a test). So they can hide a good laser, but not clear a bad one, unless they cancel its error by chance.
- "At most half" needs a laser error that is unrelated to the models' errors. A correlation of -.1 would be enough to break it.

## 8. Order of work
Made-up street (`made_up.py`), whole chain on made-up files (`made_chain.py`) - review - freeze (`FROZEN.txt`, commit) - fetch - run once - recount. `fetch.py` only reads files; a small step that turns the set's files into `SCENES.json` is written after the freeze, because the archive's inside is not known. Neither may change a rule. Later changes go into `CHANGES.md`.
**Recount:** another agent writes its own programs from these rules, without seeing ours. It agrees if each gate gets the same word and the scene values differ by at most .01 in at least 7 of 8 scenes.
Limits, X20 and X21 together: 10 GB, 10 processor hours, at most 8 processes on ilab3, no GPU.
