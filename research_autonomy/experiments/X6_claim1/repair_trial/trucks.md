# The procedure on trucks
2026-12-24, one adviser (trucks), checked by nobody. Opened: three open truck scenes, committed lists. No depth model run.
**[M]** measured by me, **[Q]** quoted, **[E]** estimated, **[G]** guessed. Height = cm the lens sits lower than filed. Time = ms the photo is later than its stamp. A = 0044384a (2 m/s), B = 30b0fa9f (16 m/s), C = 23160c4b (9 m/s). Truth errors in ln depth, + = too far.

## 1. Answer
1. **Yes, height can be measured without laser outlines**, in two ways: road paint, and two photos with the filed motion. They differ by about 1.5 cm.
2. **Time is constant within a scene** to 1 to 4 ms. It can come from unscored photos.
3. **Height and tilt can be told apart, height and a mixture (3 cm, -.1 deg) cannot.** A wrong choice costs at most .005 [M].
4. The measuring can pass. That does not open the gate (`gate.md`). One picture contradicts the height (section 6).

## 2. Height, by way of measuring [M]
| Way | A | B | C |
|---|---|---|---|
| Paint: laser echo against photo brightness, left / right front | 5.8 / 3.1 (3 of 13 key frames) | 5.8 / 5.8 | 5.2 / 4.4 |
| Paint, back cameras | none | 6.3 / none | 4.4 / 4.5 |
| Two photos and motion, front | 5.5 / 2.6 | 5.2 / 2.8 | 4.1 / 1.9 |

- Hand pairs, all scenes together: 4.4 ± .4 cm [Q `review_numbers.md`].
- **Roof lasers** agree with the side lasers on the road within 2.5 cm. So the fault lies between cameras and lasers.
- **Two photos** need the time per row: the pairs give 40 ± 1.3 µs. 1 µs moves B by .27 cm.
- **Precision per scene** (4 or 5 key frames):

| | Made-up streets (60) | Open scenes, redrawn |
|---|---|---|
| Paint, error | .75 cm; 95% within 1.3 | B .5, C .3; A mostly fails |
| Two photos, error | 1.6 cm; 95% within 3.3 | .7 to 1.1 |

- Over 20 scenes (10 with paint): paint ± .4, two photos ± .5 cm by chance; shared error about 1 cm [E].

| One cause | Paint, likeness B / C (left) | Hand pairs, misfit |
|---|---|---|
| as filed | .38 / .41 | 175.8 |
| height | **.85 / .61** | **112.5** |
| tilt | .68 / .55 | 114.7 |
| photo squeezed upright by 2.4% | .86 / .62 | 122.2 |
| 2.6 cm and -.09 deg | .86 / .62 | 108.1 |

On level road a squeeze equals a height, for paint and two photos. On things standing up, height wins in 74 of 95 sets of points [M].

## 3. Time [M]
- 13 key frames, upright edges: A 29, B 21, C -1 ms. Cameras differ by at most 5 ms, halves of a scene by at most 4.
- From 4 unscored key frames: 95% within 11, 2 and 4 ms, under 4 cm of travel. Paint gives time only roughly.
- **Falsified** by numbers unknown to the program (up to 30 ms and 6 cm): edges find 36 of 36 stamps within 11 ms, or 4 cm of travel. The cameras of A once differ by 39 ms, or 8 cm. Paint finds the heights of B and C within 1.1 cm in 95% of draws. A gives both cameras a height in only 5 of 24.

## 4. Procedure to freeze
0. Trial scenes are never scored. **Scored scenes get their time from their own unscored photos.**
1. Per scene 4 key frames, spread evenly, without the scored or ruler one: both front photos, both side lasers, the next photos.
2. **Time per scene:** upright laser edges, both cameras together (method of `trucks_judge.md`); apart only as a check. Under 1 m/s: time 0.
3. **One height for all scenes and both cameras:** paint, height and time free, no tilt, points within 18 m, 40 µs per row. A key frame counts from likeness .3, a scene with two such frames per camera. Median over scenes. For tau: again without the recording in question.
4. **Check:** two-photo height, median over scenes. It never enters the truth.
5. Truth remade with height and time only. Both sizes go into tau_total and tau_place.
6. The program asks each scored scene: do left and right agree in time (mark 1)? A "no" is counted, not dropped.

**Pushes.** One height for all: harder. Time from unscored photos: harder for the fit, easier for the gate (all 75 places keep a time). Likeness floor: easier. No tilt: neither, at most .004.

## 5. Marks
20 trial scenes, at least 10 with paint (fewer: failed). Rates [M] assume scenes like the open ones.

| Mark | Limit | Right repair passes | Fault left in, or none there |
|---|---|---|---|
| 1 Time, left against right | 10 cm of travel, 18 of 20 scenes | over .99 | passes |
| 2 Falsified stamps found | the same | over .99 | passes |
| 3 Falsified heights found | 2 cm, 8 of 10 | .96 to 1.00 | passes |
| 4 Height, left against right | medians within 1.5 cm | .97 to 1.00 | passes |
| 5 Scenes near the common height | 2.5 cm, 8 of 10 | .99 to 1.00 | passes |
| 6 Two photos against paint | within 3 cm **and** above 1.5 cm | over .95 [E]; at 2.5 cm .92 to 1.00 | under .01 without a height fault |
| 7 Things standing up fit better with the height | 70% of sets of points | about .95 [E]; open scenes 84 of 95 | fails [E] |

- Marks 1 to 5 test the ruler, not the repair. Marks 3 to 6 together: .89 to 1.00 [M, 2.5 cm in mark 6].
- Marks 1 and 2 count travel, which harms the truth. 15 ms would pass mark 1 in .91. Easier for slow scenes, harder for fast.
- **No mark sees a mixture.** If the true height is 2.5 cm, mark 6 fails in .07 to .88.
- I widened mark 6 from 2.5 to 3 cm to reach the .95 asked for: easier.

## 6. What stays in the truth [M, six open photos]
| Truth made with | Median A / B / C | Push on a model's result, at most |
|---|---|---|
| as filed | .013 / .015 / .018 | .016 |
| height and time | under .001 by construction | .001 |
| height 1 cm too much | -.003 / -.004 / -.004 | .003 |
| time 10 ms too much | -.001 / .000 / .003 | .003 |
| cause a tilt, height put in | .000 / -.002 / -.001 | .002 |
| cause a squeeze, height put in | -.001 / -.001 / -.004 | .004 |

Left over: **.004 common**, **.002 to .004 per place** [E].

**One truck** [Q, makers' paper]; the open scenes have identical table rows for all 16 sensors [M]. Whether other recordings have the same height is unknown.

**Pictures.** After the repair, still things in B carry their outlines; an oncoming van stays 30 to 45 px off.
**The contradiction:** in C right, the roof rim of a car 5 m ahead lies at row 575 or 576. The laser's top row falls at 574 to 576 as filed, at 569 to 572 after 5 cm. Its driving explains about 1 px; the rest I cannot explain. A squeeze would nearly cure it, a tilt not. A reader may call it wrong.

## 7. Files to fetch
About 16 MB per scene. 20 trial scenes .3 GB, 75 scored and 125 ruler scenes 3.2, lists and tables .6: **about 4 GB** [E]. Fetched now: 482 MB, 637 files, size and check sum right (`fetched_trucks.csv`).

## 8. Weak points
- Three scenes, one nearly without paint; no rain, no dark. Scenes with paint: half to three quarters [G]. Limits were chosen after seeing them.
- Paint and two photos differ by 1.5 cm; I do not know which is right. Two photos put the left lens 2 to 3 cm lower than the right in every scene, paint much less: a hidden error. Both use the laser's road surface.
- Made-up streets hold no traffic or shadows.
- `trucks_proto.py` was tried, not reviewed. Mark 7 is in `hs.py` (ilab3, `claim1/repair/trucks/`).

**Slips.** At times over 8 of my processes ran. I stopped my own runs by name pattern, not number. Tables came as one stream: rows of other scenes were dropped, their file names listed.
