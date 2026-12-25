# Trucks: judgement on the two looks (`trucks_docs.md`, `trucks_eyes.md`)

## 1. Answer
**No fault to repair in `x6_truth.py`. The misfit is in the data, and it differs from scene to scene.** I tried to disprove both looks and could not. In two of three scenes the photo was taken later than its time stamp says, measured against the laser points. The truck (and every moving car) drives on in that time.

| scene (speed, turning), 2 front photos each | photo later than its stamp | how sure |
|---|---|---|
| 30b0fa9f (16.0 m/s, -2.9 deg/s) | **+20 ms** (18 to 24) | proven: my edges, hand pairs and a moving van agree (sections 3, 4) |
| 0044384a (2.1 m/s, 6.2 deg/s) | **+30 ms** (25 to 45) | not 0: sure. The size is rough: a turn of about 0.1 degree mixes in |
| 23160c4b (9.1 m/s, straight) | **0 ms** (-8 to +2) | sure |

- Line 42 (`MIDROW_US = 0`: the stamp is the moment of the photo's middle row) is what the makers' paper leads one to expect. It does not hold in two of the three scenes. No document gives another number, one number for all scenes does not fit, and a number per scene would be tuned on the pictures. So by the rule there is **no repair**.
- **Not known:** why the photos are late, and how many other scenes have it. Three scenes say nothing about the rest, and no table shows it.

## 2. The makers' sources, opened again today
- [Paper](https://arxiv.org/abs/2407.07462) 3.2: cameras are triggered where "the lidar sweep and the rolling shutter of the cameras align in the center". Look 1 quotes this correctly. By this the photo's middle belongs to the moment the beam passes, so 0 ms is right **if the trigger worked as described**.
- Paper A.2, in my words: laser and photo can only be expected to match in a scene that stands still; the makers name small errors of the synchronisation, the laser's sweep and the rolling shutter. They give no size and no row time.
- [Issue 27](https://github.com/TUMFTM/truckscenes-devkit/issues/27): their 12.1 ms is the gap between two FILE stamps. Our program does not have that error, since it uses each point's own stamp. [Issue 19](https://github.com/TUMFTM/truckscenes-devkit/issues/19): the lens recipe gives 640, 960, 520, as in the table. [Issue 17](https://github.com/TUMFTM/truckscenes-devkit/issues/17): cameras, side and roof lasers and the antennas ride on the cab. All as look 1 says.
- The makers' own drawing program (unchanged today) also takes the pose at the photo's stamp. It would show the same misfit.
- Not checked by me: figure A2 (spread of the camera stamps over all samples).
- **One guess of look 1 has no support:** the back cameras' stamps lie 33.3 ms off "as if from a 30 Hz stream". These cameras look 123 degrees to the side, and the beam needs a third of its 100 ms turn to get there. The planned trigger explains the 33.3 ms just as well.

## 3. The decisive numbers with my own program
Own reader, own geometry, own search (nothing imported). It takes upright laser edges seen by 4 or more beams, looks for each one's place in the photo within 60 px without any model, and then asks which explanation puts most of them right. 671 edge groups in 6 front photos; moving things were not cut out by hand.

| explanation | free numbers | ln-likelihood (higher is better) |
|---|---|---|
| nothing | 1 | 43.7 |
| rolling shutter alone | 2 | 50.1 |
| one time for all scenes (+26.5 ms) | 2 | 92.5 |
| any fixed turn and shift of each camera, no time | 13 | 99.0 |
| a sideways turn per scene and camera, no time | 7 | 116.3 |
| any fixed turn and shift, and one time for all | 14 | 164.6 |
| **a time per scene: +30.4, +20.6, -1.0 ms** | **4** | **182.5** |
| a free turn per scene and camera, no time | 19 | 190.1, with senseless turns of up to 17 degrees |
| a time per scene and one row time (44 microseconds) | 5 | 195.4 |

- **Left and right camera apart:** 32 and 30 ms (0044384a), 21 and 20 ms (30b0fa9f), -1 and +1 ms (23160c4b). The time found in one camera of 0044384a also fits the other (16 and 44 against -8 and -15 for nothing); a turn does so far less (3 and 19).
- **Does it find a known shift?** Stamps falsified by -30 to +40 ms in all three scenes came back within 5 ms (30b0fa9f within 2). Laser of one scene on photos of another: no match in 6 of 6 pairs.
- **Look 2's 155 pairs through my geometry:** 5.15 px with nothing, 2.79 with one time, 1.64 with a time per scene (+46.4, +22.6, +0.6 ms), 3.39 with any fixed turn and shift of each camera (12 numbers). Look 2's table is right.

## 4. New attacks
1. **An oncoming van that nobody fitted** (30b0fa9f, left photo). Its rear end lies 40 to 46 px beside its laser points. If the photo was taken at its stamp, about 4 ms after the laser saw the van, the van drove about **840 km/h**. At +20 ms it drove 93 km/h, at +10 ms 196, at +30 ms 48. The camera shift that would fit the still things (0.36 m) would still leave about 500 km/h (rough sum). (My hand reading of its edge, 24 beams; one van.)
2. **Exposure time is out.** At 16 m/s the nearest post sweeps 1.2 px per ms, and its edges are 3 px wide (about 2 px is sharp). So one exposure lasted at most about 3 ms, even in this weak light.
3. **"All lasers stamped early" changes nothing.** The beam passes straight ahead at the same point of each tenth of a second in all three scenes (within 0.7 ms). So in the two bad scenes the photo was really taken 20 to 30 ms after the beam had passed. The trigger rule of the paper was not kept there, whichever clock is to blame.
4. **Laser against laser, no photo:** right against left side laser, turn and shift left free: +2.1 +- 0.7 ms (23160c4b), -5.5 +- 3.1 ms (30b0fa9f), no answer in 0044384a (+- 10 ms). Poses and motion correction hold. The roof lasers are too coarse for this test (+- 8 to 60 ms).
5. **Why 0044384a stays rough.** The two side lasers are turned by 0.12 degree against each other there, by -0.01 in 30b0fa9f and 0.08 in 23160c4b. So turns of about 0.1 degree between recordings are real, and in this scene 0.1 degree equals 16 ms. Near things (under 15 m) ask for 30 ms, far ones for 41 to 44; time and turn together give 26 ms and 0.10 degree. This also answers look 1's open point about the far things. A delay of exactly 33 ms is possible here, not in 30b0fa9f.
6. **Why 23160c4b fits:** its delay is about 0. Going straight at 9 m/s, 20 ms would show (things nearer than 15 m would be off by about 3 to 10 px).

## 5. The pictures at the measured moment (a check, NOT a repair)
Drawn with `draw()` at +30, +20 and 0 ms: `draw_*.png` in the folders below. The posts, the wooden frame and the sign mast of 30b0fa9f and the sign post of 0044384a now carry their points. Sideways misfit over look 2's pairs, average (largest):

| photo | at the stamp | at my time |
|---|---|---|
| 0044384a left / right | 3.7 (6.3) / 4.7 (11.9) px | 1.2 (2.7) / 1.7 (5.0) px |
| 30b0fa9f left / right | 3.3 (25.4) / 5.5 (31.2) px | 0.9 (5.6) / 1.0 (7.1) px |
| 23160c4b left / right | 0.5 (1.6) / 0.5 (1.3) px | the same |

Still off: the nearest post of 30b0fa9f by 5 to 7 px (lower rows want a later moment: rolling shutter, about 35 to 44 microseconds a row; the makers publish no number); the van by about 30 px; and up and down the laser lies 1 to 3 px too low in four of six photos (not in the two left ones of 0044384a and 30b0fa9f). I found no source for the last one.

## 6. What else rests on the same assumption
| part | effect |
|---|---|
| Roof lasers, part (c) | placed at the same wrong moment as the side laser, so (c) compares laser with laser and **cannot see it** |
| Part (b), `fit` | has a time and sees it at speed: made-up photos 20 ms late at 16 m/s gave 17 ms (median of 8). Slow and turning it fails: 5 ms of 30, the rest is called a turn of 0.1 to 0.16 degree |
| Dry-run question "outlines lie on photo edges" (`edge_score`) | **cannot see it:** made-up photos 20 or 30 ms late got "yes" in 7 of 8 and 7 of 8 streets, on-time ones in 6 and 7 of 8. On the six real photos it says "no" to all, also to the two good ones. It tries 30 cm to the sides and up and down, never along the road |
| `wide_trucks` (photo not cut) | the same error, larger at the rims |
| Masks | made on the photo, laid on points that are a few px beside it |
| Moving vehicles in truck photos | the truth mask leaves out nothing there (0% on the van), so they keep truth that is off by their own motion as well, 40 to 46 px here. A separate choice of the plan, made worse by a late photo |
| Wanderland, also straightened photos | not touched: one still cloud, no time stamps |

**The made-up tests could not see it:** `truck()` and `see()` always take the photo exactly at its stamp. **The test that would have caught it:** the same made-up street with the photo taken 20 ms late at 16 m/s and 30 ms late at 2 m/s turning, and the demand that the dry run says "no". Today it says "yes".

## 7. Open
- Why the photos are late: only the makers can say. My guess, no more: in some recordings the cameras did not follow the laser trigger.
- How many scenes are affected, and whether the delay is constant within one scene (needs neighbouring photos).
- The right back camera of 23160c4b asks for -16 ms (look 1: -11 to -16). Unexplained. The left back camera of 0044384a gives no clear answer. The other back cameras: 40 (0044384a), 22 and 14 (30b0fa9f), 6 ms (23160c4b).

**Scripts and logs:** ilab3 `/freespace/local/$USER/claim1/fault/trucks_judge/` (g, ob, fi, jo = section 3; fa = known shifts; pb = pairs; van, bl, l2 = section 4; dr = 5; mt, mk = 6); pictures also in `/private/tmp/claude-501/s/926784174036/scratchpad/trucks_judge/`. `x6_truth.py` was not changed (SHA-256 begins 3bd7a748, same on both machines).
