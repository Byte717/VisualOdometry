# How large is the misfit where it counts? (D112; 2026-12-23, one adviser, alone, not checked by anyone)
Only the four dry-run scenes were opened. No depth model ran on a fresh photo; no code, rule or limit was changed. **[M]** measured, **[Q]** quoted, **[E]** estimated, **[G]** guessed.

## 1. Answer
- **Trucks: small.** At the measured +30 / +20 / 0 ms the photo's median moves by at most .006, a place's by at most .005 [M]. Laser points lie up to 31 px beside the things, yet the medians hardly move, because road and walls along the road keep the same depth at the same pixel when the truck drives on.
- **Walking set: large, in one direction.** The filed truth is too NEAR: by .036 in the dry-run scene (three photos), by .024 on average over 55 views of the same walk [M]. The limit for tau_total is .025.
- **For the test:** place-by-place agreement (c_place, M1) is hardly touched in either set. The common push on foot moves c (half 2, M3), and in the old sets it mostly makes a pass **easier** (.56 to .65, section 5). It never made unrelated lines pass.
- **How many scenes have the fault: not known.** If the walking fault sits in most groups, the plan's own .025 rule should stop the run, if part (b) reads it (section 4).

## 2. How it was read
d = ln(truth as filed / truth corrected), **+ = filed truth too far**. A model's error e moves by about -d (`ways.md` prints that opposite sign). Truth cells come from the unchanged `x6_truth.py` with its masks; the judges' numbers are put in as time or shift.
- **At the same pixel** (this moves e): both clouds are read as a surface at the pixel of the filed cell, the cell's own point left out. 8 to 14% of truck cells (0 to 6% on foot) have no surface there and drop out.
- **"Push"**: the median of a photo is moved by more than the median of d if the models themselves scatter inside the photo. I use the plan's 10% (part (a)). With 5 or 20% the truck values of section 3 change by up to .003, walking photo 1 by .02.
- **Cell by cell**: filed grid over corrected grid. On sloping ground the nearest point also moves inside its cell and takes its pixel along, so this is not an error of e. It is printed because the question asks for it.
- **Test of the reader:** 60 made-up streets with exact depth. Push at 14.3 m/s and 20 ms: exact +.0072, read +.0075; at 50 ms +.016 and +.018.

## 3. The nine photos [M]
| Photo | Put in | Median d | Push | Middle 80% of cells | Cells off by over 1 / 3 / 10% | Cell by cell, median |
|---|---|---|---|---|---|---|
| 0044384a left | +30 ms | +.002 | -.002 | -.014 to +.009 | 21 / 9 / 4% | +.004 |
| 0044384a right | +30 ms | +.002 | -.004 | -.076 to +.035 | 48 / 27 / 11% | +.007 |
| 30b0fa9f left | +20 ms | -.003 | +.006 | -.011 to +.061 | 35 / 22 / 11% | +.009 |
| 30b0fa9f right | +20 ms | -.002 | +.003 | -.008 to +.019 | 28 / 8 / 6% | +.011 |
| 23160c4b, both | 0 ms | 0 | 0 | 0 | 0 | 0 |
| Walk 1 (at rest) | shift | -.048 | -.086 | -.94 to +.56 | 90 / 77 / 61% | -.049 |
| Walk 2 | shift | -.028 | -.024 | -.100 to +.110 | 96 / 55 / 23% | -.028 |
| Walk 3 | shift | -.030 | -.001 | -.054 to +.091 | 96 / 81 / 11% | -.030 |

Shift = (25, -60, -20) mm right, down, ahead. **Mean of the three walking photos: median -.036, push -.037.** With time and read-out added: -.037 and -.037. With the shift found without the cloud (25, -46, -17): -.031 and -.034. Photo 1 is the least certain: read with the plan's own `change()` its push is about -.13.

By distance, median d / push (bands with 20 or more cells):

| Trucks, m | 2-5 | 5-10 | 10-20 | 20-40 | 40-80 |
|---|---|---|---|---|---|
| 0044384a left | - | +.001 / +.001 | +.002 / -.004 | +.002 / +.001 | - |
| 0044384a right | +.005 / -.011 | +.002 / +.005 | +.002 / .000 | +.001 / .000 | - |
| 30b0fa9f left | +.012 / **+.027** | -.004 / -.008 | -.005 / -.005 | -.006 / +.004 | +.005 / +.007 |
| 30b0fa9f right | - | -.004 / -.006 | -.003 / +.002 | +.004 / +.006 | +.005 / +.012 |

| On foot, m | .5-1 | 1-2 | 2-4 | 4-8 | 8-16 |
|---|---|---|---|---|---|
| Walk 1 | **-.164 / -.165** | +.014 / +.078 | +.010 / +.050 | - | - |
| Walk 2 | **-.073 / -.047** | -.028 / -.018 | -.029 / -.033 | -.028 / -.014 | -.003 / -.009 |
| Walk 3 | -.030 / -.002 | - | - | - | - |
| 55 views, push, mean (spread) | **-.065 (.10)** | -.004 (.08) | -.003 (.02) | .000 (.01) | - |

**Against the limits** (.025 total, .03 place; about .019 measured, because the bound is 1.3 times the value): trucks lie far below. On foot the band under 1 m is far above both.

## 4. Ranges
**Trucks, median d / push, the scene's own speed [M]**

| Photo late by | 0044384a L, R (2.1 m/s, turning) | 30b0fa9f L, R (16 m/s) | 23160c4b L, R (9.1 m/s) | Made-up streets, 14.3 m/s: push, mean +- spread of photos |
|---|---|---|---|---|
| 10 ms | +.001/.000, +.002/+.004 | +.001/+.007, +.001/+.006 | -.006/+.001, .000/+.005 | +.004 +- .004 |
| 20 ms | +.002/-.002, +.002/-.002 | -.003/+.006, -.002/+.003 | -.010/-.005, .000/+.002 | +.007 +- .008 |
| 30 ms | +.002/-.002, +.002/-.004 | -.005/+.007, -.004/+.001 | -.009/-.005, .000/+.003 | +.010 +- .012 |
| 50 ms | +.002/-.003, +.003/-.006 | -.009/+.004, -.007/-.004 | -.001/.000, +.002/+.010 | +.016 +- .018 (largest .067) |

14.3 m/s is the root mean square speed of the 75 scored places [Q, `RULER_SCENES_RULING.md`]. The made-up streets have more things standing beside the road than these three scenes, so they are the harder case [G].

**On foot, shift scaled (mean of the three photos, median / push) [M]:** x.25 -.007 / -.011; x.5 -.016 / -.021; x.75 -.026 / -.031; x1 -.036 / -.037; x1.25 -.048 / -.043; x1.5 -.053 / -.046. This scene passes .025 at a little over half of the shift.

**Same shift in other places**

| Where | Median depth | Push, mean (spread per photo) |
|---|---|---|
| 55 views of the open walk [M] | .5 to 2.7 m | -.024 (.026); 84% of views below zero |
| Made-up room / corridor / hall / square, lens 1.0 to 1.6 m over the floor | 2.4 / 3.0 / 7.7 / 9.2 m | -.009 (.008) / -.004 (.013) / -.017 (.008) / -.020 (.007) |

It does not die out in the open: the true lens is 60 mm higher, so every floor cell is too near by 4 to 6%, at any distance. 20 mm further back adds 20 mm to every depth. Left and right walls partly cancel.

**Would the ruler check see it?** I ran the plan's part (b), unchanged, on the nine photos (allowed after "wrong"). *On foot yes:* its fit finds (33, -56, -38) and (25, -50, -29) mm and a change of .034 and .026; photo 3 has too few outlines (30 of 50). *Trucks no:* it reads .001 to .033 where the push is 0 to .006, so there its own noise is larger than the fault.
**Estimated tau_total from this fault alone:** foot .035 if every group is like the open walk (.021 if one in three, .019 if like the made-up places); trucks .014 (delays 0, 20, 30 ms in equal parts), .032 (all 50 ms) [E]. Part (a) and the noise of (b) come on top.

## 5. What it does to c_place and c (section 6 formulas, old place errors of the exposed sets)
**Scatter s from place to place** raises c_place by (1 - c_place) s² / (v + s²), v = mean variance of the two lines. **A common push** leaves c_place alone and moves c, up or down, by the sign of the line averages.

| Case | Common, scatter | c_place: mean, largest change | c: mean, largest change | Set holds all marks | Refuted |
|---|---|---|---|---|---|
| Roads, no fault | 0, 0 | - | - | .26 | .67 |
| Roads, as the three scenes | .000, .004 | +.002, +.003 | +.003, +.006 | .25 | .67 |
| Roads, made-up streets 0/20/30 ms | +.006, .009 | +.011, +.017 | +.022, +.060 | .25 | .66 |
| Roads, all 50 ms late | +.016, .018 | +.042, +.061 | +.064, +.172 | .27 | .66 |
| Foot, no fault | 0, 0 | - | - | .56 | .05 |
| Foot, made-up places | -.012, .008 | +.002, +.004 | +.012, +.088 | .59 | .02 |
| Foot, one group in three | -.008, .014 | +.005, +.012 | +.011, +.068 | .60 | .03 |
| Foot, all like the open walk | -.024, .015 | +.006, +.014 | +.024, +.165 | **.65** | .02 |
| Foot, shift x1.5 | -.035, .022 | +.012, +.030 | +.038, +.244 | .68 | .02 |

Odds: `x6_score.py` unchanged, 150 runs per exposed set, tau .02 for all rows (a guess; simulation error about .02). They compare rows; they are no forecast. The gain on foot is almost all NYUv2 (.25 to .80). With the Uni line shuffled against the MoGe line (nothing shared), **no set held all marks in any run of any row**.

## 6. Limits
- **Three truck scenes and one walk.** They say nothing on how many scenes have the fault, or whether 30 ms and 68 mm are typical. The spread between scenes in section 5 is borrowed from made-up streets and from views of ONE walk.
- The open walk is close quarters: about half of its truth cells lie under 1 m. Scored places may be deeper; no list says so.
- **Moving vehicles** (0 to 26% of truck truth cells lie on or beside masked people and vehicles) also carry their own motion. My correction moves only the truck, so their error is larger than shown.
- Truck row times are not published. 40 microseconds a row, a guess, would add up to .008 to a photo's push, also in the scene that fits.
- Model errors are taken as unrelated to the fault. If models are worst where the shift bites (near things), c_place would rise more than shown.
- Small on average is no licence: "small" was found on scenes chosen for the dry run, and the numbers put in are fitted ones.

**Scripts, logs:** ilab3 `/freespace/local/$USER/claim1/fault/size_advice/`; copies in `/private/tmp/claude-501/s/926784174036/scratchpad/size_advice/` (s1, s7, s11 = section 3; s4, s5b, s8, s12, s13 = section 4; s9, s10 = section 5).
