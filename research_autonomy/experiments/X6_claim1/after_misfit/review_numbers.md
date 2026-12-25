# Review of the numbers in `size.md`, `stable.md`, `selfcal.md` (2026-12-23, one reviewer, alone)
I did not write that advice. Own geometry, own surface readers, own made-up worlds; from `x6_truth.py` I took only the file readers and the list of truth cells. Only the four open scenes were read; no depth model, no download, no change of plan or code.
**[M]** measured by me, **[R]** recomputed from an adviser's stored results, **[Q]** quoted, **[E]** estimated, **[G]** guessed. **d = ln(truth as filed / truth corrected), + = filed truth too far; a model's error moves by -d.** "Push" = move of a photo's median if the models scatter by 10% from cell to cell.

## 1. Answer
**Most numbers hold, and I found no sign error in them. Five statements must not go to the owner as they stand:**
1. **"Trucks: far below the limits" (`size`) covers the late photo only.** The fault hunt found a second misfit: the laser lies about 5 cm too low (look 2: in all six truck photos; judge: in four of six). `size` and `selfcal` do not mention it. In my reading it moves the truth about eight times more than the lateness, always the same way (section 3).
2. **"0 to 3 ms" and "21 of 21" (`selfcal`, trucks) are no precision.** They compare the same edges of the same photo with themselves. Three scenes were answered, not 21 (section 4).
3. **"Another 55 photos" (`selfcal`) are the same 55 photos as in `size`** [M: lists equal]. One reads -.016, the other -.024. That is the difference between two readers, not a second sample.
4. **"63 of 104 groups" (`selfcal`) forgets its own false alarms.** On its assumption (one scene per group) it is 57, under the minimum of 60.
5. **One shift per scanner fitted on the ruler scenes, and tau read on the same ruler scenes, makes tau too small** (section 5).

## 2. The late photo and the walking shift, recomputed
My reader joins neighbouring laser points by triangles (trucks) or follows single rays through the cloud (foot). It covers 44 to 76% of truck cells, 78 to 96% on foot.

| Photo, judge's repair put in | `size`: median / push | mine: median / push [M] |
|---|---|---|
| 0044384a left; right (30 ms) | +.002 / -.002; +.002 / -.004 | +.002 / .000; +.001 / -.005 |
| 30b0fa9f left; right (20 ms) | -.003 / +.006; -.002 / +.003 | -.003 / +.003; -.003 / -.001 |
| 23160c4b (0 ms) | 0, set by hand, not read | 0 |
| Walk 1; 2; 3 | -.048 / -.086; -.028 / -.024; -.030 / -.001 | -.053 / -.089; -.028 / -.021; -.019 / +.015 |
| Walk, mean of three | -.036 / -.037 | **-.033 / -.032** |
| Other views of the walk, median / push | 55 views: -.024 / -.024 (spread .026) | 24 other views: -.019 / -.017 (spread .033) |
| tau_total from this fault alone, all groups like the walk | .035 | .032 to .033 |

- **Sign on foot is right** [M, look 2's hand pairs in my sums, rms px, photos 1 / 2 / 3]: 51 / 24 / 113 as filed, 17 / 11 / 20 with the judge's shift and time, 113 / 61 / 229 with the opposite sign.
- **The pairs prefer the shift found without the cloud** (25, -46, -17): 10 / 7 / 17 px. With it the mean of the three photos is -.030 / -.028. In photo 2 the middle row is no better after any repair (7 px before and after); only its near rows gain.
- **Trucks, lateness: confirmed small.** Per place at most .003 here, at most .005 in the notes. The sign changes from reader to reader.
- **Photo 1 on foot is not settled.** The four notes give .009 (`selfcal`, its log), .05 to .09 (`size`), .04 to .13 (`ways`), .13 to .16 (`stable`). The largest come from the plan's own `change()`. Without photo 1 the push of the other two is only -.012 (`size`) or -.003 (mine); their plain median stays at -.029 or -.024.
- **The late-truck tau of .032 "if all are 50 ms late" rests on made-up streets.** The three real scenes, moved by 50 ms, give a push of .003 rms per place [M], about a seventh. My own made-up streets (14.3 m/s, 50 ms) give .012 rms, half of the adviser's .024.
- **The plan's part (b) takes the plain median.** For a truck driving straight that median does not move at all in my streets (exactly 0), while the push does. So (b) cannot read this part even with a perfect fit.

## 3. What `size` leaves out: the laser lies too low on the trucks
- **Hand pairs of look 2, my own fit** [M]: lens 4.4 +- 0.4 cm lower than filed (or a tilt of 0.18 +- 0.02 degrees; the pairs cannot tell). Alone: 30b0fa9f 4.3 and 4.3 cm, 23160c4b 5.6 and 4.7 cm; 0044384a says nothing sure (1.9 +- 1.5; 0.2 +- 6.4).
- **Without hand pairs or outlines** [M]: brightness of road paint in the laser against the photo. 30b0fa9f left 5 cm (likeness .50 as filed, .72 there), right 8 cm (.48 to .60). 23160c4b right 4 cm, weak (.15 to .19). The other three give no usable answer: likeness .09 to .17, best place at or near the other end of the search (-9 to -15 cm).

| Put in | Per place, median d (0044384a, 30b0fa9f, 23160c4b) | Push | 1.3 x root mean square, median / push |
|---|---|---|---|
| judge's lateness | +.001, -.003, 0 | -.002, +.001, 0 | .002 / .002 |
| lens 4.4 cm lower | **+.010, +.017, +.019** | +.005, +.014, +.013 | **.021 / .015** |
| tilt .2 degrees | +.008, +.015, +.015 | +.009, +.014, +.013 | .017 / .016 |
| lateness and 4.4 cm | +.013, +.015, +.019 | +.004, +.017, +.013 | .021 / .016 |

- **If the height is real, the filed truck truth is too FAR by .010 to .019** (0044384a itself does not prove it). All models look too near together: the same kind of error as on foot, other sign. It uses up most of the .025 before any other part is counted. If it sits in the mounting table it is in every scene [G].
- **On the old sets** (own sums from the committed errors) a push of -.012 on the errors moves c on DDAD from .61 to .69, on KITTI from -.32 to -.21, on RELLIS-3D from -.24 to -.34. So on trucks too it can help the wanted result.
- **Part (b) does not see it** [R]: it should move the cloud by -44 mm; in the six photos it finds -3, -3, -32, +16, -2 and +6 mm.
- `stable` has this right (height 5 cm: up to .025). `size` and `stable` contradict each other as printed; the owner should get one number for trucks **with** the height.

## 4. `selfcal`: precision claimed from the photos it was fitted on
- **Trucks** [R]. In 0044384a the "error" is exactly 0.0 ms at all seven falsified stamps: a false stamp only moves the search window over the same edges. Real signs of precision: two halves of the edges differ by 3 to 6 ms (so 2 to 3 ms for all edges), left and right half of one photo by up to 14 ms, near and far edges of 30b0fa9f by 17 ms, edges against hand pairs in 0044384a by 14 to 16 ms (31 against 45 to 47). Fair wording: **5 to 15 ms**, not 0 to 3.
- **Walking test** [R]. The table is right. Its limits were tuned on this walk, but that hardly matters: with 12 pairs of limits, "called fine" stays .00 as filed, and "wrong" is .45 to .79. In the clean world "fine" is .42 to .70. It tells 65 mm from nothing; it does not find 20 mm.
- **Groups left in a faultless set:** .55 are called fine, .06 wrong, .39 cannot tell. One scene per group: 57 of 104, and 60 is reached in .33 of draws. With the real 166 scenes (40 groups have two or more) and any fine scene enough: 69, reached in .98 [M, draws independent, G].
- **"Shift from other photos leaves .005": holds inside this walk.** I expected it to be too good, since the reference uses the same photos. The shifts of the two halves of the walk differ by 26 mm, yet the truths they give differ by only .005 to .006 per three photos [M]. The manual's step differs from the judge's shift by the same .005. **None of this says anything about a second scene.**

## 5. Traps in the proposed next steps
- **tau after a correction.** A shift fitted on n ruler scenes of a scanner leaves too little error on those scenes: too small by the factor root((n+1)/(n-1)) = 1.07 at n = 14, 1.4 at 3, 1.7 at 2, and with one scene nothing is left to see. 38 of 166 scored scenes belong to scanners with 1 to 3 ruler scenes or none. Remedy: leave each scene out of its own correction, or read tau on other scenes.
- **The mark "two scenes of one scanner agree within 10 mm" (`ways`) stops a faultless trial.** This one walk does not agree with itself that well: windows without a common photo differ by 34 mm (27 photos), 26 mm (40) and 25 mm (60) in the middle, within 10 mm in .04, .05 and .00 of pairs; its two halves (92 photos each) by 26 mm [R]. So a whole walk is good to about 13 mm, and two walks with the same true shift would differ by about 18 mm [E]. A mark must come from this scatter, tried on made-up scenes.
- **Envelope as a meter (`stable`).** With height and turn it moves the truck median by .036 to .052 [M]: far over .025, so no run is ever possible. It also counts the same fault twice, because part (b) already fits shift, turn and time (soft box of 15 cm, .6 degrees, 30 ms). The owner must hear both.

## 6. `stable`: confirmed
| Statement | note | mine [M] |
|---|---|---|
| Truck cells kept at .025, full envelope (173 needed) | 98, 28, 33, 63, 81, 54 | 77, 9, 24, 39, 52, 24 |
| The same at .05 | 360, 149, 179, 201, 225, 210 | 267, 77, 112, 138, 143, 105 |
| Time alone, .025 | 306 to 477 | 221 to 456 |
| Largest move of the median: time / height / turn / all | .015 / .025 / .019 / .051 | .013 / .023 / .015 / .052 |
| On foot, 80 mm, .025 | 0, 8, 0 | at most 0, 46, 0 |

- **"Five of six truck photos survive at .05" depends on the reader:** with mine one of six. Four of the five lie only 6 to 52 cells above the 173.
- On foot only 3, 44 and 0 cells lie on a readable plane farther than 3.2 m from the lens. No reader can save the walking photos.
- The guarantee is sound in logic. "Foot photo 1: -.13 to -.16" is an effect of its reader (section 2).

## 7. The effect on c (`size`, section 5)
- c_place is hardly touched, and c moves by +.02 on average on foot: confirmed with own sums.
- **"Mostly makes a pass easier" rests on one of seven sets.** A push of +.024 raises c on NYUv2, ETH3D and HAMMER and lowers it on iBims-1, DIODE, ZEDD and FIORD. NYUv2 alone (.25 to .80) gives .08 of the .09 gained. The direction hangs on the sign of the lines' averages, which nobody knows for the fresh photos. Say: "it can fake or hide sharing; on the old sets it helped once, clearly".

## 8. What follows
1. **Foot:** the filed truth is not usable. All notes and my reading agree on direction and rough size (.02 to .035).
2. **Trucks:** not harmless. The lateness is small; the common height is not, and nobody has explained it.
3. **Nothing here supports a correction yet.** One step is worth asking for: test only, on ruler scenes, limits first, **with the truck height among the measured numbers**, and the scatter of section 5 in the limits.
4. **Unknown to all of us:** how many scenes are affected.

**Limits.** Three truck scenes, one walk. My truck reader loses many near-ground cells of 0044384a right (it reads about 4 in 10). My height comes from look 2's hand pairs and from road paint in two scenes. Nobody has checked my code.
**Programs, logs:** ilab3 `/freespace/local/$USER/claim1/fault/rev_numbers/`, copies in `/private/tmp/claude-501/s/926784174036/scratchpad/rev_numbers/`: `rv.py` (readers), `a1b`, `a3`, `b1` (section 2), `p1`, `a2`, `a1b` (3), `c1`, `g1` (4), `c3` (5), `b2`, `b3` (6), `m1` (made-up worlds), `p2`, `p3` (sign).
