# X14: does the measured depth lie on the photos of the ten old sets?

2026-12-24, corrected the same day after a review (`CHANGES.md`). Written before anybody looked at the drawn sample; frozen (commit) before `run.sh sample`. [M] measured, [R] in a record, [K] from memory, not looked up and not to be printed.

## 1. Question
The paper takes the filed depth of ten exposed sets as right. Does it lie on the things in the photo? A truth that is off from place to place by S (below) would alone give the whole place part [R: `review_fairness.md`, section 5].
- **A drawing shows** depth beside its thing: wrong pose, mounting, lens or time.
- **It cannot show** a wrong distance along the ray (range error, ray filed as axis depth, the scale we fitted for FIORD [R]), nor a misfit where no edge is.
- FIORD and RELLIS-3D were looked at when prepared, without planted faults; four borderline FIORD views have 8 to 10 px offsets [R: `R2/PANEL.md`]. At 10 px that is a share of .04 [M].

**Size that matters** [M, `size.json`, `along.json`, `units.json`]: the depth of 24 left-out photos per set was moved; scatter of the photos' median error, models with 10% scatter inside a photo. "Share" = share of the place part. Left-right by size 1 gives less than .07 on every set.

| Set: truth | S | up-down px that give S, each place its own | size 1, planted (px) | share at size 1, each place its own | share, all places alike | camera off along the view that gives S: metres, outlines move by |
|---|---|---|---|---|---|---|
| KITTI: laser [K] | .046 | 5.9 | 5.9 | all | .08 | 3.3, 23 px |
| DDAD: laser [K] | .034 | 5.5 | 5.5 | all | .23 | .72, 8 px |
| RELLIS-3D: Ouster laser, sparse, motion-compensated [R] | .039 | 8.5 | 8.5 | all | .06 | .94, 26 px |
| ETH3D: scanner [K] | .041 | 36 | 15.4 | .24 | .09 | .28, 16 px |
| FIORD: Faro scanner [R] | .076 | 50 | 15.4 | .085 | .05 | .42, 20 px |
| NYUv2: structured light [K] | .053 | 55 | 9.6 | .03 | .01 | .16, 14 px |
| DIODE: scanner [K] | .047 | over 96 | 15.4 | .01 | .01 | .17, 6 px |
| HAMMER: rendered from scanned models [K] | .15 | over 96 | 15.3 | .01 | under .01 | .14, 37 px |
| iBims-1: scanner [K] | .13 | over 96 | 9.6 | under .01 | under .01 | .33, 26 px |
| ZEDD: dense laser scan [R] | .29 | over 96 | 15.4 | under .01 | under .01 | .67, 59 px |

Size 1 is capped at 1.5% of the width. Of the misfits up or down, a small one makes the place part only on the three road sets (top). **A camera place off along the view** (or a late photo while driving straight) was sized but not planted: there small moves of the outlines count on DIODE and DDAD too.

## 2. Sample (`sample.py`, seed `old-truth:1`, reads names only)
The paper's places, ordered by hash, one photo each: KITTI, DDAD, RELLIS-3D 13; ETH3D 10, HAMMER 7, FIORD 4 (all places); others 5. Together 80. Locked ETH3D scenes are left out by name.

## 3. Drawings (`draw.py`)
Photo; photo with depth dots and outlines of near things; up to six enlarged cut-outs, without and with depth. The depth map alone chooses them. The outer 6% stay hidden. A planted fault is put into the depth map first; the drawing is then made as for any other map.

## 4. Planted faults
Four more photos per set, from other places where possible: size 1 and 2 (twice), each as "turn" (all points alike) and as "shift" (near ones more); each kind and each size once up, once down. Ten made-up pictures: eight exact, two planted. **130 drawings per reader.**

## 5. Readers and count (`READER.txt`, `count.py`)
Two readers, apart, own order. 130 drawings are too many for one sitting: five fresh agents with the same words read 26 each and count as one reader. Answer: right / wrong, to which side (also outward, inward) and how far / cannot say. "Same side" = within 45 degrees, or the same word.

**Proof, asked for the first three words:** each reader calls at most 2 of the 8 exact pictures wrong and finds at least 2 of the set's 4 planted faults (called wrong, right side).
- **Does not fit:** proof, and at least 2 unplanted photos called wrong by both to the same side. Two words by size: **by a size that matters** if the share Y is .25 or more (half of S), else **too little to matter**. Y = share of the place part if every place were off like these photos: mean over them, up-down and left-right parts from `size.json`, outward and inward from `along.json`. Size of a photo = mean of the two notes, or the program's move where that gives more (not on road sets, where the program cannot read single photos). The common move of section 6 counts likewise.
- **Fits:** proof; no photo called wrong by both, whatever the side; at least 60% called right by one and right or "cannot say" by the other; both together find 5 of 8 planted faults, and size 1 in 3 of 4 readings; section 6 does not object.
- **Cannot be judged:** all else. Missed planted faults never mean "fine".

Made-up answers, 4,000 runs [M, `try.txt`]: fits / does not fit, matters / too little / cannot be judged. A reader sees size 1 in .85 (careful), .70 (middling), .22 (as in the DDAD pilots):

| | careful, KITTI, 13 photos | middling, KITTI, 13 | as in the DDAD pilots, KITTI, 13 | careful, NYUv2, 5 |
|---|---|---|---|---|
| good set | .54 / .00 / .05 / .41 | .24 / .00 / .05 / .70 | .02 / .00 / .03 / .95 | .70 / .00 / .01 / .29 |
| all places off, size 1 | .00 / .94 / .04 / .03 | .00 / .67 / .08 / .25 | .01 / .04 / .01 / .94 | .00 / .00 / .92 / .08 |
| half off, size 1 | .00 / .82 / .11 / .06 | .01 / .46 / .11 / .42 | .02 / .02 / .02 / .94 | .09 / .00 / .53 / .38 |
| quarter off, size 2 | .03 / .79 / .04 / .15 | .03 / .47 / .04 / .46 | .00 / .42 / .03 / .55 | .20 / .00 / .33 / .48 |

Half of these misfits go left or right. Sets of 4 or 5 photos miss much; there size 1 hardly counts.

## 6. A number without readers (`shift.py`)
The move that lays the outlines best on the photo's edges. Test on 24 left-out photos per set [M, `shift_test.json`]: on single photos a size 1 turn was read right in .45 (KITTI), .70 (DDAD), .10 (RELLIS-3D), .82 to 1.0 (others): too weak on roads. The common move of as many photos as the sample has was right in .98 or more of draws from those 24, never on RELLIS-3D.
So the common up-down move counts, not for RELLIS-3D: at half of size 1 or more, "fits" becomes "cannot be judged". It never improves a word.

## 7. What the paper may say
- **Fits:** "On SET two readers found planted faults in x of 4 readings at size 1 and y of 4 at double size. Both saw the measured depth lie on the photo in k1 of n places, one in k2 more (the other could not say); one reader called j wrong. This speaks against an up-down misfit as the source of the place part, not against a wrong distance or a camera place off along the view." Road sets, in addition: "A misfit too small for our readers could still give up to a share of .18 (KITTI), .17 (RELLIS-3D), .35 (DDAD)."
- **Does not fit, by a size that matters:** "On SET the measured depth lies about X px beside the things in k of n photos. If every place were off like that, it would give a share Y of the place part [1 or more: all of it]. The place part may come from the ruler, and we do not count SET as support." The row stays, marked.
- **Does not fit, too little to matter:** the first two sentences, and "SET still counts, with this note."
- **Cannot be judged:** "On SET our check missed faults that we had planted or gave no clear answer. A truth off by S would alone give its place part." If photos were called wrong by both: "Both readers saw the depth beside the things in m of n photos, but [not to one side / they missed too many planted faults / in one photo only]."
- **Always:** S, words and all counts per set; noted against planted sizes; "done after the results were known".

The check can only weaken our case or leave it. No score changed, no set dropped, nothing repaired. One run, always printed.

## 8. Seen before the freeze (left-out photos only)
- KITTI, maker's blind reading [M, `pilot.json`]: planted faults 2 of 2, no false alarm in 6.
- DDAD, three blind readers (`pilot.json`, `CHANGES.md`): size 1 in 2 of 9, double size in 3 of 3, false alarms 1 of 7.
- RELLIS-3D, maker: 0 of 3 found, 3 of 5 unplanted ones called wrong.
- **Expect "cannot be judged" for RELLIS-3D and most likely DDAD.**
- NYUv2: the program lays the depth 2 px left and 3 px up to fit [M, `shift_test.json`], more than readers let pass (2.1 px). Most of it is no move: outlines lie inside the things on all four sides, by 14 of 392 drawn px in the middle, nine in ten below 17; about 1 px of move is left [M, `inside.json`]. So `READER.txt` lets 24 drawn px pass if they are inside on all sides. "Does not fit, too little to matter" is still likely.

## 9. Order
Commit; then `run.sh`: `sample`, `draw`, `fetch`, `task` (ten agents); `collect`, commit the answers; `count`. The key stays on the cluster until the answers are committed.
