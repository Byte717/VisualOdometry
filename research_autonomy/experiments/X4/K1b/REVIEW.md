# K1b, independent review before the score (2026-12-23): ready, no blocking point

## Minor points
- LIMIT OF THE FIXED TEXT, not a code fault; best written into NOTES.md before the score. Q1 can PASS with nothing added if object steps AND host steps are off by about .15 on average in the same direction. Gd, G2 and G5 share one fit, so the host's average offset stays in R5 but is removed from R0. Made-up data, nothing added: average offsets .15 and .15 give X .13 to .14, X_R .04 to .05, PASS. Offsets .10 and .10 give X .07 to .09, X_R .02 to .03, 'not shown'. The report prints only mean sizes. Suggestion: after the score, compute the signed weighted means of Gd, G2, G5 and G0 (MoGe-2) from the rows in result.json, report only. If Q1 is PASS and the mean of G0 is about .10 or more in size, RESULT.md must say that the PASS may come from this.
- The builder's two warnings are right (one made-up run each here). Own errors .05: KILL, Travel 'not shown'. Own errors .08 with nothing added: KILL number's upper end .035, so no KILL, and Travel YES with a_A .33. By formula the KILL number without any effect is about .33 x the own-error spread, before the interval. RESULT.md must say that a Travel YES can come from the object's own step error alone.
- NOTES.md says all 33 faults are caught. That is true for that list, but the self test is not complete. I put in 16 other faults: 6 caught, 10 missed. Missed: G0 put into the joint step fit; the original left in the copy's band; KILL against the copy only; KILL against the host only; a family passing by X alone; the look-gap half read from X; Q3 on R5 instead of G5; step0 taken from the object; the per-family averaging line (my fault there may not change any number); the swapper without Q3. The code itself is right on all ten: by my own recomputation for the joint fit, KILL, the families, the look-gap half and the averaging; on the real pictures for the copy's band; by reading for Q3's target, step0 and the swapper. No change needed before the score. NOTES.md should not claim more than its list.
- In 14 of the 614 pictures the band's median depth is NEARER than the object (true step up to +1.74), because something near stands beside it. K41's .15 rule looks at the covered pixels, not at the band. One such far-out step carries most of its own weight in the cubic fits (largest leverage .85 in the joint fit, .88 in the host fit; two points above .2 in each). By formula an error of 1.0 there moves the other pictures' residuals by about .008 on average. Too small to change a verdict; worth a line in RESULT.md.
- The 'smaller look gap' half is uneven over the families: ARKitScenes 60 of 78, Hypersim 138 of 222, PanoInfinigen 81 of 202, TartanAirV2 28 of 112. Families count equally, so this mark leans on 28 TartanAir pictures. It is a point value, as the text says.
- D79 calls K1b's canvas '420 x 560'. In fact K1b has eight canvas sizes. I checked UniDepthV2's rounding fault for all eight: none is hit, and no stored map is one pixel wide. Correct the wording in D79 or NOTES.md.
- The scoring command does not call keep-job. The run takes about 10 s inside a 20 s foreground wait, so this is fine as it stands. If the call breaks off, look for result.json before trying again; the script refuses a second run once the file exists.

## Numbers of the reviewer
No score was made: I formed no error, gap, correlation, slope or mark on real pictures. Predictions were opened only to check shape, missing values and constant maps, without the truth. No builder file was edited. Neither SCORED nor result.json exists. Script md5 359f6ff11a96c78748195def55fd47f6, the same on the Mac and in code/ra.

PLACES AND PILOT HOSTS (own code, K1's original pilot list, only family, site and photo name read)
- 40 pilot hosts, 8 a family. My pilot flag equals the script's on all 677 lines; 45 lines are marked.
- Left: ARKitScenes 70, Hypersim 113, PanoInfinigen 113, TartanAirV2 72, MetricScenes photos 11 (does not count). In families that count: 368 hosts, 614 pictures, 334 host sites, 206 donor places.
- All 677 hosts and 293 objects have the role train by the C1 lists. No object stands in its own place. The lists equal K41's.

PICTURES (own geometry on all 677 of arm 5, 293 of arm 1, 293 of arm 2, 407 of arm 8)
- Depth of the pasted object = own depth + Z_T - Z_A: largest difference .0000 in arms 2 and 5. In arm 1 the median difference from the photo's own depth is .0008, largest .006.
- Depth and colours in band and out equal the untouched photo exactly. Size and focal length exact.
- foot: identical in all 677. out: overlap .985 or more. band: median overlap .89; the script counts every pixel the object touches, about 1 to 2 px more than my plain mask. in: always inside the shrunken mask.
- Original object inside the copy's band: 0 pixels in all 293.
- Arm 8: same size within 2 px, same depth, places spread over the whole picture, out free of the object.
- Contact sheet: 16 of 16 look right.

PREDICTIONS AND LOGS
- MoGe-2 2,306, UniDepthV2 1,606, UniK3D 1,606. All shapes right, no missing values, no constant map, all made after the pictures. All jobs ended with EXIT 0. Arm 1 check in the log: .00129 (limit .003).

MARKS (all written again from the text with plain loops, own fits, ranks and draws; 11 made-up experiments)
- Largest difference of any point value: 4e-14. This covers X, X_R, each family, the smaller-gap half, the KILL number, copy minus original, G5, R5, R2, R0, a_A, a_B and X1.7.
- Interval widths .89 to 1.18 of mine (300 draws of mine against his 2,000).
- Verdicts for Q1, Q2, Travel, X1.7, 'not read' and the label are the same in 11 of 11. The cases include PASS, KILL, not shown, no effect in PanoInfinigen, 39 ARKitScenes hosts and both 'not read' rules.
- Not tested by a second program: Q3's R2 and the 'what opens' lines (read in the code only; they follow the text).

Q3 FOLDS (own count): 325, 263, 359, 265 and 353 training pictures by donor place, no place on both sides. By host place 165 to 246. As in NOTES.md.

SELF TEST: unchanged code passes on ilab1 with the real trees. Of my 16 faults, 6 were caught and 10 missed (see minor).

My scripts and logs are on ilab1 in /freespace/local/$USER/x4/K1b_review.
