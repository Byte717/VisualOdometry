# X14: what the repair changed after the review (2026-12-24, before the freeze)

No photo of the sample was opened; names were only used to keep them out. No depth model ran, nothing online.

| Finding of the review | Checked | Done |
|---|---|---|
| 1 must: "does not fit" ignores size | right: 2 of 5 photos called wrong to the right gave the word | Two words, border at a share of .25 (half of S). Readers note how far (percent of a box). `count.py` turns it into a share |
| 2 must: "fits" by luck at size 1 | right (their odds came out again) | Size 1 must be found in 3 of 4 readings; pilot-like reader added to the table; faults told by size |
| 3 must: photos both call wrong, mixed or to different sides | right: four cases gave "fits" | "Fits" only without such a photo; own count, own sentence; sides "outward" and "inward" |
| 4 must: "does not fit" without proof | right | Each reader must find 2 of the set's 4 planted faults |
| 5 should: camera off along the view | right; their numbers came out again (DIODE .17 m, NYUv2 .16, ETH3D .28, DDAD .72, KITTI 3.3) | Sized for all ten sets (`size.py along`), in the table; the paper sentences name it as not covered. Not planted, see below |
| 6 should: bent dot rows betray a planted shift | right, seen in a drawing | The fault goes into the depth map (`geo.planted`); dots and outlines come from the new map. Tests: one straight grid, no new holes |
| 7 should: sentences say too much | right | "Both in k1, one in k2", one-reader "wrong" told; what readers cannot see on road sets (.18, .17, .35 at 3%); share if all places are alike |
| 8 small: order of writing, directions | right | Files written in the order of the reader's numbers, one time stamp; each kind and size once up, once down; own folders without the key |
| 9 small: "one sweep", "many sweeps" without record | right, I found none either | Words of `PANEL.md`; the other seven stay [K], not to be printed |

**Refused or done otherwise**
- *"NYUv2 lies about 3.9 px down and to the right."* The reading is right, the meaning is not. Each side of the things read alone (`inside.py`, new): outlines lie inside on all four sides (right 2, left 3, down 1, up 3 px); about 1 px of move is left. So the readers' allowance for "inside on all sides" got a number that covers it: 24 of 392 px.
- *Size X from the program, notes only as a stand-in.* The program alone could then turn "matters" into "too little" and so improve a word. Now the larger of both counts; on road sets the notes alone.
- *Up-down part only.* The left-right share is added. It is small, but a very large left-right misfit is not lost. A side word covers 45 degrees; its up-down part is the root mean square over them.
- *Plant the fault along the view in place of the double-size shift.* No. It would take away a double-size fault, on which the proof for DDAD rests, and change the test after the pilots.

**Added:** `run.sh` (all steps, tried from end to end on left-out photos with made-up answers), 5 agents per reader, `try.txt` (odds), 19 new tests. `size.json`, `shift_test.json`, `pilot.json` are untouched; `units.json` has new fields, the old ones are the same. The sample is the same as before; only the directions of planted faults changed.

**My blind trial of the new sheet:** 8 drawings of left-out photos from the dry run, answers saved before the key was opened. Planted, 4: found 2 (ZEDD shift size 2, noted 18%; NYUv2 shift size 1, noted 13%, planted 14% at the near quarter), "cannot say" 2 (RELLIS-3D size 2; iBims-1 size 1, a bare wall without boxes). As filed, 4: right 2 (iBims-1, ZEDD), "cannot say" 1 (RELLIS-3D), **called wrong 1 (DDAD, up, 9%)**. The review's blind reading of 10 DDAD drawings: size 1 in 2 of 6, double size 1 of 1, no false alarm in 3.
- 2026-12-24 (sample of X14 drawn once after commit e36201a): key sha256 b5561ccaa6a0f0edd959b922a756babd288f76134d6fd342aad2fe516005f299; 130 drawings per reader; key stays on the cluster until the answers are committed.
