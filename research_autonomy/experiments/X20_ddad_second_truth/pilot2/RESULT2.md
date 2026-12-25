# X20, last pilot: result
2026-12-25. 8 scenes of DDAD from 8 drive groups not used before, 106 photos of Table 4, frozen rules (`SPEC2.md`, commit 6fdf4e9), one run and one blind recount. No depth model, no GPU. Label for everything: **registration only**.

## Result
**X20 ends. No verdict on DDAD's laser, and no further try.** This was fixed before the run.

The frozen count says "X20 ends: halves, shift_by_fifth" (gates 4 and 5b). The blind recount says "X20 ends: gate 4". **Gate 4 fails in both counts, and that is enough.** On gate 5b they do not agree.

| Gate | Needed | First count | Blind recount | |
|---|---|---|---|---|
| 1 Right photo | 95% | 100% | 100% | passes |
| 2 Photos against pose file | turn .2, direction 2 degrees | .03 and .40 | .03 and .41 | passes |
| 3 Usable photos | 60%, 7 scenes with 3 | 61% (65 of 106), 8 scenes | 66% (70 of 106), 8 scenes | passes, just |
| 4 Halves agree | .012, at least 6 scenes | .0038, but only **4 scenes** have 3 photos with both halves | .0014, but only **5 scenes** | **fails: too few** |
| 5a Shift of 5.5 rows is seen | .8 to 1.2 | .93 (scenes .81 to .98) | .94 (.80 to .96) | passes |
| 5b The same in each fifth alone | .7 to 1.3 | **.59**, .97, .94 (from the middle of the photo down) | .79, .95, .96 | **not agreed** (fails / passes) |

The scatter of the scene values is .0157 (one-sided 95% ends .0093 and .0282), in the recount .0203 (.0126 and .0366). Both are above .015, so X20 would have ended even with all gates passed.

| | 000163 | 000171 | 000181 | 000182 | 000191 | 000192 | 000193 | 000198 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Value, first count | -.0386 | -.0105 | .0050 | -.0184 | -.0153 | -.0308 | -.0425 | -.0157 |
| Value, recount | -.0479 | -.0084 | .0030 | -.0134 | -.0119 | -.0403 | -.0525 | -.0197 |
| Usable photos | 7 of 16 | 15 of 16 | 13 of 16 | 6 of 16 | 3 of 8 | 5 of 6 | 3 of 12 | 13 of 16 |
| Steady share of the laser pixels | .22 | .14 | .12 | .34 | .18 | .21 | .06 | .27 |
| Scored share | 0 | .05 | .04 | 0 | 0 | .04 | 0 | .04 |

(Value: ln laser / motion depth. Scored share: median over all photos of a scene; 0 where fewer than half of the photos are usable.)

## Does the recount agree?
- **Final word: yes** (X20 ends, gate 4).
- **Scene values: yes** by the rule: within .01 in at least 7 of 8 scenes. But the differences are larger than in the first pilot (up to .010, there .003), because fewer pixels carry a value.
- **Gates 1 to 4 and 5a: the same. Gate 5b: no.** The middle of the photo is the weakest part in both counts (.59 and .79), but only the first count puts it below .7. The cause was not looked for, because it cannot change the word.
- The recounting agent used its own programs and saw none of our results. After its freeze it had to fix a stop of the image library on one photo; no gate changed.

## Reading
- **The repaired shift test works for the road:** .97 and .94 in the two lowest fifths. In the middle of the photo it is doubtful (.59 and .79).
- **Too few pixels:** a photo's scoring pixels stand for 4 to 5% of its laser pixels at best, and 41 of 106 photos are not usable. The method is too thin for DDAD's photos.
- **The values must not be used as a finding about the laser.** In 7 of 8 scenes the laser depth is 1 to 4% shorter than the motion depth. Without a passed test this can come from either side.
- What remains from both pilots: photos, lens data and pose file belong together (turn .03, direction .3 to .4 degrees).

## What this means for the paper
- How much of DDAD's shared place part comes from its laser stays **unknown**. X20 gives no number for it, neither for nor against.
- TB1's question stays open for DDAD. This way of answering it is used up.

## Cost
This pilot: 1.16 GB; processor time 1.2 hours (run .8, recount .4). X20 in all: 3.06 GB and 4.0 hours. Tests before the freeze about .6 hours (estimate).

## Files
`SPEC2.md`, `FROZEN2.txt`, `CHOSEN2.json`, `RESULT2.json` (output of the frozen count), `RECOUNT2.md` (the recount's report).
