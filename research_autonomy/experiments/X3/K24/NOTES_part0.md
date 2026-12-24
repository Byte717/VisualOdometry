# K24, part 0: builder's notes
Written 2026-12-23, 15:27 EST, before any score. Rules: `PART0.md`. Script: `code/x3_places.py`, md5 64bada08c112ddcef388e9fd4131aef7 (same file on the cluster in `results/x3/K24/part0`).

**State:** self test and check pass. `score` has not been run. No error by state was printed or looked at. Not reviewed, not committed.

## What ran
| Command | Where | Result |
|---|---|---|
| `selftest` | Mac and ilab1, 11 to 14 s | ok, same output on both |
| `check` | ilab1, 9 s | ok, all fingerprints match |

Logs: `results/x3/K24/part0/run/selftest.txt` and `check.txt` on the cluster.

**Check.** 163,200 draws per run, replayed with `train_c1.micro`. Never drawn: 2,692 / 2,672 / 2,712. The lists are rebuilt from the draws and the pictures, not only read from `lists.json`.

| Set | Photos | Videos | Places | Runs n / d / x |
|---|---:|---:|---:|---|
| main | 791 | 354 | 155 | 1,003 / 1,208 / 162 |
| apart | 464 | 236 | 104 | 563 / 687 / 142 |
| stop | 148 | 44 | 33 | |

- All photos are in `preds.jsonl`, no gate place is in a list.
- The three columns of ln S belong to b0, b1, b2: each repeats its own run's logged stop errors within .002, and no other run fits as well. A swapped column would have mixed up n and d.
- One-off comparison outside the script: my draws per view equal the judge's and the designer's in all three runs.

**Self test** (made-up errors, 20 tries each, true gap .9; no real photo).

| True P | Verdicts | Median P, main / apart |
|---:|---|---|
| 0 | video 20 | .00 / .00 |
| 1 | photo 20 | .98 / .97 |
| .5 | open 17, photo 2, video 1 | .50 / .50 |
| no gap | unread 20 | |

- Limits, set before the first run: at least 19, 19, 17 and 19 right. The .5 case is exactly at its limit. So I ran 400 tries per case outside the script (before the crop fix below; the code of the number did not change). At .5: open 376, photo 20, video 4. At 0 and 1: 400 of 400.
- It also tests by hand: states, N and G, all verdict lines and their order, every refusal, and the whole write and print path of `score`.

## Open readings and how I settled them
1. **Photos usable only as a crop (43).** They have no prediction and are never scored. But if their crop was drawn, they count as "another photo of the video". My first version left them out. It gave 790 photos instead of 791, and the check stopped. The text says "another photo of its video was drawn", so counting them is the literal reading, and it gives the fingerprint. Their likeness is read from the full view on disk.
2. **Limits of *apart*.** Exactly 20 s counts as far enough, r of exactly .6 does not. Time is rounded to 2 decimals and r to 3, as in the script that made the list. Four n runs (three photos) have r = .600 after rounding. I did not test the list without rounding.
3. **A run that fails the limits of *apart*** is left out for that photo. It does not count as drawn.
4. **"Drawn"** means trained on. The few draws left in the sampler's queue at the end of a run do not count.
5. **N as a percentage** = 100 (U / D - 1): how much larger the error is when the photo itself was not drawn. ln(U / D) is printed beside it.
6. **"P above .5 in *apart*"** uses the point value of P, not its interval. The power script did the same.
7. **Seed 0** starts anew for each set. Training places are drawn first, then stop places.
8. **Interval of P** = smallest and largest c that fit. A note is printed if it reaches -2 or 4, has a hole or is empty.
9. **The seven big places** are counted by full views in training. All photos give the same seven. 148 places and 659 photos of *main* remain.
10. **Second run.** The script refuses if the result file exists, and also if `part0/SCORED` exists. So another file name does not open a second look.

## For the reviewer
- **What I saw.** While looking at the format of `preds.jsonl` I printed its first three rows raw. They are ARKitScenes training photos with C1's ln S. They are in no set of this test. I saw no MetricScenes row.
- **The false verdicts at P = .5 lean one way:** photo 5%, video 1% in my made-up world. The cause is probably the skewed interval of G with only 33 stop places. The rules are not changed.
- My made-up world is milder than the judge's (no chance factors per place and state). It tests the code. It is not a new power estimate.

## The one score (lead only, after review and commit)
On ilab1, in `results/x3/K24/part0`, with the environment active, about 12 s:

    python x3_places.py score score.json reviewed

It repeats the check first and writes the file before it prints. If the connection breaks, read `score.json`; do not run it again.
