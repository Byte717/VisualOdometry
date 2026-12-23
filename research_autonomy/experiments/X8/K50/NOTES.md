# K50, build notes (2026-12-23, before any score)
Rules: `AMENDMENT_1.md`, filed 13:29 EST, before any code. Script: `code/x8_floor.py`. **Not run on real data. No number of K50 exists.** The code still needs an independent review.

**Words.** p = a head's ln depth, t = true ln depth, E = the average's error `e_ens`. Share = b/a from p = c + a·t + b·E inside sets. Example: a = .9 and b = .45 give a share of .50: the head repeats half of the average's error.

## Order of events
| EST | What |
|---|---|
| 13:29 | Ruling filed |
| 13:49:40 | Last change to the script |
| 13:50 | K3 scored by its own agent (`experiments/X1/K3/RESULT.md`) |
| 13:56 | I read K3's result, for the section "Known before scoring" |

So no choice below was made with K3's numbers.

## Choices the ruling leaves open
| Point | Choice |
|---|---|
| Place | The `scene` name, as in K22 |
| "Without any MegaDepth frame" | No id starting with `amd_` in the full index of `ms1` and `ms2`, also counting frames the C1 filter removed. The same rule holds for stop places |
| Recipe | `heads` of `x1_trunk.py`, unchanged. Inside B: PanoInfinigen and MetricScenes equal, photo part twice the video part. Inside A: four sets equal |
| Head names | `dinov2_A`, `dinov2_B` (378 px), `siglip2_A`, `siglip2_B` (head 4) |
| Marks | Read on values with 4 decimals, as in K3. A limit counts as met when it is reached exactly |
| "Without HAMMER and ZEDD" | The same code on the other eight sets, equal weights, own 2,000 draws. The marks use only its point value |
| DINOv2-on-A minus head 4 | Paired: the same draws for both |
| Head spreads | Inside sets, also divided by the average's spread, to compare with the table in the ruling |
| "K3 not scored" | The script stops. The look is not used up |
| K3's control not above 0 | Verdict NOT READ. The truth is not opened and no share is computed. This uses up the look |
| Paper sentence | Printed whatever the marks say |

**My additions. They can only stop the run:**
- A's train places must be 381, 332, 175 and 46 (counts from K5).
- Heads and score must come from the same two script files (sha1).
- Photos, places and the average's spread must equal K3's file.
- No judge row, gate place or locked ETH3D scene may be in the lists. Locked scenes are found by name.
- The look counts from just before the truth is opened. A crash after that leaves a `k50.json` without a verdict, and only the lead may remove it.
- No new heads after the look.

`fit` prints counts, chosen steps and seconds. The stop-place errors go only into `*_fit.json`. They are from training sets and in no mark.

## Commands, in order (ilab1)
**Keep K3's features until the heads are fitted.** They are on ilab1's node disk, and K3's result says they may be deleted. K50 needs `views.jsonl`, `dev.jsonl`, `moge.npz` and the `_views.npy` and `_dev.npy` files of `dinov2_378` and `siglip2`.

1. Copy `code/x8_floor.py` to `$VO/code/ra`. Then set up:
   `export VO=/common/users/$USER/vo W=/freespace/local/$USER/x1/K3/full O=/common/users/$USER/vo/results/x8/K50; . $VO/env/bin/activate; cd $VO/code/ra`
2. `sha1sum x8_floor.py x1_trunk.py`. Expected: `d809a8deb1fdbedd8a8c9ada10d199f48c686675` and `0a7d66d7f85e645c046e45a4d5918ade78a4ad69` (K3's reviewed file).
3. `ls -l $W/{views,dev}.jsonl $W/moge.npz $W/{dinov2_378,siglip2}_{views,dev}.npy /freespace/local/$USER/train/c1/ms{1,2}/index.jsonl`
4. `python x8_floor.py selftest` (CPU). It must end with `ok`.
5. `sbatch --parsable -w ilab1 --mem=16G -t 00:45:00 -J x8_k50 gpu.sbatch python x8_floor.py fit $W $O`. The log must end with `EXIT 0`. After a break, send the same command again: finished heads are skipped.
6. **Only after the code review, once:** `python x8_floor.py score $W $O reviewed` (CPU). It writes `$O/k50.json`.

If the reviewer changes a script, delete the heads in `$O` and repeat steps 2 to 5.

**If K3's features are gone:** make them again in a new folder with K3's steps `views`, `moge`, `feats dinov2_378` and `feats siglip2`. By K3's pilot speeds that is about .7 GPU hour, so about .8 in all. Above 1 GPU hour K50 is dropped.

## Expected time and memory
| Step | Time | Memory |
|---|---|---|
| Self test | 29 s on the Mac (measured) | .5 GB (measured) |
| `fit` | about 7 minutes plus reading, .12 GPU hour. From K3's 100 s per trunk; an upper guess, since each head sees fewer photos | about 4 GB RAM, 2 GB on the card (estimate) |
| `score` | seconds, no GPU | under 1 GB (estimate) |

## Self test (made-up data only)
Dev half with the real numbers of photos and places per set. Head answers with slope .7, set averages far off on purpose. 20 worlds each.

| Head 4 repeats | Expected | Came in |
|---|---|---:|
| all of the error | mark 1 | 20 of 20 |
| nothing | mark 2 | 17 of 20 |
| .56, quiet head | both marks | 20 of 20 |
| .56, loud head | number only | 18 of 20 |
| all in HAMMER and ZEDD, nothing elsewhere | number only | 20 of 20 |
| nothing in HAMMER and ZEDD, all elsewhere | number only | 20 of 20 |

- **Also checked:** every mark at its limit, and share, difference and spread against a plain regression.
- **Whole chain** with really trained heads on made-up features. True shares 1, .50, .75 and 0; found .97, .51, .73 and .02. K3's control at exactly 0 gives NOT READ while the truth file does not even exist.
- **Refused as they should be:** a missing `reviewed`, a second look, K3 without a score, wrong counts, judge rows, locked scenes, heads made by other code, new heads after the look.

**The judge's table again,** with this code and the judge's world generator (60 worlds each, so about ±.06):

| True share (head spread / average's) | Mark 1: ruling, here | Mark 2: ruling, here |
|---|---|---|
| 1.00 (1.2) | .98, 1.00 | 0, 0 |
| 1.00 (1.7) | .85, .82 | 0, 0 |
| .75 (1.5) | .37, .43 | 0, .02 |
| .50 (1.5) | .03, .05 | .17, .10 |
| 0 (1.5) | 0, 0 | .90, .90 |

**Faults put in one at a time: 39.** The first version of the test missed one (a head trained on the wrong sources) and saw another only by a side check (photos equal instead of places equal). Both tests were repaired. The repaired test caught 38 of 39. It missed a wrong sign of MoGe-2's error in the training target, because noise in the target does not move a share. I added a check of the stop-place error, and that fault is now caught. After this last line I repeated only that fault and the clean run, not all 39.

## Known before scoring
- **The dev half is exposed.** The average's spread inside sets is .163, and HAMMER and ZEDD hold 65% of its variance with 27 of 198 places (judge's figure).
- **K3 is NOT READ** because its DINOv2 control's spread is .246. The ruling does not use that limit. K3's MoGe-2 control has a share of .71 [.55, .86], so **K50 can be read.**
- **K3's heads, trained on all seven families:** share .74 [.43, 1.00] for DINOv2 at 378 px and .46 [.25, .78] for SigLIP 2. Their spread is 1.5 times the average's.
- **So a plain number is the likely result.** Head 4 has fewer sources than K3's SigLIP 2 head. If its interval reaches as far as there (.21 down, .31 up), mark 1 needs a share of about .71 or more, and mark 2 one of about .31 or less.

## Limits
- See the ruling for what each mark does not show. In short: not the cause, not strong models, not set averages, never support for claim 1.
- **A and B differ in more than being listed:** kind of place, number of places, rendered or real. The four shares cannot separate these.
- The interval covers the dev places, not the draw of training places or the five seeds.
- Some landmarks in B may be MegaDepth places that the index does not name (K22's note).
- **The slope a is not printed,** because the ruling does not list it. If a head hardly follows true size on the dev sets, a is small and the share becomes large and unstable. A very wide interval is the sign.
- **Not checked:** the real B counts 692 and 566 (the run asserts them), the number of stop places, time and memory on the cluster, and whether the features are still there. I did not log in.

## Added by the lead after the independent review, before any head was fitted (14:02 EST, 2026-12-23)
Script reviewed, nothing blocking: `code/x8_floor.py`, md5 19a8795f0cfea84a46a1fd1be7028ea8, sha1 d809a8deb1fdbedd8a8c9ada10d199f48c686675. The reviewer's own recount agrees to within rounding in 5 made-up worlds.
- **The slope a is not printed.** The ruling does not list it, and a change would void the review. So a share below 1 can also mean that the head follows true size less, above all in HAMMER and ZEDD.
- **The "95%" interval is somewhat too narrow:** it held the true share in 87 to 90% of made-up worlds, and in 78 to 82% when slopes differ between sets. RESULT.md must say so.
- PanoInfinigen went through C1's MoGe-2 filter too, not only MetricScenes: a weak link between B and one member of the ensemble.
- B is worth about 750 places by weight, not 1,245.
- K3 is NOT READ because of its spread limit; the ruling does not use that limit. K3's MoGe-2 control has a share of .71 [.55, .86], so K50 may be read.
- One look, at `results/x8/K50`. If it stops after the look file is made, it is not repeated.
