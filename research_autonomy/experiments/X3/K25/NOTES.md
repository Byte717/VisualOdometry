# K25 notes, written before any real number (2026-12-23)

> **Lead, 2026-12-23 13:41 EST (D60):** K25 is **not closed** (the driver advised closing it, `X9_ideas.md`, section 2). It costs about 10 GPU minutes and its code is reviewed, so it runs last, when a GPU is idle. Written before any score: averaging the three seeds' *outputs* gains .93% [.70, 1.20] on the seven exposed sets, so a KILL of part A is expected. Marks and code do not change.

Rules: `AMENDMENT_1.md` (it rules), then X3.2 in `context/driver/X3_ideas.md`. Script: `code/x3_average.py`, md5 `fd104892fd67d7b7c924d8a0ca38cabc`.
**Status: built, self-tested on made-up data on the Mac. Not reviewed, not run on the cluster, no real number computed.** The cluster login is closed.

## Words
- e = ln(predicted depth / truth), median per photo. S = the number that turns the relative map into metres.
- **A** = equal average of the weights of b0, b1, b2. **M** = midpoint between A and untouched MoGe-2.
- New error = stored e + new ln S - frozen ln S. Example: e = .10, frozen ln S = 1.00, new ln S = .95 gives .05.
- "Seeds" = mean of the three runs' absolute errors. Example: +.1, -.1, +.1 give .1, not .033.
- Gain = 100 x (1 - new / old). Example: .10 to .097 is 3%.
- Own constant = the number that, added to all errors of a model, makes its mean absolute error on the stop sites smallest.

## Choices the text leaves open

**Photos**
1. *Stop views:* all 1,129 full views (v = 0) of C1's stop sites, seven families. The text says "all", so views that share a poster or street with training stay in. K23's cleaned list is not used.
2. *Dev rows:* `half` = dev in the blind index of the Block B panel. Site = its `scene` field. The run stops unless there are 330 photos, 198 sites and ten families. No photo is dropped for a large error.
3. *What is read of closed photos:* no picture and no score is used. The site split needs the index lines of all C1 sites, and MoGe-2's result files also hold judge photos. Those lines are read and dropped at once, by role and by id, as in K5. The self test gives such lines absurd errors and no picture file.
4. *Preparation:* stop views as in `train_c1.py gate` (batches of 32), dev photos as in `c1_panel.py` (one at a time). C1's own functions are called.

**Weights**
5. The files hold 16-bit numbers. They are turned into 32-bit, averaged and saved in 32-bit.
6. The forward pass is C1's own, which computes in 16-bit where C1 did. This is the same for all six models.
7. C1 trained only the copied encoder. `average` stops if any other part of a `best.pt` differs from MoGe-2 (rounded to 16-bit), if two files are the same, or if the three configurations differ in more than the seed.

**Statistics**
8. Photos equal within a site, sites equal within a family, families equal. MetricScenes photos and video are one family, as in C1.
9. Constants: `c1_score.shift`, one per model, fitted once on the stop views. They stay fixed in the redraws, so the intervals leave out the constants' own uncertainty.
10. "Seeds after constants": each run gets its own constant first, then the absolute errors are averaged.
11. Interval: `c1_score.compare`, 10,000 redraws of the sites within each family, same draws for both sides, seed 0, 2.5 to 97.5%. "Above 0" = its lower end is above 0.
12. Marks are read on unrounded numbers. A needs both of its gains, M all four. KILL = any of them below 1%, whatever its interval.

**Print only, decides nothing**
13. *Average of the three outputs:* mean of the three ln S, compared with the seeds. It gets its own constant in the same way.
14. *Seed disagreement:* mean absolute difference between two runs / mean absolute error of one run, same weights as the gain. For bell-shaped errors this is the share in the judge's note. With r = the runs' own variance / the shared variance, the share is sqrt(2r / (1 + r)) and the gain of averaging is 1 - sqrt((1 + r/3) / (1 + r)). Example: r = .097 gives .42 and 3.0%; r = .031 gives .245 and 1.0%.
15. *"All without KITTI and without HAMMER":* two tables, each leaves out one of them. The constants do not change.
16. A against MoGe-2 is printed raw and after constants, like all lines.

**Guards**
17. `predict` prints no error. It compares only stop-site values with C1's training records: frozen ln S (limit .02) and each run's family errors at its best step (limit .002). Both limits are K23's. If one fails, no predictions are written.
18. `score` needs the word `reviewed`, needs complete predictions, and refuses a second look.
19. `results/r4/c1`, `c1_eval.sh`, gate sites and judge photos are not used. b0 to b2 are run again.

## Commands, in order

On **ilab1**, because the stop views and the run folders are on its local disk. First copy `x3_average.py` to `code/ra`, next to the C1 and K5 scripts. The lead decides the place in the queue.

```
export VO=/common/users/$USER/vo; . $VO/env/bin/activate; cd $VO/code/ra
R=/freespace/local/$USER/train/c1/runs; W=/freespace/local/$USER/x3/K25; O=$VO/results/x3/K25

# 1. self test
python x3_average.py selftest

# 2. keep the three files on shared storage; each pair of sums must be equal
mkdir -p $O/weights; for b in b0 b1 b2; do cp -n $R/$b/best.pt $O/weights/${b}_best.pt; sha256sum $R/$b/best.pt $O/weights/${b}_best.pt; done

# 3. average, then predict (one GPU job, prints no error)
sbatch --parsable -w ilab1 -t 00:40:00 -J x3_K25 gpu.sbatch bash -c "python x3_average.py average $R $W && python x3_average.py predict $R $W $VO/data/r4/B/blind $VO/results $O/preds.jsonl"

# 4. after the review and after the log says DONE: the one look
python x3_average.py score $O/preds.jsonl $O/result.json reviewed
```
Then copy `preds.jsonl`, `result.json` and the job log to the repo. `A` and `M` in `$W` can be rebuilt from step 2.

| Step | Time | Memory | Basis |
|---|---|---|---|
| 1 self test | 11 s | .36 GB | measured on the busy Mac |
| 2 copies | under 1 min | 2 GB of disk | guess |
| 3 average | 1 to 3 min | 7 GB RAM, 2.5 GB of disk | guess, from about 300 million weights |
| 3 predict | 5 to 10 min | 4 GB on the GPU | stop views: K23's 41 photos/s and 3.8 GB; dev part is a guess |
| 4 score | under 1 min | under .5 GB | the self test does the same work five times |

## Checks done on the Mac

**Self test, passed.** Made-up errors, "expected" from the formula for bell-shaped errors. Gains after constants, 4,000 photos:

| Case | A over seeds: got / expected | M over seeds | M over MoGe-2 | Verdicts with the real photo counts |
|---|---|---|---|---|
| Runs differ much, C1 repairs half | 15.4 / 15.1 | 12.2 / 12.7 | 18.9 / 19.1 | A PASS, M PASS |
| Runs nearly equal, C1 adds random change | 0.0 / 0.0 | 4.2 / 4.2 | -1.6 / -1.5 | A KILL, M KILL |
| Averaging worth 2% | 2.2 / 2.0 | -17.6 / -18.0 | 14.9 / 14.8 | A not shown, M KILL |
| Averaging removes only a constant | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | A KILL (raw gain above 3%), M KILL |
| C1 adds only random change, runs differ | 6.1 / 6.1 | 13.2 / 13.3 | -3.2 / -3.0 | A PASS, M KILL |

- The last case is the hole the judge closed: M beats the seeds and still loses to MoGe-2.
- While building, two verdicts I had typed in by hand were wrong (M in case 3, and A in a first version of case 5 whose true gain was 2.4%). The formula and the code agreed. I corrected the first and gave case 5 larger run differences. No rule or code of the score changed.
- One file three times gives that file. MoGe-2 with itself gives MoGe-2. `average` repeats both checks on the real files.
- A small table worked out by hand, the marks at and beside their limits, a missing photo, a missing review and a second look: as they should be.

**Not in the script, done once beside it**
- `average` and `predict` ran end to end with a tiny linear stand-in for MoGe-2, on the CPU. There A must equal the average output (gap 1e-8) and M the midpoint (gap 2e-6). Three wrong weight files were refused.
- A recount with other code on made-up data: same constants, same gains, interval ends within .2 points.
- 14 faults put in one at a time (wrong baseline, wrong sign, constants from the dev half, gate sites kept, A and M swapped and others): the self test caught 12, the stand-in run the other 2.

## Must first run on the cluster
1. `average` on the real files: names of the parts, the three stops of point 7, memory.
2. `predict` on the GPU: real pictures, 16-bit computing, the two limits of point 17, time and memory.
3. The real folder names of the panel and of MoGe-2's results. They are taken from K5's command.

If a limit in point 17 fails, find the reason. Do not loosen it.

## Known before scoring
- C1's result on the seven full sets, which contain these dev photos: gains of 10.4, 10.4 and 12.6% for the three runs, and most of it equal to one constant (`experiments/R4_final/C1/RESULT.md`).
- Mean stop-site errors of the three best steps: .1036, .1021, .1020, MoGe-2 .1641. b2's best step is 1,360, the other two 1,700.
- I did not open C1's saved errors per photo.

## Limits
- FIORD has 2 dev sites and HAMMER 4, and each is a tenth of the score. The script prints this beside the intervals. Intervals from so few sites are rough and probably too narrow.
- The dev photos are exposed. A PASS is not a prototype pass and not evidence for mark F.
- "Not shown" is not "no effect": by the driver's estimate a true gain of 3% passes only half of the time.

## Added by the lead after the review, before any score (13:13 EST)
Script reviewed, nothing blocking: `code/x3_average.py`, md5 fd104892fd67d7b7c924d8a0ca38cabc.
- **Known before scoring, complete list.** This replaces the shorter one above. The dev photos lie in ten families. Seven are in C1's verdict sets, three (ZEDD, RELLIS-3D, FIORD) are not, but C1's result on all ten is known: KITTI +41.6%, DIODE +15.4, iBims-1 +13.8, DDAD +5.6, HAMMER -2.0, ETH3D -9.4, NYUv2 -21.7, ZEDD +28.4, RELLIS-3D +2.4, FIORD -18.6 (`experiments/R4_final/C1/RESULT.md`). M is compared with MoGe-2 on these same families.
- **RESULT.md must say:** a PASS is not a prototype pass, not evidence for mark F, and does not change C1's verdict; A's PASS does not say that A beats MoGe-2; a KILL does not say that C1's training is useless.
- **Power for M is weak** (reviewer's made-up worlds): a true gain of 5 to 6% passes in 21 of 60 worlds and is killed in 8. So a KILL or "not shown" for M is weak evidence. A useless average is killed in 60 of 60.
- **Keep with the result:** md5 of the eight scripts, SHA-256 of `preds.jsonl`, `A` and `M`, GPU name. One look, at exactly the path named in step 4.
- MoGe-2's picture mean and spread are stored in best.pt too, so b0 to b2 use them rounded to 16 bits. C1's gate did the same.
