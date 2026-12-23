# K44 and X5.2: choices and commands, written before any real number
State 2026-12-23. **Built and self-tested on made-up data. Nothing has run on the cluster, and no real number of K44 or X5.2 exists.** Script: `code/x5_lens.py`. Rules and marks: `AMENDMENT_1.md`, then `SPEC.md`. They are not changed here.

## Words
- e, e_K, e_F = ln(MoGe-2's depth / truth), median per photo, with MoGe-2's own focal, the true focal and the ensemble's focal. L = e - e_K.
- a = ln S of a run - ln S of frozen MoGe-2, both at 1,200 tokens. New error = e + a (or e_K + a, e_F + a).
- *Home* = the judge's 673 photos (147 sites, five families). *Stop photos* = all 1,129 full stop photos (seven families). *Dev half* = 257 photos, 163 sites, seven sets.
- Example: own focal e = -.20, true focal e_K = -.05, so L = -.15. The old target asked for +.20. The new one asks for +.05.

## Choices the text leaves open

**Targets**
1. **Photo and settings.** e_K is measured on the same cut of the source photo as C1's targets: 2,400 tokens, half precision, no mask. The only change is `fov_x` = index field `fov`.
2. **The cut is written again.** In `train_c1.py` it sits inside `main` and cannot be imported. Checks: size and field of view of every view must repeat C1's index. With its own focal, the first 16 views of each folder must repeat the stored e within .01. The panel for the four members gets the same check on **all** 1,129 photos, in `preds` (step 7).
3. **Which views.** Full views and mild crops of training and stop sites. No picture of a gate site is opened. Gate-site lines stay in the index with their old e, because the site split needs them. `fit` never uses that e. **So never run `train_c1.py gate` on the new index.**
4. **The index.** C1's lines in C1's order, only `e` changed. JPEGs are links to C1's files. The draw of views and the augmentation are therefore the same as in S0 for the same seed.
5. **Drop rule not applied again.** `al` keeps its old value. `train_c1.load` would drop a view with abs(e_K) of 1 or more, so e is cut to .999999 there. The full value stays in `errors/`, and the count is printed.
6. **A view without e_K** (under 50 usable pixels): a training view keeps its old e, and more than 10 of these stop the job. A full stop photo without e_K stops the work, and the lead decides.
7. **Frozen ln S** is copied from C1's cache, since the pictures are the same. Targets of S0 and X5.2 then differ in e only.

**Gate K44**

8. C1's saved corrections: `gate.jsonl` of b0, b1, b2 (each run's best step), stop lines only, mean of three. Gate-site lines are not parsed.
9. Mean abs(L): absolute value per photo, then photos equal in a site, sites equal in a family, families equal.
10. Slopes: least squares on site means. The sd of e_K is taken over a family's site means (divided by n).
11. Interval: 2,000 draws of sites within each family, seed 0. Family means, sd and fit are repeated in every draw. 5 and 95 percent points. "Above 0" = the lower end is above 0.

**Home look**

12. `last.pt` of S0 and X5.2, seed 0, on the 673 home photos. Both runs get the same site draws. "At least .10" is the value on the data; "above 0" is the lower end of the 90% interval of the difference.
13. The two configurations must be equal except for the index. Each run must repeat its own logged last step on all stop photos within .002 per family, or no number is printed.

**P2s on the dev half**

14. **Checkpoint:** `best.pt`, as for C1. `train_c1.py` is unchanged, so "best" is the lowest mean over all seven families, for X5.2 against true-focal targets. If no step beats frozen MoGe-2 there is no `best.pt`, and `preds` stops.
15. **Seeds:** S0 0 and 1 (the same as X5.2), C1 0, 1, 2. S0's third seed is not used.
16. **Ensemble's focal.** Dev half: field `f` of the blind panel. Stop photos: geometric mean of the four members' focal lengths, the panel's own formula.
17. **Settings for e_F:** on stop photos those of C1's targets, on the dev half those of `predict.py`, because the stored e was made that way in each place.
18. **Constants:** one for each model, focal source and seed, from `shift` in `c1_score.py` on the 1,129 stop photos.
19. **Best of six:** abs(e) averaged over seeds, sites, then sets. Chosen three times: raw, after constants, on stop photos. "Each seed" = one X5.2 seed against that best model.
20. **Interval for the 5% marks:** 95%, 10,000 site draws, `compare` in `c1_score.py`, as in C1's scoring. P2s names no level. I read the amendment's 90% as meant for the slopes only.
21. **Mark (3):** all 1,129 stop photos, seven families equal, value on the data at least -3%.
22. **X5.2 is judged with the ensemble's focal only.** Its scores with its own and the true focal are in the file and decide nothing. The same holds for the true-focal scores of the others.
23. **Fifth member, report only:** .8 x mean of the four members' errors + .2 x the model's error, dev half. Printed plain and with the model's mean of each set made equal to the ensemble's.
24. Everything that is not PASS is FAIL. SPEC's report-only lines of the old gate are dropped with it.
25. Gate, home look and score each refuse to run twice. `preds` and `score` refuse without "go on"; `targets train` refuses without GO.

## Shared with K23
- K23 part C needs 402 of the 1,129 photos. The cut, the panel format and `predict.py` are the same, and all 1,129 ids differ. So K23's four result files are copied first, and `predict.py` adds only the other 727 photos.
- **Order:** let K23's job `c` end first. The other way round does not work without a filter: K23 wants exactly 402 rows in a file.

- **Open, K23's side:** `x3_autopsy.py crops` still stops at a match of .99 or less, so K23's job `c` can stop on a correctly cut photo. I did not change that file. K44 does not depend on it: without K23's files, step 6 runs all 1,129 photos itself.

## Commands, in order
Needed on the cluster in `code/ra`: `x5_lens.py`, `x3_autopsy.py`, `x4_focal.py` (new there), and `k23_photos.json` in `results/x3/K23/`. All jobs on ilab1, because C1's folders and S0's runs are on its local disk.

```
. /common/users/$USER/vo/env/bin/activate; export VO=/common/users/$USER/vo; cd $VO/code/ra
R=/freespace/local/$USER/train/c1/runs; N=/freespace/local/$USER/train/c1k; O=$VO/results/x5/K44; J="sbatch --parsable -w ilab1"

# 0  CPU, 10 s, .4 GB
python x5_lens.py selftest

# 1  GPU, about 5 min
$J --mem=40G -t 00:30:00 -J x5_stop gpu.sbatch python x5_lens.py targets stop

# 2  CPU, seconds. K44. STOP ends everything here
python x5_lens.py gate

# 3  GPU, .5 to 1 h. Only after GO
$J --mem=40G -t 03:00:00 -J x5_train gpu.sbatch python x5_lens.py targets train

# 4  GPU, about 1.6 h, 16 GB of GPU memory. S = s0_700 or s0_1000, by D34. The arguments are read from S0's own file
S=s0_700
D=$N/ark,$N/av2,$N/ca,$N/hs,$N/pi,$N/ta,$N/ms1,$N/ms2
args() { python -c "import json, sys; c = json.load(open(sys.argv[1])); print(*(f'{k}={v}' for k, v in c.items() if k not in ('dirs', 'key')))" $R/$1/config.json; }
args ${S}_0
$J -J x52_0 gpu.sbatch python train_c1.py fit $D $R/x52_0 $(args ${S}_0)

# 5  GPU, about 5 min. HOME STOP ends everything here
$J --mem=40G -t 00:30:00 -J x5_home gpu.sbatch python x5_lens.py home $R/${S}_0 $R/x52_0

# 6  Only after "go on". Two jobs side by side: GPU 1.6 h, and GPU about .3 h
$J -J x52_1 gpu.sbatch python train_c1.py fit $D $R/x52_1 $(args ${S}_1)
$J --mem=40G -t 02:00:00 -J x5_ens gpu.sbatch bash -c 'set -e; O=$VO/results/x5/K44; K=$VO/results/x3/K23/ens; mkdir -p $O/ens; python x5_lens.py crops; for m in metricanything_pointmap foundationgeo unidepth_v2 unik3d; do [ -f $O/ens/$m.jsonl ] || [ ! -f $K/$m.jsonl ] || cp $K/$m.jsonl $O/ens/; python predict.py $m /freespace/local/$USER/x5/K44/stop $O/ens U; done; python x5_lens.py dev; python predict.py moge2 $O/dev $O/dev U,K,S --focal=$O/dev/focal.json'

# 7  GPU, about 12 min. Prints checks only. Stops if one of the 1,129 cut photos does not repeat its stored error
$J --mem=40G -t 01:00:00 -J x5_preds gpu.sbatch python x5_lens.py preds $R/${S}_0 $R/${S}_1 $R/x52_0 $R/x52_1

# 8  CPU, under a minute. The one look
python x5_lens.py score

# 9  Keep the training records
for i in 0 1; do mkdir -p $O/x52_$i; cp $R/x52_$i/{log.jsonl,config.json,best.json} $O/x52_$i/; done
```
- **S0's settings** as planned in `X3_ideas.md`, section 2: lr 4.5e-6, `steps=700 warm=95 hold=230 tail=30 every=100`; for 1,000 steps `hold=325`. I could not read S0's real file. `args` prints it, so look at it before step 4.
- **After HOME STOP** do step 9 for seed 0 only.
- **Where the times come from:** `c2_views.py` needs .11 s a view; 2,248 stop views; at most 32,910 training views (16,455 full photos and at most as many crops; the exact count is not on the Mac). The judge gives .5 h for all views. Training: C1's log shows 14 images/s, so 67,200 samples take 80 min plus scoring. Predictions: 41 photos/s in K23's pilot. Four members: the judge's .3 h. The check on all stop photos in step 7: 1,129 x .11 s = 2 min. The other times are my guesses.
- **Sum:** 2.3 to 2.8 GPU hours to the home look at 700 steps, 4.4 to 4.9 to the end. The judge has 2.2 and 4.2.
- **Memory:** GPU 16 GB in training (C1's log) and about 4 GB for ln S (K23's pilot). GPU memory for steps 1 and 3 was not measured; the same job ran for C1.
- **Disk:** crops at most 8.3 GB in `/freespace/local/$USER/x5/K44`. Delete them after step 8.
- **Restart:** steps 1 and 3 skip finished folders, step 6 skips finished photos, all others start over.
- **Do not compare X5.2's logged stop errors with S0's.** They are measured against different targets.
- `gate` and `score` also run on the Mac with copied files: set `K44` (results folder) and `C1_RES` (`results/r4_C1/runs`).

## Self test (Mac, made-up data, 6 to 11 s, .36 GB)
| Part | Known answer | Got |
|---|---|---|
| Targets | `train_c1.py` itself makes the old index from 96 painted photos. e_K must be the painted size error | same in all 160 views |
| New index | only e differs; gate sites and dropped views unchanged; order, roles, shapes and frozen ln S as before | same |
| Crops | identical to K23's own `crops` | same pixels, depth, K and index line for the 3 photos both have |
| Low match | one training JPEG replaced by noise: `crops` goes on and counts 1 | same |
| Wrong cut | the second photo of the panel changed by .05 in error: `preds` must refuse | refused |
| `dev`, `preds` | every number in its own column; unreadable judge lines are never parsed; geometric mean focal | same |
| Slopes | .4, .2 and 0, .5 without noise | exact in every draw |
| GO, 20 worlds each | lens repair learned: GO. Noise, constant, size learned, or small lens error: STOP | 20 GO; 1, 2, 1 and 0 GO |
| Home look | rise .30, 0, .05 | go on, HOME STOP, HOME STOP |
| P2s | true gain; nothing; only a constant; stop sites worse; one seed only | PASS, then four times FAIL, each by the expected mark |
| Fifth member | 20% and 0 by hand | same |
| Order | second look, training without GO | refused |

Outside the script: the slopes equal a separate least squares fit on noisy made-up data, and the 1,129 stop lines of all three saved C1 runs can be read. No statistic of real data was computed. The made-up worlds are easy ones; the judge's rates stay the ones to quote.

## Must first run on the cluster
- MoGe-2 with `fov_x` on real source photos, and the eight loading processes (step 1 checks both).
- `lns`: loading `last.pt` and `best.pt`, C1's prediction loop, the dev photos one by one (step 5 checks it against the logs, step 7 against C1's stored corrections).
- `predict.py` on the two new panels (step 6).
- The judge's photo list against its fingerprints inside `views` (step 1).
- `train_c1.py fit` on the new index (step 4). `limit=20` gives a short trial in another run folder.

## Changes after review (2026-12-23, before any run)
**The reviewer's point is right.** `crops` stopped if the match r between a cut photo and its training JPEG was .99 or less. Correctly cut photos can fall below that, because of JPEG 95 and the resize to 700 pixels.

I repeated the test on the 20 demo photos of Depth Anything V2, written as `train_c1.py` writes them:

| Longest side | Photos | Below .99 | Lowest r | Below .99 when ten times darker |
|---|---|---|---|---|
| 1,024 | 19 | 1 | .989 | 12 |
| 1,600 | 19 | 2 | .972 | 13 |
| 1,920 | 17 | 1 | .980 | 11 |

The dark photos differ from their JPEG by only about .6 grey levels on average.

1. **`crops`:** the limit is gone. It prints the lowest r and how many photos are not above .99. r stays in the index file. It decides nothing.
2. **`preds`:** MoGe-2 with its own focal now runs on all 1,129 stop photos, not on every 50th. Each must repeat C1's stored error within .01. If not, the job stops before any file is written and names up to five of the photos.
3. **Self test:** two new cases, "Low match" and "Wrong cut" in the table above. The old check would have missed the wrong cut, because it looked at photos 1, 51, 101 and so on.
4. **Time:** step 7 is about 2 minutes longer.

No mark, choice or number of the rules changed.

## Limits
- The home look uses one seed. S0's third seed could show the seed noise of b_size, but the ruling does not ask for it.
- With ten sites in Argoverse 2, that family's sd moves a lot between draws.
- e_K changes the error, not the relative map's own faults. The old filter on `al` was made with MoGe-2's own focal.
- The dev half is exposed. A PASS needs a fresh test.

## Added by the lead after the review, before any number (13:13 EST)
Script reviewed twice, nothing blocking: `code/x5_lens.py`, md5 9fddb596a5c9296ca3abda6622252a14.
- **The login shell itself must be on ilab1** for steps 4, 6 and 9, because `args` reads S0's settings from /freespace there. If it prints an empty line, stop: the job would train with train_c1.py's default settings.
- Better support for the .01 check in `preds`: K3's pilot repeated MoGe-2's stored errors on up to 150 training and 37 stop views for each of seven families, largest difference .003 (`experiments/X1/K3/NOTES.md`).
- If a photo is named by a check, look at it first. No limit is raised without a written decision.
