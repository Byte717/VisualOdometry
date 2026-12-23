# K3 and K4: choices written before any score (2026-12-23)
Specification: `context/driver/X1_ideas.md`, sections K3 and K4 (marks fixed at 7509483; K3's Amendment 1 at 53f5918 is built in). Nothing is changed here. Code: `code/x1_trunk.py`. Work folder: node disk `x1/K3/full` on ilab1; small files in `results/x1/K3`.
Where the text was open I took the simplest reading. Nothing below was chosen by looking at the dev half.

## Data
- **Training views:** `train_c1.load()` on the full list of eight target folders, view 0 only, roles `train` and `stop`. The script asserts that no gate site is in the list and that K4's memory holds `train` sites only. 16,455 train views (2,280 sites) and 1,129 stop views (165 sites), seven families.
- **Dev photos:** all 330 photos of the `dev` half of the Block B panel, ten families, 198 sites. The frame filter of the common rules (al < .25, |e| < 1) is applied to training views only, not to dev photos.
- **Judge half:** the photo list is cut to `dev` before any picture is opened. The truth file holds both halves; judge rows are dropped by id as it is read.
- **MoGe-2 on the dev half:** the existing no-intrinsics runs already hold `e_med` and `lpm`, so nothing is rerun there.
- **MoGe-2 on the training views:** one run on the *source frames*, with the crop and the settings of the stored error e (2,400 tokens, one picture at a time). The script recomputes e and stops if more than 1% of the views differ by .01 or more.
- **Why not the stored 700 px pictures:** a first pilot used them, and MoGe-2's scale moved. Median change of its error by family: CARLA +.08, TartanAir +.07, ARKitScenes +.05, PanoInfinigen +.03, Hypersim +.02, MetricScenes +.01. TartanAir pictures are not even resized, so JPEG at quality 95 alone does this. lpm and e must come from the same run, or lpm - e is wrong by that amount. Found on training views, before any head was used.
- **The other trunks** see the same source frames, because the dev photos are not recompressed either.
- **Token counts:** MoGe-2's dev runs used more tokens than its training runs. This does not matter: on each side lpm and e come from one run, so MoGe-2's own scale cancels in lpm - e.

## K3, open choices
| Point | Choice |
|---|---|
| DINOv2 weights | `facebook/dinov2-large`, 518 px, its own full input size (37 x 37 patches) |
| SigLIP 2 | picture encoder only, 384 px, 27 x 27 patches |
| V-JEPA 2 | 256 px. The still photo is repeated 16 times, as the model card says for single pictures; features averaged over time, 16 x 16 patches |
| Layer | last layer after the final norm, for all three |
| 8 x 8 grid | adaptive average pooling of the patch grid; "mean" is the mean of all patches. No class token |
| Licences | Apache 2.0, Apache 2.0, MIT, read from the Hugging Face cards; none is gated. Revisions are pinned in the script |
| Head | features standardised with training statistics, linear layer to 256, learned position per cell, one learned query with 4 heads, layer norm, log aspect added, MLP 257-256-1 with 10% dropout |
| Training | mean absolute error, AdamW 3e-4, weight decay .05, batch 256, 3,000 steps, cosine. Same for all trunks. No search over settings |
| Sampling | C1's mixture: families equal, MetricScenes photo part twice the video part, sites equal, frames equal |
| Step choice | lowest mean absolute error on the stop sites (families equal, sites equal), checked every 100 steps, for each seed |
| Five seeds averaged | the five *predictions* are averaged, then the error is taken |
| Ensemble's error | `e_ens` of the Block B truth file |
| "Within-family" | errors minus their family mean, pooled over the ten families. Images equal in a site, sites in a family, families equal. Not the mean of ten separate correlations, because FIORD has 2 sites and HAMMER 4 |
| Paired interval | the same 2,000 site draws for all trunks; family means are recomputed in each draw |
| Overall verdict | each trunk gets its own. K3 passes if at least one passes and is killed only if both are killed |

Two trunks are two looks. Both are logged.

## K3, Amendment 1: how it was built
| Point | Choice |
|---|---|
| "Control's spread above .20" | point value of the 518 px DINOv2 head's within-family sd |
| Share | within family p = c + a t + b E, weights as above, family means recomputed in each draw. p = head's ln depth, t = lpm - e, E = `e_ens`; share = b / a |
| Extra controls | DINOv2 at 378 px for SigLIP 2, at 224 px for V-JEPA 2. DINOv2's position table is interpolated by the library |
| Two controls | PASS needs PASS against both. KILL needs KILL against both, each with the upper end of its own share drop below .20. Else "not resolved" if an old KILL mark was met against either control, else inconclusive |
| "KILL now also needs" | applies to both old KILL marks (correlation and spread) |
| Positive control | the same head on MoGe-2's own patch features: last layer after its norm, 8 x 8 grid plus mean, from the run that gives lpm. Dev photos: same settings, features only. "Includes 0" is read as: lower end at or below 0 |
| Not read | overrides everything, a PASS too |
| Hold | `k3` runs only with the word `reviewed` as last argument |

## K4, open choices
| Point | Choice |
|---|---|
| Measured metres of a cell | median depth of the cell's known pixels x (view width / 8) / true focal length. At least 10 known pixels, else the cell is not in the memory |
| Closeness | cosine after subtracting the memory's mean feature |
| "16 closest from at least 4 sites" | the nearest entry of each of the 4 nearest sites, then the 12 nearest of the rest. This is the closest set of 16 that obeys the rule |
| Weights of the vote | 1 / (distance + .001) |
| Ensemble's metres across a cell | median ensemble depth of the cell x (photo width / 8) / ensemble focal, both from the blind panel |
| "30% closest" | mean distance of the 16 matches; 19 of 64 cells |
| Covered | at least 8 of those 19 cells lie within a factor 1.5 of the photo's correction c |
| Dev photos used | all of the dev half, not only the 100 Stage 1 photos |
| Block B's rule | its three limits (spread 1.5, correlation .3, coverage 50%), on covered photos, around the source's own mean, not within families, as in `b_score.py`. Weights follow the X1 common rules |
| Shuffled labels | measured metres permuted over all cells of a family, 20 times; mean spread of the 20 |
| Whole-photo lookup | mean feature, 8 nearest training photos from at least 4 sites, label = the photo's median ln metres across its known cells (at least 8 known) |
| "Better than both controls" | smaller spread of the source error on the same covered photos (point values) |
| Overall verdict | one per trunk (DINOv2, SigLIP 2). K4 passes if either passes |

## Guards
- `k3` and `k4` are the only steps that read dev truth. Each stops if its result file exists.
- A pilot work folder has an empty dev list, so a pilot cannot touch a dev photo.

## Order of a run
`views` and `cells` (CPU), then `x1_k3_run.sh full` as one GPU job, then `k3` and `k4` (CPU, seconds). Argoverse 2 and ARKitScenes frames were copied from ilab3 to `x1/K3/src` on ilab1 (train and stop sites only; the other sources are links).

## Self test (made-up data, `python x1_trunk.py selftest`, all as expected)
- **K3, heads trained on made-up features.** Own mistakes: PASS (drop 1.00, sd ratio .97). The control's mistakes: KILL (drop .000, share drop .001 [-.020, .022]). Own mistakes, 2.2 times larger: the old marks would kill, the amended ones give "not resolved" (share drop .97). Control spread .25: not read. MoGe-2 head without shared error: not read. A PASS against one control but not the other: no PASS.
- **K4.** Patches that show what they are: PASS (ratio .22, correlation -.09, coverage 1.0). Empty features: KILL (ratio 2.10, not better than shuffled labels).
- Also checked: weights, intervals, medians and the share against plain formulas; the 4-site rule against brute force; every mark at its limit; a stop site in the memory raises an error.

## What K3 can show (`power`, made-up errors on the dev half's families and sites, no truth read)
Families count equally and FIORD has 2 sites, HAMMER 4, ETH3D 5. So 198 sites are worth only **74**. Ensemble spread .12, of which a .08 part is shared by all DINO heads; 300 repeats. "Common" = share of the heads' noise variance that is the same for all heads.

| Head spread | Common | Trunk shares nothing: PASS | Trunk shares all: KILL | shares all: not resolved |
|---|---|---|---|---|
| .15 | 0 / .6 | .90 / .95 | .39 / .72 | .49 / .21 |
| .17 | 0 / .6 | .86 / .92 | .25 / .67 | .57 / .26 |
| .20 | 0 / .6 | .62 / .73 | .14 / .40 | .59 / .36 |

A false PASS came in at most 1% of the repeats. At a head spread of .20 the test is "not read" in 17% of them anyway.

## Pilot (150 train and 37 stop views per family; no dev photo; 16 minutes on one A4500)
- **Stored error repeated:** MoGe-2 on the source frames gives e again, median difference .00000, largest .003. So lpm and e belong together.
- **Grid is the right way round:** noise in one cell of the picture changes that cell of the grid most, 16 of 16 for each of the five trunk settings.
- **Heads learn** (stop sites, families equal, mean absolute error in ln metres; a constant gives .876). DINOv2 .224, at 378 px .227, at 224 px .243, SigLIP 2 .235, V-JEPA 2 .290, MoGe-2 features .173. All seeds stop between step 300 and 1,700 of 3,000. Correlations with any model's error were not looked at for these heads.
- **Positive control works on the stop sites:** the MoGe-2 head shares .64 [.43, .88] of MoGe-2's own error. This is the only sharing number computed so far, and only on stop sites.
- **K4 labels:** known cells 98% ARKitScenes, 67% Argoverse 2, 98% CARLA, 99% Hypersim, 75% MetricScenes, 97% PanoInfinigen, 95% TartanAir (full list). All 64 cells of every dev photo have ensemble depth.
- **K4 matching:** on stop cells the vote correlates .91 with the measured ln metres; median error .30 against .91 for a constant. Matched patches look alike (cars with cars, food with food, wood with wood); pictures `results/x1/K3/pilot/matches_*.jpg` on the cluster.
- **Rehearsal** of `fit`, `lookup`, `k3`, `k4` with random features and random truth: runs to the end, says "not read" and KILL, and refuses a second look and a missing `reviewed`.
- **Speed:** MoGe-2 10 pictures a second, DINOv2 41 (518 px), 73, 163, SigLIP 2 55, V-JEPA 2 20. Heads 100 s a trunk. Full-size lookup 30 s and 10.5 GB on the card. **Full run: about 75 minutes on one GPU**, 8 GB of features on the node's disk.

**Warning from the pilot.** A head spread near .22 in ln metres on the stop sites (mean error, not spread) suggests the control may land near the .20 limit on the dev half. Then K3 is "not read". V-JEPA 2 is about 1.2 to 1.3 times worse than its controls here, so on spread alone it may miss PASS. Nothing was changed for this.

# Stage 3, the run (written 2026-12-23 11:58 EST, before any score)
- **Review:** `ready_to_score` true, no blocking points; Amendment 1 was checked in the finished code. The reviewed files have sha1 `0a7d66d7...ad69` (`x1_trunk.py`) and `29323ea7...8201` (`x1_k3_run.sh`). I compared both on the Mac and the cluster: equal. No code is changed.
- **Job:** 2101005, one GPU on ilab1, `x1_k3_run.sh full`, started 11:56. It reads no dev truth. `views` and `cells` are those the reviewer checked.
- **The one look:** `python x1_trunk.py k3 <work> $VO/results/x1/K3/full/k3.json reviewed`, then `python x1_trunk.py k4 <work> $VO/results/x1/K3/full/k4.json`. Only these two paths are used. The hashes are compared once more just before.
- **If the job breaks** between a step's two output files (the reviewer's restart fault), that step's own files are deleted and the step is run again. If MoGe-2 does not repeat the stored error, the run stops.
- **Rounding:** the marks are applied to values with 4 decimals. A value within .00005 of a mark is named in the result.
- **One trunk KILL, the other INCONCLUSIVE:** the script calls K3 "NOT RESOLVED". The specification has no overall word for this, so both trunk verdicts are given. X1.9 gets no support either way.
- **K4's error contains the ensemble's focal error,** because the specification measures a cell with the ensemble's own focal length.
- **Ending (14:00 EST):** job 2101005 ended at 13:09 with exit 0, no restart. Hashes compared again, then `k3` and `k4` were run once each at 13:50. Results in RESULT.md and `result.json`. Nothing above was changed after the scores were seen.
