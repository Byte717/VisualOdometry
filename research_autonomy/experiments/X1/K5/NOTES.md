# K5, build notes. Written 2026-12-23, before any score

Script: `code/x1_offset.py`. Marks: `context/driver/X1_ideas.md`, section 4, K5. They are not changed here. This file only fixes what the text leaves open.

**Question.** Fit a simple linear model on frozen MoGe-2 features that predicts the correction each photo needs. Does it carry over to an unseen data set better when every data set's average is taken out first?

**Symbols.** e = median ln(predicted depth / true depth) of a photo. Target y = -e. p = predicted correction. New error = e + p.

## Open choices (the simplest reading each time)

| # | Left open | Choice |
|---|---|---|
| 1 | "Class token plus mean patch token" | The two put side by side: 1,024 + 1,024 = 2,048 numbers. Last encoder layer, after its norm. The class token is the one MoGe-2's own scale head reads. |
| 2 | Input size | C1's: 12 fixed shapes of about 1,200 tokens (`train_c1.prep`), given to the encoder without further resizing |
| 3 | Which views | Full views only (v0), as in K3. No mild crops. |
| 4 | Which sites | Role `train` only. Roles come from `train_c1.load` on all eight target folders. Stop and gate sites are not used at all, not even to choose the penalty. The script stops if one appears. |
| 5 | "Family" | The seven C1 families. MetricScenes photos and video are one family, PanoInfinigen indoor and nature are one family. |
| 6 | "Family's mean" | Photos equal within a site, sites equal within the family. The same weights are used in the fit, with families equal. |
| 7 | Feature scale | Each feature divided by its within-family spread in the training families. Same scale for all arms. |
| 8 | Ridge penalty | 18 fixed values: 10^-2 to 10^6 in half steps, and "infinite" (features off). Chosen for each arm by leaving out each *training* family in turn and taking the lowest family-equal mean abs(e + p). The family under test is never used for this. The larger penalty wins a tie. |
| 9 | "Predict with no offset", arm (b) | p = b · (features - average of the training families' mean features). Nothing is added. This works on one photo from an unknown source. Centring on the unseen family's own mean would need many photos of it, so it is not used. |
| 10 | Arm (a) | One pooled fit with an intercept |
| 11 | Arm (c) | The same ridge fitted on the family means only, one point per family, with an intercept. In no mark. |
| 12 | Reported beside them | `constant`: arm (a) with the features off, i.e. the mean correction of the training families. In no mark. |
| 13 | "Lowers abs(e) by at least 3% over the held-out families" | One number: mean abs(e) by site, then family, then over the seven families; gain = 1 - new / old. Interval: 2,000 draws of sites within each family, predictions fixed. |
| 14 | "At least 3 points more than (a)" | Difference of the two gains, point value. Its interval is reported but is not in the mark. |
| 15 | "No gain" in a family | Point value of the gain at or below 0 |
| 16 | Exposed dev half | Trained on all seven families. Photos from the *blind* copy of the Block B panel, dev rows only; no truth file and no judge photo is opened. MoGe-2's result files also hold judge photos; those lines are skipped by id. e = MoGe-2's stored `e_med`, unknown camera. No filter on these photos. Reported per family and in all. **No mark uses it.** |
| 17 | C1 audit | `bench.within_family.slope` from `code/c1_audit.py`. It does not exist yet, so the script can only say "KILL, if the audit ... (pending)". Step `verdict` adds it later without computing anything new. |
| 18 | If a pass and a kill hold together (gain from one or two families only) | The kill stands |
| 19 | One look | `score` refuses to run if the result file exists |

Also reported, in no mark: slope and correlation of p against y inside families. This does not depend on choice 9.

## What the marks can and cannot show
Self test (`python x1_offset.py selftest`) on made-up data, all as expected:
- A shared size relation plus misleading family offsets: PASS.
- Offsets only: KILL with a low audit slope, "pending" without an audit, BETWEEN with a high audit slope.
- A relation whose sign changes from family to family: the same as offsets only.
- A shared relation without offsets (both arms learn it): BETWEEN.
- The closed-form ridge equals a direct solve. Adding any constant to a family leaves arm (b) unchanged. A gate site is refused.

How often the marks decide by chance: 200 made-up worlds each, 7 families, 200 features, site counts like ours.

| World | PASS | first half of KILL | BETWEEN |
|---|---|---|---|
| Offsets only (sd .20, noise .12) | 1 | 130 | 69 |
| Offsets only (sd .10, noise .15) | 1 | 142 | 57 |
| Shared size effect of sd .08, offsets .10, noise .12 | 137 | 0 | 63 |
| Shared size effect of sd .05, offsets .10, noise .14 | 70 | 4 | 126 |

- A false pass is rare. A true but small effect often ends as BETWEEN. In the third world 51 of the 63 misses fail only the clause "3 points more than (a)", which depends on how seven offsets happen to fall. In the fourth world most misses fail the 3% itself (96 of 130).
- With no effect at all, the first half of the kill mark is reached only about two times in three, because gains near zero fall on either side of 0 by chance. So BETWEEN is weak evidence *for* the idea.
- The interval is over sites with the seven families fixed. It says nothing about an eighth family. CARLA has only 6 training sites.

## Pilot (Slurm 2100850, RTX A4500, one minute). No score was computed
300 photos per family by hash, 80 dev photos. The errors e were not written to disk.

- **Speed:** 52 photos a second, 3.2 GB. The real run has 16,455 training photos and 330 dev photos: about 6 minutes of GPU. The fits take a few minutes on 4 CPU threads.
- **Sites, role `train`:** ARKitScenes 381, Argoverse 2 332, CARLA 6, Hypersim 175, MetricScenes 651, PanoInfinigen 704, TartanAir 46. No photo of a gate or stop site was opened; `load` only reads their index lines to give out the roles. All 330 dev photos have a MoGe-2 score.
- **Right token:** MoGe-2's scale head on the saved class token gives C1's stored frozen ln S (median gap .0002, correlation .99999).
- **Largest gap .07, all in CARLA, explained:** for the three widest shapes `Branch.forward` rounds to a token grid one column off (19 x 62 becomes 19 x 63), so C1 resizes such photos once more. The features here skip that; on the four worst photos they agree with a float32 CPU run to .0005. C1 does the same thing in training and scoring, so its comparison is fair. Nothing was changed there.
- **Repeatable:** the same photos in other batches differ by .5% of a feature's spread.
- **Pictures looked at:** `pilot_train.jpg`, `pilot_dev.jpg` in `results/x1/K5` on the cluster. Not cut, right family. Upright, except at least three of the eight ETH3D dev photos, which lie on their side in the benchmark itself (corrected 11:27).
- **Whole fit on the real pilot features with made-up targets** (`planted.log`):

| Made-up target | gain of (b) | gain of (a) | families without gain | Verdict |
|---|---|---|---|---|
| Shared size relation + offsets | +32.3% [30.5, 34.2] | +26.8% | 1 | PASS |
| Offsets only | 0.0% | -3.8% | 7 | first half of KILL, audit pending |
| Sign changes from family to family | -0.1% | -8.9% | 7 | first half of KILL, audit pending |

These numbers say nothing about the real question. They show that the code finds an effect that is there and rejects one that is not.

## Changes after the review, 2026-12-23 11:12 to 11:30 EST. Before any score
The reviewer found nothing that blocks. No mark, arm or fit changed. New script md5 `113d7cca...` (was `d0af3581...`).

1. **Dev photos prepared like the training views.** They now go through `c1_panel.prep` (long side at most 700 pixels, JPEG 95), the same repair as Amendment 5 of C1. The input shape is taken from the shrunk size. This changes the dev half only, which is in no mark. On the 80 pilot photos the dev features moved by 20% of a feature's spread; the 2,100 training features did not move at all.
   *Left as it is:* the dev error e is still MoGe-2's stored `e_med` on the original photo.
2. **Completeness check.** `score` stops unless there are exactly 16,455 training and 330 dev photos.
3. **Records.** `score` writes `records.jsonl`: e and every arm's prediction for each photo.
4. **C1 audit, exact source.** `bench.within_family.slope` in the file that `c1_audit.py` writes from the `panel/` files (not `panel_orig/`) of the C1 winner, seeds 0, 1 and 2. The winner is the configuration chosen on stop sites by the C1 protocol.
5. **Reading rules, fixed now.** Report how many families got the penalty "infinite", so that "the features carry nothing" can be told from "the features mislead". BETWEEN is not support for the idea. A PASS says nothing about an eighth family.
6. **Checks after the change (ilab1).** Self test: same numbers as before. The whole `score` step on made-up data with the real photo counts: the records give the table back to 1e-9, and a second look is refused.

## To score (once, after review)
On ilab1, in `code/ra`, with T = `/freespace/local/$USER/train/c1`, W = `/freespace/local/$USER/x1/K5`, V = the project folder:

    sbatch --parsable -w ilab1 -t 00:30:00 -J x1_K5 gpu.sbatch python x1_offset.py features $T/ark,$T/av2,$T/ca,$T/hs,$T/pi,$T/ta,$T/ms1,$T/ms2 $V/data/r4/B/blind $V/results $W
    python x1_offset.py score $W $V/results/x1/K5/result.json
    python x1_offset.py verdict $V/results/x1/K5/result.json <c1 audit json>      (after C1's own scoring)
