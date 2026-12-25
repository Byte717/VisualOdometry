# X25: do the verdicts of Table 5 hold when the models get fewer image tokens? (2026-12-24)

**Question.** X22 showed that the verdicts of Table 5 depend on how the photos are fed. A second choice that papers rarely state is the number of image tokens (how finely a photo is cut up inside the model). X17 (40 KITTI photos): 3,600 instead of 1,800 tokens move the error of MoGe-2 by −.028 without the camera. Does the word of a verdict (ahead, not shown, behind) change between about 1,200 tokens and the most that each model allows, on whole and on cut photos?

**Allowed by.** The team lead, for the owner (D146, D160): at most 4 GPU hours, at most 4 GPUs at once, iLab, no download, one run, one fresh reviewer for what differs from X22.

## What is taken from X22 unchanged
Models, weights and code folders with their checks, photo list, loader, frames W (whole) and L (cut), cameras U and K, truth, score, the 99% rule for a lost map, places, weights, redraws, the constant .0407 (`code/x22/run.py`, `code/x22/judge.py`, `experiments/X22_table5_uncut/SPEC.md`). `code/x25/run.py` imports that runner. The locked ETH3D scenes are refused by name.

## What is new
| | few | middle | most (as published and as in X22) |
|---|---|---|---|
| MoGe-2, MetricAnything | 1,200 tokens | 1,800 | 3,600 |
| FoundationGeo-1.1 | 1,200 | 1,800 | 2,500, its own limit |
| UniDepthV2-L, UniK3D-L | level 0: 200 to 240 thousand pixels, 1,020 to 1,224 tokens | level 3: 320 to 360 thousand, 1,633 to 1,837 | level 9: 560 to 600 thousand, 2,857 to 3,061 |

- **Few:** all photos, W and L.
- **Middle:** every 20th photo of a set, the same photos as the control, W and L. Description only.
- **Most:** not run again on all photos. Whole photos: X22's records. Cut photos: the published errors. Every 20th photo is run again as a control.
- **DIODE** (771 photos, 20 places) is added, because fewer tokens change it although the loader does not: one frame, which stands for whole and cut (team lead's yes, about 23:09 EST). Its camera is the one of the benchmark and of the published runs, 1,321 pixels in width and height; otherwise T1 could not hold. The lens that its photos show, 1,336 by 1,321 (X15), is run beside it as description (camera J).

## Controls (one fails: no verdict)
- **T1** most tokens on cut photos give the published errors back: each model, U and K, middle |difference| at most .001, at most .005 in each set.
- **T2** most tokens on whole photos give X22's own lines back: middle at most .001, at most .005 in each set, as T1. (X22's own cut photos, a sound run, missed the published errors by .00051 and by .0021 in one set; and the graphics card may differ from X22's.)
- **T3** the setting works: every line carries the tokens asked for, and few against most tokens move the error of the middle photo by more than .001.
- **T4** nothing lost: no line missing, at any level; at most 1% of a set without a usable map; a lost photo is left out for all.
- **If a control fails with DIODE,** the same controls are read again without it. If they then hold, DIODE is left out for all, this is said first, and the six sets of X22 are judged. DIODE is the one set that X22 never ran. The words at most tokens are then those of the six sets; on cut photos three of them already differ from Table 5 (UniDepthV2-L with U, U+ and K+: not shown instead of behind).
- T1 to T3 are read once early, on the control photos of the first half, which run first. If one fails, the rest is stopped.

## Verdicts (`code/x25/judge.py`)
17 for whole and 17 for cut photos, on average over the seven sets: the constant with the true camera; each of the four models over MoGe-2 and over MoGe-2 plus the constant, without (U, U+) and with (K, K+) the true camera. Word: "ahead" if the interval lies above 0, "behind" if below, else "not shown". Every model is set beside MoGe-2 at the same end of its range.

**Places on DIODE, two countings.** As in Table 5 its 20 scans are the places; only so do the most tokens give the printed table back. Asked for by the team lead: its 6 scenes as places, as in S5 of the paper. Both are printed in full.

**Steady words.** The word is also taken with 20 other seeds of the redraws. A word is steady if at least 19 of 20 give it. Known before the run: UniK3D-L over MoGe-2 without the camera on whole photos is not steady at most tokens ("not shown" with our seed, "ahead" with most others). It is on the border from the start, whatever the tokens do.

**A change is firm** only if, in both countings of DIODE, the word changes and ends at the same word, the change of the gain is shown, and both words are steady. Three cut verdicts start from different words in the two countings (over MoGe-2 without the camera: FoundationGeo-1.1 ahead or not shown, UniDepthV2-L behind or not shown; over MoGe-2 plus the constant with the camera: UniDepthV2-L behind or not shown). For them too the word must change in both; both starts are then named.

**Main marks,** for each frame:
1. How many of the 17 change their word from most to few tokens, and which.
2. For each such change, whether the change of the gain itself is shown (paired interval without 0). A word can change by a hair; only a shown change may be put down to the tokens. The paper must give both counts.
3. How many turn round (ahead to behind, or back).

**What it may be called,** for whole and for cut photos separately, over all sets run (the program prints it). "The tokens change verdicts" only if at least one word change is firm; it names which. "No verdict changes" only if no word changes in either counting. Between the two: "words change on the border", with both counts. Not shown never becomes "no effect". If the six sets without DIODE give another list of changed words, both lists stand in the same sentence.

**Description only:** the constant without the camera; set by set; signed errors; own size errors; the best constant of MoGe-2 at few tokens; the middle level.

## Limits
- [E] only: these photos were used before. Five of the 19 models of Table 5; both Depth Pro 2 among those not run. The paper never says that the count of Table 5 was redone.
- Few and most are the ends of what the models allow, not the same number for all: at the top the Uni models and FoundationGeo-1.1 get fewer tokens than MoGe-2. For UniDepthV2-L and UniK3D-L the level also sets the size of the picture they see.
- The constant was fitted at the most tokens on cut photos.
- With 34 verdicts some words can change by chance alone; marks 2 and "steady" are there for this. Because the same photos are used at both ends, even a very small change of the gain can be shown; its size is always printed.

**Forecast of the lead, before any run.** Words that change: cut photos 3 of 17 (range 1 to 6), whole photos 3 (1 to 6). At least one with a shown change of the gain: 80%. The constant with the true camera stays "behind" on cut photos 90%, on whole photos 75%. MetricAnything stays ahead of MoGe-2 without the camera on both 85%. None turns round: 85%.

## Order and budget
Timing on made-up pictures first (below). Then one run, each model in two halves. `judge.py --controls`, then `judge.py` once. A blind recount from this page by another agent. Hard stop at 4 GPU hours in all, tries included; each job has a time limit so that their sum stays under it. A job stopped by its limit is continued from its file, only within the 4 hours. Repeated only for a fault in the program, which is then named. Records go to `results/x25/`; X29 reads them only after RESULT.md is committed.

## Before the run
- `test_judge.py`: 13 made-up cases with a known answer.
- Two reviewers: one read everything that differs from X22, the other the later additions for DIODE. They found no fault in the runner. Taken over before the commit: steady words, the limits of T2, the rule for a failure of DIODE alone, one sentence per frame, the count over both countings, starts that differ, missing lines of the middle level and of camera J.
- Timing on made-up pictures (RTX A4000, the slowest card there; five jobs, .08 GPU hours). Hours for the whole list, without reading the photos:

| | few | middle | most |
|---|---|---|---|
| MoGe-2 | .50 | .73 | 1.59 |
| MetricAnything | .52 | .75 | 1.64 |
| FoundationGeo-1.1 | .56 | .79 | 1.12 |
| UniK3D-L | .41 | .52 | .79 |
| UniDepthV2-L | .41 | .51 | .79 |

  So few for all photos 2.40 hours, middle and most for every 20th photo .47, together 2.9 plus reading. `launch.sh` gives ten jobs whose limits add up to 3.83 hours. At most 4 run at once.
- Reader test on the cluster, without a model: on 2 photos of each of the six sets the whole and the cut photo are the same arrays as in X22; DIODE gives one frame of 768 by 1,024 with the lens 1,321.4 by 1,321.7.

## Notes added at 23:24 EST on 2026-12-24, while the run goes on (no rule changed, no verdict read)
Another agent wrote a second counting program from this page alone (`blind_recount/recount.py`, own random numbers), before any result. On two made-up sets of records it finds the same firm changes and the same sentences as `judge.py`. It adds:
- **Words that cannot become firm, because they are not steady at most tokens.** Whole photos: UniK3D-L over MoGe-2 without the camera (known above), and UniDepthV2-L over MoGe-2 plus the constant with the camera, if DIODE is counted by scenes ("behind" with 62 of 100 seeds). If one of these two changes, the page says so and gives the size, never "firm". On cut photos with six sets only, UniK3D-L over MoGe-2 without the camera is on the border too.
- **Readings that this page left open, fixed now as `judge.py` has them:** a photo is lost if one of the five models gives no usable map at few tokens with U or K; the 1% counts photos lost for any model; if only six sets are judged, firm asks the same of that one counting.
- `judge.py` checks the tokens written at few and middle, not at most, where T1 speaks. The number at most tokens (2,500 for FoundationGeo-1.1, 3,600 for the other two) will be read from the records and given in RESULT.md.

## Note on the machines (2026-12-24 23:58 EST, before any verdict was read)
ilab3 gave one card at a time. With the yes of the team lead, who quotes the owner's "Yes, idle desktops OK", the jobs that had not started run on idle lab desktops outside Slurm (RTX 4060, 8 GB) through `code/x25/desk.sh`: one job per desktop, only with nobody logged in and the card idle, under nice, and the job gives way within seconds if somebody logs in. Program, photo list, levels, rules and the limit of 4 GPU hours stay as they are; at most 4 cards at once, the one on ilab3 included. T1 to T3 are read for each half, so for each machine, besides the reading per model. A half that fails them on a desktop is not used; it is run again on the cluster if the hours allow it, otherwise the model is reported as not read. A model that does not fit into 8 GB stays on the cluster. Host and card of each job go into RESULT.md. State at this moment: MoGe-2 and MetricAnything, half 0, done on ilab3 with T1 to T3 holding; FoundationGeo-1.1, half 0, running there.
