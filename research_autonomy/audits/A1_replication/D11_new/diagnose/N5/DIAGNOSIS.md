# D11_new diagnosis, task N5_S8: 8 DIFFERS rows

Paper: `PAPER_d11b.md` (= `reports/PAPER_DRAFT.md` at 0c1aa34). The blind classes stay as they are; this page only gives the causes.
Runs: CPU, `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B`, from `research_autonomy/`. Outputs are next to this file.

| id | N row | printed | blind | source (trusted) | cause | correction |
|---|---|---|---|---|---|---|
| M622.1 | N945 | within .0006 | .00051 | .00051484 | LIST_ERROR | none |
| M639.8 | N940 | 6 of 20 | 3.4 (expected) | 6 (the source's 20 seeds); expected 3.1 to 3.5 | REDRAW_NOISE | optional |
| M685.6 | N954 | +.69 | .7005 | +.688514 | AMBIGUOUS_TEXT | name the models and "middle" |
| M685.7 | N954 | +.07 | .1033 | +.069455 | AMBIGUOUS_TEXT | same |
| M685.8 | N994 | +.51 | .4978 | +.508282 | AMBIGUOUS_TEXT | same |
| M685.9 | N994 | +.31 | .2705 | +.304732 | AMBIGUOUS_TEXT, plus a double rounding | +.31 -> +.30 |
| M687.4 | N939 | 3 | 4 | 3 (main seed); 4 in 17 of 20 other seeds | REDRAW_NOISE | optional |
| M687.14 | N944 | 4 | 3 | 4 (main seed); 3 in 13 of 20 other seeds | REDRAW_NOISE | optional |

## M622.1: a bound that the list compared as a point value
- The paper says "to within .0006". This is a bound, not a value.
- Source: `audits/A1_replication/verify/V3_within_0005/v3_check.out.txt:15` gives the largest median |ours − published| over 5 models × 2 cameras on 179 cut photos as .00051484 (MetricAnything, unknown camera).
- Rerun: `v3_check_rerun.out.txt`, byte-identical to the source. The blind value .00051 agrees with it, and both lie under .0006.
- .0006 is the shortest one-digit bound that holds. ".0005" would be false: two cells are above it.
- Nothing changes.

## M639.8: how many of 20 seeds put the interval below 0
- Source: `audits/A2_code_audit/repro/L08_intervals_seeds_1.out.txt:3`, seeds 20261224+1 to +20, 10,000 draws each: 6 of 20.
- `m639_seeds.py` uses the same files, places and draws.
  - It reproduces 6 of 20 with the constant the source used (.040744) and also with .0407.
  - Over 2,000 further seeds of 10,000 draws, the share of seeds below 0 is .176 (.040744) or .155 (.0407).
  - That is 3.5 or 3.1 expected of 20. The chance of 6 or more is .12 or .08.
- So the blind 3.4 is the expected count. The source's 6 is a true count of its own 20 seeds, but those seeds came out high.
- The verdict "not shown" stands either way: with 10 million draws the upper end is +.38 (N946).
- Optional rewrite of line 639: "the interval lies below 0 in 6 of 20 seeds" -> "the interval of 10,000 draws lies below 0 in 6 of our 20 seeds, in about one seed of six over 2,000".

## M685.6 to M685.9: which "models" and which average
- Source: `experiments/X28_hammer_ruler/RESULT.md:42-44` and `step1.out.txt:81-82`, from `code/step1_join.py:306`.
- The value is the median over the five X22 models of each model's mean e over all photos of that kind in the scene. The photos are whole (frame W) and the camera is the true one (K).
- `m685_hammer.py`, on the same input file (sha256 ea51f2…), gives:

  | | empty table | with objects |
  |---|---|---|
  | scene5 | +.688514 | +.069455 |
  | scene10 | +.508282 | +.304732 |

- The mean of the five, which is what the replicator read, gives .7005, .1033, .4978 and .2705. That reading explains all four DIFFERS.
- The paper names neither the models, nor the camera, nor that the value is the middle of the five. The paragraph before it speaks of 25 published runs.
- NUMBERS N994 even calls the value a "mean signed error", while N954 says "middle".
- Separately, +.304732 was printed as .305 in RESULT.md and then rounded again to .31. The correct two-digit value is .30.
- Correction of line 685:
  - Old: "In one of these scenes the models read the empty table +.69 too far, but +.07 with objects on it, from the same places; in the other +.51 and +.31."
  - New: "In one of these scenes the five models of Table S7 (whole photos, true camera; middle of the five) read the empty table +.69 too far, but +.07 with objects on it, from the same places; in the other +.51 and +.30."
- In NUMBERS N994, "mean signed error of the models" should become "median over the five models of their mean signed error", and the value should be given as +.508; +.3047.

## M687.4 and M687.14: verdict counts that rest on one seed
- The rerun of `code/x25/judge.py results/x25` (`x25_judge_rerun.out.txt`) is identical to `experiments/X25_tokens/judge.out.txt`.
  - Whole photos, seven sets: 3 of 17 (line 50).
  - Cut photos, six sets: 4 of 17 (line 154).
- The X25 SPEC (line 35) takes each word from one fixed seed. It names UniK3D-L over MoGe-2 without the camera, whole photos, as not steady before the run. It also names the same verdict on six cut sets as on the border (line 77).
- `m687_per_seed.py` counts the changes in each of the judge's 20 other seeds.
  - Whole photos, seven sets: 4 changes in 17 of 20 seeds. In those seeds UniK3D-L U changes from "ahead" to "not shown", with a change of the gain of −.6 [−5.2, 3.9], which is not shown.
  - Cut photos, six sets: 3 changes in 13 of 20 seeds. UniK3D-L U goes "ahead" to "not shown" in only 7 of 20.
- So the blind 4 and 3 are the counts most seeds give. The paper's 3 and 4 are the counts of the pre-registered main seed.
- The three firm changes, "none turns round" and "five of six shown" (with the main seed) do not change.
- Optional rewrite of line 687:
  - "Of 17 verdicts 3 change on whole and 3 on cut photos" -> "Of 17 verdicts 3 change on whole and 3 on cut photos with our draws (on whole photos 4 with most other draws: UniK3D-L over MoGe-2 without the camera is on the border from the start)".
  - "(5 on whole, 4 on cut photos)" -> "(5 on whole, 4 on cut photos; 3 on cut photos with most other draws)".

## Does any verdict or claim change?
No.
- One printed number is wrong: +.31 should be +.30 (M685.9).
- The text should say which models and which average lie behind +.69/+.07/+.51/+.31.
- Two counts (M687.4, M687.14) and one seed count (M639.8) hang on the draws. The paper does not say so where it prints them.
