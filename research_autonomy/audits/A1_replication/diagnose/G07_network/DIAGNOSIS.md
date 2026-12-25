# A1 diagnosis, G07_network: the 7 rows classed DIFFERS

Paper: `reports/PAPER_DRAFT.md` (draft 10). Every check here ran on CPU in a few seconds. The scripts and their outputs are in this folder:
- `check_places.py`, `out_check_places.json`
- `check_slope.py`, `out_check_slope.json`
- `check_interval.py`, `out_check_interval.json`
- `check_shares_family.py`, `check_shares_roles.py`, `check_ms_shared_scenes.py` and their `out_*.txt`

The project's code (`code/c1_score.py`, `code/c1_audit.py`) was imported read-only. Its existing bytecode was reused and nothing was written outside this folder.

## Summary

| Row | Printed | Replicator | Source value | Cause | Changes a verdict? |
|---|---|---|---|---|---|
| L263.1 | 2,295 | 2,306 | 2,295 (`c1_training_data.csv`:9) | REPLICATOR_ERROR | no |
| L316.1 | 2,295 | 2,306 | 2,295 (same) | REPLICATOR_ERROR | no |
| L265.6 | 8.4 | 8.197 (sd .223) | 8.361 (`verdict.json`:241) | REDRAW_NOISE | no |
| L478.4 | 7 | 0.4 | "7 to 11% in three families" (`PROTOCOL.md`:109), no computation stored | SOURCE_METHOD_DIFFERS_FROM_PAPER | no |
| L478.5 | 11 | 7.89 | same | SOURCE_METHOD_DIFFERS_FROM_PAPER | no |
| L478.w2 | 3 | 4 | same | AMBIGUOUS_TEXT | no |
| L499.3 | .48 | .4862 | .4834 (`audit.json`:110) | REPLICATOR_ERROR | no |

Two of the seven rows share one replicator error, the place key (L263.1 and L316.1, and also L499.3). The replicator keyed places as (part, scene), so a MetricScenes landmark that appears in both the photo part and the video part became two places. Examples are the Colosseum, Red Square and Piazza San Marco. The paper defines a place as "a room, a drive or a scene" (line 77), and MetricScenes as one family. The training code agrees: it gives such a scene one role. This error may also touch other G07 rows that use MetricScenes check places, because the replicator counts 79 check places there where the source has 78. Those rows are outside this diagnosis.

## L263.1 and L316.1: 2,295 training places (replicator 2,306)

**Source.** The value is 2,295, from `reports/c1_training_data.csv`:9 ("Total,41068,2538,2295,165,275,274") and `NUMBERS.md`:240 (N111). It was read from the log of cluster job c1_a0.

**Source method.** The counting is done in `code/train_c1.py`:
- `load()` (lines 72-84) drops views with `al >= .25` or `|e| >= 1`.
- `roles()` (lines 35-39) groups the surviving views into sites keyed by (family group, scene). `fam()` with `GROUP` (line 26) makes MetricScenes-photo and MetricScenes-video one family, "MetricScenes".
- Sites are ordered by sha256. The first 10% are gate, the next 6% stop, the rest train.
- The log prints the number of sites per role.

**Verification.** `check_places.py` re-implements `load()`, `fam()` and `roles()` and runs them on the iLab index copy the replicator made. Its output reproduces the CSV row for row:
- 41,068 views, of which 2,538 are dropped.
- Train sites: 381, 332, 6, 175, 651, 704, 46, total **2,295**. Stop: 165. Gate: 275.
- The recomputed roles agree with the roles stored in `gate.jsonl` for all 440 check and stop sites.

Twelve MetricScenes scenes are in both parts after the drop: 11 train and 1 gate. Keyed by (part, scene), as the replicator did (its `counts.py`, `sc[(r['family'], r['scene'])]`), the train count is exactly **2,306**.

**Cause.** REPLICATOR_ERROR. The paper and its source are right. Paper line 77 defines a place as a scene, and the shared scenes are the same landmarks (listed in `out_check_ms_shared_scenes.txt`).

**Correction.** None. **Matters:** no.

## L265.6: upper end 8.4 of 3.8 [−1.3, 8.4] (replicator 8.197, sd .223 over 10 seeds)

**Source.** The value is 8.36124625917033, from `results/r4_C1/verdict.json`:241 (`over_shift.gain[2]`) and `NUMBERS.md`:248 (N225).

**Source method.** `code/c1_score.py` `compare()`:
- Uses full views and the mean over the three starts of per-site |e|.
- Draws places within each benchmark set, with the same draws for both models: 10,000 draws, `default_rng(0)`, percentile 2.5/97.5.
- The reference is MoGe-2 plus `shift()` = .040744, fitted on the stop sites.

**Verification.** `check_interval.py` imports the source and reproduces [3.770, −1.313, 8.361] exactly. With rng seeds 1 to 20 and the same 10,000 draws, the upper end ranges from 8.18 to 8.38 (mean 8.27, sd .057). With 200,000 draws it is 8.256. With 1,000 draws over 40 seeds the mean is 8.199 (sd .204), which matches the replicator's 8.197. So the printed 8.4 is the source's own draw, about 1.7 sd above the long-run value of 8.26, which would round to 8.3. The lower end behaves the same way: −1.31 printed against −1.14 in the long run.

The compare program applied the point tolerance (.055) because the interval end is printed as its own row. Under the interval-end rule, max(.055, 4 × .223) = .89, the row agrees.

**Cause.** REDRAW_NOISE. **Correction:** none needed. Optionally, more draws would print [−1.1, 8.3]. **Matters:** no. The interval includes 0 either way and condition 3 fails.

## L478.4, L478.5 and L478.w2: "In three families the held-out places leave out the views on which MoGe-2 is worst (7 to 11% of the views)"

**Source.** `experiments/R4_final/PROTOCOL.md`:109 (Amendment 5, item 5) says "(7 to 11% in three families)". The same text is in `NUMBERS.md`:308 (N284), `C1/RESULT.md`:35 and `FINAL_REPORT.md`:416. The independent review of the scoring code wrote it by hand. No script or stored output computes it.

**What the stored data give.** The rule that removes these views is the Amendment 2 drop rule (`al >= .25` or `|e| >= 1`), applied to every view before the sites are split. It reproduces which views are missing from `gate.jsonl` with 0 mismatches.

At the check places, full views (the views scored), the shares are:
- PanoInfinigen 7.89%
- MetricScenes 7.81%
- TartanAir V2 3.67%
- CARLA 0.40% (1 of 250 views)
- the others 0

With both full and cropped views they are 8.5, 8.3, 4.6 and 0.8%. Check and stop places together give 7.5, 8.8 and 2.8%. No reading of the held-out places gives 7 to 11% in three families. TartanAir V2 is at most 4.6%, and the largest share is 8.5%.

The only reading I found that gives both ends and exactly three families is the share of **all full views of each family**: all places, training included, before the split (`out_check_shares_family.txt`):
- MetricScenes 7.30% (567 of 7,767)
- TartanAir V2 9.50% (207 of 2,179)
- PanoInfinigen 10.61% (363 of 3,420)

That rounds to 7 to 11%. All views of each family give 8.0, 10.9 and 10.8%, which is 8 to 11%. These all-view shares are also the ratios in `c1_training_data.csv`. Every other family is at 1.3% or less.

**Cause for L478.4 and L478.5.** SOURCE_METHOD_DIFFERS_FROM_PAPER. The figure describes the families as a whole, and mostly their training places. The paper and the protocol attribute it to the held-out places. There it is 4 to 8% (3.7 to 7.9%), or 0.4 to 7.9% with CARLA.

The replicator's primary lower end of .4 depends on counting CARLA's single dropped view. Even with CARLA set aside, the literal lower end is 3.7, not 7. So the paper's number is off under every held-out reading.

**Cause for L478.w2.** AMBIGUOUS_TEXT. Three is right in two readings:
- the source's family-wide reading, counting the three families with 7 to 11%
- the check places with CARLA set aside, as S3 does for the check condition ("has one check place and was not counted")

The replicator's 4 counts CARLA's 1 of 250 views, which is also a literal reading.

**Correction (paper line 478).** Replace:

> "In three families the held-out places leave out the views on which MoGe-2 is worst (7 to 11% of the views); the benchmarks leave out none."

with:

> "In three families the views on which MoGe-2 is worst were dropped from training and held-out places alike (7 to 11% of each family's full views; 4 to 8% of the views at the check places); the benchmarks leave out none."

If CARLA is to be named, add: "(CARLA: 1 of 250)".

The source rows N284 (`NUMBERS.md`:308) and `PROTOCOL.md`:109 carry the same attribution. The protocol is a frozen record and should not be edited, but the paper should not repeat the attribution.

**Matters:** no. It is a stated limit of a test that failed. The qualitative limit stands: the held-out places do omit views with MoGe-2's largest errors, and the benchmarks omit none. Only the size is overstated at the check places, 4 to 8% rather than 7 to 11%.

## L499.3: slope .48 inside data sets at held-out places (replicator .4862)

**Source.** The value is 0.4834278786749052, from `results/r4_C1/audit.json`:110 (`gate.within_family.slope`), `audit.txt`:8 and `NUMBERS.md`:298 (N275).

**Source method.** `code/c1_audit.py`:
- Uses full views at the check (gate) places of all seven families.
- Applied correction a = mean over the three starts of (e_new − e_old). Needed correction n = −e_old.
- Weights are 1/(places in the family)/(views in the place), so each family sums to 1 and families count equally.
- Each family is centred at its weighted means. The pooled weighted least-squares slope is Σw·x·y / Σw·x².

**Verification.** `check_slope.py` runs `c1_audit.audit` on the stored `gate.jsonl` and gets .483428, identical to `audit.json`. Re-keying the sites as (part, scene), the replicator's keying, gives .486228, which equals the replicator's .4862. The only difference is the MetricScenes check scene "Building_of_the_General_Staff", which is in both the photo and the video part and so becomes 79 places instead of 78. Weights, family set, view set and regression form otherwise match.

**Cause.** REPLICATOR_ERROR, the same place-key error as L263.1. The paper's unstated details (weights, centring, seven families) match the replicator's primary reading.

**Correction.** None. Optionally the method could be spelled out: "weighted least squares, places equal within a family, families equal, full views".

**Matters:** no.
