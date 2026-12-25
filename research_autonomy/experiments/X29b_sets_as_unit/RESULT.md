# X29b result: with the seven sets as the sample, no lead over MoGe-2 holds; only the constant's harm with the true camera does

2026-12-25, X29's session. Rules `RULES.md` v2 and program committed before any number (9f6e046; sha256 3dc87155…c0e4 and 514a3485…6863). One run, exit 0, 0.9 CPU min (`sets.out.txt`, `sets.csv`). A recount: no pass and no kill. All sets exposed: [E, P_cut] for cut rows, [E, P_whole] for whole rows. Over-sets intervals: 95% t interval of the mean per-set ln ratio over the 7 sets (6 df), shown as a gain in %; it estimates the typical per-set ratio, not Table 5's ratio of averages, and assumes the seven sets are a sample of sets "like these" (Drummond 2006 names the objection; Demšar 2006, Boulesteix et al. 2015 the method; lookups chat Q-ML1).

## Gate S: holds
All 88 usual intervals that X29 also has equal X29's `ledger.csv` to 1e-4; the averages printed with X22's draws (S8, `shared.out.txt`) to .1 (e.g. Table 1's four over MetricAnything 11.5 [4.7, 17.5] cut, 11.2 [3.9, 17.5] whole); section 5.1's photos-equal points (33.3, 10.0, 15.6, 12.8) to .1; own constants per set equal `Ctx.refit`'s exactly.

## The rule: which verdicts get "on these seven sets"
Of 106 comparisons, 78 are decided by the usual interval (places redrawn), 18 over sets. **61 verdicts get "on these seven sets"**; none is decided in opposite directions by the two. Those the paper prints (full list in `sets.csv`, column "where"):

| Verdict | Usual interval | Over sets (t, 6 df) | Sets where A is better | Words |
|---|---|---|---|---|
| L01: the five U leads over MoGe-2, cut: largest Depth Pro 2, MetricAnything, UniK3D-L, FoundationGeo-1.1, Depth Pro 2 L | 23.7, 20.6, 11.9, 11.3, 9.1 (all ahead) | 19.6 [−17.9, 45.1], 19.1 [−16.5, 43.7], 10.7 [−41.3, 43.6], 12.5 [−51.7, 49.6], 4.4 [−35.3, 32.5] | 5, 4, 4, 3, 5 of 7 | all five: on these seven sets |
| L02: the two leads over MoGe-2 + .0407 (largest Depth Pro 2, MetricAnything) | 17.1, 13.8 | 14.9 [−16.5, 37.9], 14.4 [−17.1, 37.4] | 4, 5 | both |
| L13: the same two with own constants | ahead | not shown | | both |
| L03: losses with K (MetricAnything −12.0, FoundationGeo −15.0, UniDepthV2-L −33.9) | behind | −17.0 [−51.1, 9.5], −16.6 [−54.8, 12.1], −22.5 [−58.7, 5.4] | 3, 1, 2 | all three |
| L04: .0407 with U | 7.9 [5.2, 10.7] | 5.4 [−4.8, 14.7] | 4 | yes |
| L05: constant fitted on the other six | 4.2 [.6, 8.5] | −1.1 [−25.6, 18.6] | 4 | yes |
| **L06: .0407 with K, cut** | −15.3 [−19.6, −11.7] | **−17.0 [−28.6, −6.4]** (Wilcoxon p .0156) | **0** (hurts on all seven) | **holds over sets** |
| L07: .0407 with K, whole | −6.7 [−9.7, −4.0] | −3.3 [−27.9, 16.6] | 1 | yes |
| L08/L15: MetricAnything over MoGe-2, U, whole | 14.9 [9.5, 20.2] | 13.5 [−12.0, 33.2] | 4 | yes |
| L16: MetricAnything over MoGe-2 + .0407, whole | 7.7 [2.9, 12.4] | 6.3 [−21.3, 27.7] | 5 | yes |
| L21: UniDepthV2-L behind, U, whole | −19.6 [−32.6, −8.1] | −2.1 [−90.3, 45.2] | 2 | yes |
| Averages: Table 1's four over MoGe-2 / over MetricAnything (cut) | 29.7 / 11.5 | 29.6 [−16.4, 57.4] / 13.1 [−14.5, 34.0] | 5 / 5 | both |
| Section 5.1's five over MoGe-2 (U; photos equal), with K, over MetricAnything, over the largest Depth Pro 2 | 33.3 / 10.0 / 15.6 / 12.8 | 32.3 [−5.1, 56.4] / 12.2 [−3.3, 25.3] / 15.7 [−10.0, 35.4] / 16.1 [−8.3, 34.9] | 6 / 5 / 5 / 5 | all four |

**Counts as the paper prints them:** of 18 runs ahead of MoGe-2 with U, 5 by the usual interval and **0 over sets**; over MoGe-2 + .0407, 2 and 0; with own constants, 2 and 0; with K, 0 and 0. On whole photos, MetricAnything's leads (U, U + .0407, own constant) are 1 and 0. A new set (prediction interval) decides none of the leads.

**What holds over sets:** the constant's harm with the true camera on cut photos (it hurts on all seven sets); losses of small models and of the older Depth Pro; and, over sets only (description: the rule never strengthens a verdict), Table 1's four over MoGe-2 with K, 12.3 [1.6, 21.9], where the usual interval is not shown (7.3 [−3.1, 15.8]).

## Positive control (larger against smaller size of one model, cut)
- Over sets decides **10 of 13** pairs with U and **7 of 13** with K, all in the expected direction (usual interval: 12 and 12; prediction interval for a new set: 2 and 2). So the over-sets column can see real gaps; "not shown" there is a limit of seven sets, not equality (R§5 reading).
- The 28 pairs of the eight large models: 7 decided with U, 6 with K, **every one of them the older Depth Pro losing**; among the 21 pairs of the seven newer large models, **none** is decided, with either camera.
- The largest Depth Pro 2 over the three smaller Depth Pro 2 sizes: all three decided with U, two with K.

## Descriptions
- **Leader on six wins the seventh** (cut): U 63% (eight large models) and 52% (without the older Depth Pro); K 71% and 66%; the 13 size pairs 89% (U) and 87% (K). Across families, the better model on six sets is close to a coin toss on the seventh; within a family it is not. (X12 had found 66% / 94% with another pool.)
- **Spread around the set's own offset** (a diagnostic; it uses the truth): of 36 cells, 4 are ahead of MoGe-2 by the usual interval (largest Depth Pro 2 U 10.6 [1.7, 18.3] and K 26.1 [19.0, 33.0], MetricAnything U 6.4 [2.8, 9.9], MoGe-3 with K 6.5 [.0, 12.4]), 1 over sets (UniK3D-L with K, 16.3 [3.5, 27.4], where the usual interval is not shown). The candidate sentence on the largest Depth Pro 2 with K: the desk's 20.2 [6.7, 31.6] is **not reproduced** (26.1 [19.0, 33.0] here; the desk's offset definition is not known); not shown over sets (20.7 [−7.1, 41.3]).
- **Token part (the blind part):** between the low token level and the top one the mean |e| changes by at most .007 ln in any cell. The spread moves less than |e| (set by set) in **12 of 20** cells, more in none, not shown in 8; formed after averaging over sets, fewer cells are decided (as review point F3 expected). So where the token count matters at all, it is mostly a per-set shift.

## Forecast (R§8) against the result
| Forecast | Result |
|---|---|
| Gate S holds (95%) | holds |
| No U lead over MoGe-2 holds over sets (80%); at least four get the words (90%) | none holds; all five get them |
| Constant with U gets them (85%); Table 1's four over MoGe-2 gets them (70%) | yes; yes |
| MetricAnything and the largest Depth Pro 2 over +c get them (85%) | yes |
| The constant's harm with K holds over sets (60%) | **holds** (hurts on all seven sets) |
| MetricAnything's and UniDepthV2-L's losses with K hold (50%) | do not hold |
| Section 5.1's five over MoGe-2 holds over sets (55%) | does not (32.3 [−5.1, 56.4]) |
| Control: 9-12 of 13 with U, 5-9 with K (80%) | 10 and 7 |
| Large pairs: at most 2 of 28 decided | 7 and 6 (missed: all are the older Depth Pro; 0 of 21 newer pairs) |
| Leader on six wins the seventh 55-70% (large pools); size pairs above 85% | 52-71%; 89 and 87% |
| Spread: DPH with K ahead (usual), not over sets (75%); at most 3 of 36 ahead | yes; 4 of 36 |
| Token (blind): at least 15 of 20 "less" (60%); at least one "more" (25%) | 12 of 20 (missed); none "more" |

## Records
- Program note: the "where" column of `sets.csv` labels four average rows wrongly or not at all (cut/avg4/U "L01/avg4", cut/avg4/K "L03/avg4", whole/avg4/K "L11/avg4", and leaves whole/avg4/U empty); they are not X29 rows but X22's `shared.out.txt` lines (S8). No number is affected; not repaired (one run).
- Review: `REVIEW_1.md` (one fresh reviewer, 14 points, all taken over, RULES §11).
- CPU: dry runs .8 and .9 min, the run .9 min.
- **Blind recount agrees in every cell** (`recount/`: a fresh agent's own program from RULES.md and the raw files, without X29b's outputs or program): all 106 comparisons have the same usual, over-sets and new-set class, the same qualifier and contradiction flags, and identical points and ends; the counts, both controls, leader-on-six shares, spread cells and all 20 token cells agree. It also tried four other spread definitions (offset from all places, from other photos, place-level spread, npz places): 22.3 to 26.2, none reproduces the desk's 20.2.
