# N6 diagnosis: the 9 DIFFERS rows of N6_S9_text (paper draft 11, S9 and Table S8)

The blind classes do not change. This file says why each row differs. It is CPU only and makes no git changes.

## What was run
- `verify_n6.py` (log `verify_n6.log`, output `verify_n6.json`, 64 s). It reuses the replicator's own engine (`recompute/N6_S9_text/s9lib.py`, `run_all.py`, imported with `-B` so nothing is written there) and runs it twice:
  - `numeric`: the replicator's place order. NYUv2 and DDAD block labels are sorted as numbers.
  - `x29_string`: X29's place order. `code/x29_ledger.py` `Ctx` uses `np.unique` on string labels, which puts NYUv2 and DDAD places in string order.
  - Both runs use the same generator `default_rng([seed, j]).multinomial`, seed 20261223, seeds 1000 to 1019, 10,000 draws and the same set order.
- `row7_kitti_seeds.py` (log and json beside it, about 40 s). It shows which run drops out of row 7 without KITTI over the 20 further seeds.

## Finding 1: the five "Over sets" rows (M704.5, M705.5, M706.4, M707.6, M718.5)
**Cause: AMBIGUOUS_TEXT. The frozen list's description is also wrong.**
- The source (X29b RULES R§4; RESULT.md header; N800) does the following:
  - computes d_s = ln(A_s/B_s) for each set at the data;
  - takes a 95% t interval of the mean d (6 df);
  - shows it as a gain, 100(1 − exp(·)), which is a geometric mean.
- The replicator's primary reading was the arithmetic mean of the per-set % gains. The list desc says the same: "mean of the seven per-set percent gains".
- The paper says only these things:
  - "a t interval over their seven values … its middle is the typical gain of a set" (line 83);
  - "their ratios count equally, so the middle value differs" (Table S8 caption).
  - An arithmetic mean of per-set gains also counts each set's ratio equally. So nothing in the paper picks the log ratio.
- Verification, by run:

  | Row | Log reading | Printed | X29b `sets.csv` |
  |---|---|---|---|
  | 1 | 5.439 [−4.777, 14.659] | 5.4 [−4.8, 14.7] | 5.4390 [−4.7767, 14.6587] |
  | 2 | −1.118 [−25.566, 18.570] | −1.1 [−25.6, 18.6] | equal |
  | 3 | −16.985 [−28.634, −6.390] | −17.0 [−28.6, −6.4] | equal |
  | 4 | −3.288 [−27.949, 16.619] | −3.3 [−27.9, 16.6] | equal |
  | 13 | 13.518 [−12.032, 33.241] | 13.5 [−12.0, 33.2] | equal |

  - For rows 2 to 13, "equal" means `sets.csv` gives the same values to four decimals.
  - The per-set ln ratios equal `sets.csv` `d_per_set` exactly, to five decimals.
  - The values do not depend on the draws, so they are the same under both place orders.
- The paper's numbers are right.
- Under both readings the class is the same: only row 3 is shown over sets. No verdict changes.
- Suggested text (optional), in the caption: `"Over sets": the seven sets as the sample; their ratios count equally, so the middle value differs.` → `"Over sets": the seven sets as the sample, a t interval of the mean log ratio shown as a gain; their ratios count equally, so the middle value differs.`
- The same fix can go at line 83: "a t interval over their seven values" → "a t interval over their seven log ratios, shown as a gain".
- The list desc of these five rows should say "mean of the per-set ln ratios".

## Finding 2: the four count rows (M697.w1, M711.w2, M713.4, M717.2)
**Cause: REDRAW_NOISE.** The paper equals its source, `experiments/X29_verdict_ledger/ledger.out.txt`, and the replicator's engine gives exactly the printed values once it uses X29's realisation of the draws.

The replicator's draws differ only in how NYUv2 and DDAD places are ordered. That gives a different but equally valid realisation, and the counts below sit on edge cells.

| Row | Printed | Source | Replicator (numeric order) | Replicator's engine, X29 order |
|---|---|---|---|---|
| M697.w1: changes without KITTI / HAMMER | 9 / 9 | ledger.out.txt:516 / :521: 9 / 9 | 10 / 8 | 9 / 9 |
| M711.w2: row 7 without KITTI, runs ahead | 2 | :200: DPH 10.7 [0.2, 19.7], MA 6.1 [0.1, 11.8] | 1 (DPH lower end −.033) | 2 (DPH [0.217, 19.693], MA [0.119, 11.842]) |
| M713.4: row 9, draws giving "not shown" | 6 | :490: 14 of 20 differ | 5 | 6 |
| M717.2: row 12, draws giving the same word | 4 | :488: 16 of 20 differ | 6 | 4 |

Notes on the table:
- **M697.w1:** the two edge cells that flip are row 7 without KITTI and row 20 without HAMMER. For row 20 the numeric order gives upper end +.011 (not shown); X29's order gives −.027 (behind), against the source's [−5.3, −0.0].
- **M711.w2:** the replicator's 100-seed estimate of how often the two stay ahead is 92/100.
- **M713.4 and M717.2:** the replicator's expected counts are 3.8 and 5.2.

Table S8 already marks both flipped cells as edge ("the first on the edge"; "less (edge)"). The paper's "nine each" also matches a hand count of the table's own "Changes without" column. No correction is needed, and no verdict changes.

## Observations outside the nine rows (not verified against their sources)
- Row 7 without KITTI under X29's order, over the further seeds 1000 to 1019:
  - Depth Pro 2 (largest) has its lower end at or below 0 in 3 of 20.
  - MetricAnything does so in 1 of 20.
  - Both stay ahead in 16 of 20.
- N901 says "above 0 in 18 of 20 repeats" for Depth Pro 2 (largest). Its repeats may be other seeds.
- MetricAnything's lower end at the base draws (.1) is lower than Depth Pro 2's (.2). The paper marks only "the first" as on the edge.
