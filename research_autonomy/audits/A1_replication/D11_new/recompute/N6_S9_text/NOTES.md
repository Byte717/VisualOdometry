# N6_S9_text: blind recomputation notes (D11_new, paper draft 11, S9 text and Table S8 rows 1-13)

65 rows, all computed from raw per-photo errors. Values are in `recomputed.json`. The intermediate outputs are `partA.json` to `partD.json` and `oversets.json`.

## 1. Data and places
- Cut photos: `results/dimed_errors/errors_44runs.npz` (published runs; true camera = `*_withK`). Whole photos: `results/x22/records.jsonl.gz`, frame W, cameras U and K, five models. DIODE keeps its published (cut) errors there, as S8 says. No duplicates and no missing values (n ≥ .99 n_truth).
- Places: in the npz, every NYUv2 and DDAD photo has its own place label. So I built the paper's blocks: NYUv2 photo number // 8 and DDAD clip number // 80. The counts are then NYUv2 157, KITTI 28, ETH3D 10, iBims-1 100, DDAD 50, DIODE 20, HAMMER 7, which equal Table 4. The partition also equals the `place` field of the x22 records on all six re-run sets.
- The 18 published runs are the npz runs that exist both with and without the true camera, MoGe-2 excluded. I read "Depth Pro 2 (largest)" as `depthpro2_h` and "Depth Pro 2 L" as `depthpro2`.

## 2. Gains and intervals
- Error score: mean |e| with photos equal within a place, places equal within a set, and sets equal. "+ constant" means e + .0407. Gain = 100 (1 − M_A / M_B). A change is the gain on whole photos minus the gain on cut photos, computed on the same draws.
- Own constant: for each set, the k that minimises the weighted mean |e + k| over the other sets of the count (same weights). This is a weighted lower median of −e. It is fitted again in every draw, and when a set is left out it is fitted on the remaining sets. I checked the solver against a brute-force search.
- Interval ends returned: the point is the value at the data. Each end is the mean over 10 independent seeds of B = 1,000 stratified redraws of places (`default_rng([seed, j, 31337])`, seeds 9001 to 9010), and lo_sd/hi_sd are the sd over those seeds. Both sides of a comparison use the same draws. Percentiles use numpy's linear method: 2.5/97.5 for 95% intervals, 5/95 for 90% intervals (M699.9, M699.11). No interval in this group is exact, because every comparison pools six or seven sets.

## 3. Words, "Changes without", "Draws"
- Word of a row: its class (ahead / not shown / behind, from the 95% interval). For claim rows it is the set of runs ahead (row 8 leaves out UniK3D-L). For row 18 it is the class triple.
- Draw scheme: taken from the pre-run rules of X29 (R§3/R§5): `default_rng([seed, j]).multinomial(P_j, 1/P_j, 10000)`, with sets in the order NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. The base word uses seed 20261223 with 10,000 draws. The 20 further sets of draws use seeds 1000 to 1019. My draws are not byte-identical to X22's: several ends differ by .05 to .1. So both the base and the 20 further sets are my own independent realisations.
- Leave-one-out: each of the 7 sets is left out for every row. A row changes if its word differs from the statement's word.
- Other feeding: possible for rows 1-4, 9 and 12-18 (only constants and the four re-run models), and for row 23.

## 4. Over sets (t interval, 6 df)
- Primary reading, decided before any comparison: the arithmetic mean of the seven per-set % gains, with a t interval.
- Alternative: mean of ln(A_s/B_s), with a t interval, reported as 100 (1 − exp(·)). This is the "ratios count equally" / "typical gain" reading. The pre-run rules of X29b (R§4) state it, but I read that file only after my first comparison with the printed values. For this reason it stays an alternative. Under both readings only row 3 is shown over sets.

## 5. Firm rows, 36 / 32
- Firm (M695.w1): no leave-one-out change, the same word on the other feeding, at least 19 of 20 draws give the word, and the row's shown results are also shown over sets. The change rows were not counted over sets, as in the paper. Only row 3 meets all four.
- 36 / 32 (M697.6, M697.7): the paper does not list which results were checked. I used the cell list of the X29d pre-run rules (R§2): all 93 comparisons of the 23 rows, each counted once, plus 10 named leave-one-out cells. A cell is "not shown" by its 95% interval at the base draws. It counts as "within 5" if its 90% interval lies inside (−5, 5).

## 6. Main ambiguities and edge cells
- Words and counts come from one realisation of draws, and some cells sit at the edge:
  - row 7 without KITTI (lower end −.03 at my base; ahead in 19 of 20 further seeds and in 92 of 100 independent seeds)
  - row 14 without KITTI
  - row 20 without HAMMER and without iBims-1
  - rows 9, 12 and 15
  - UniK3D ViT-B over MoGe-2
- These cells are why:
  - KITTI / HAMMER (M697.w1): the base draws give 10 / 8, and the seed majority gives 9 / 9.
  - M711.w2: the base draws give 1, and the seed majority gives 2.
  - 36 / 32: the 20 further seeds give 32 to 36 not shown (mode 34) and 28 to 32 open (mode 30).
- Draws counts for the edge rows (20 seeds; expected count from 100 independent seeds):

  | Row | Count in 20 seeds | Expected count |
  |---|---|---|
  | 9, "not shown" | 5 | 3.8 |
  | 12 | 6 | 5.2 |
  | 15 | 6 | 5.2 |

- The task names S5 "Intervals" at line 518; in PAPER_d11b.md it is at line 542.

## 7. Files read
- TASKS.json; LIST_D11NEW.json (my rows only)
- PAPER_d11b.md: header, lines 60-125, 235-250, 271-323, 510-556, 606-735
- ../LIST.md: lines 10-35 and its headings
- results/dimed_errors/README.md and errors_44runs.npz
- results/x22/records.jsonl.gz, log.txt (first 1,500 bytes) and SHA256.txt (first 3 lines)
- experiments/X29_verdict_ledger/RULES.md, sections 3-7. These quote printed draft-10 values as gate references; I saw them.
- experiments/X29b_sets_as_unit/RULES.md lines 1-30, and experiments/X29d_equivalence/RULES.md lines 1-30
- Folder names under experiments/X29*

I opened no RESULT, out, csv, LEDGER, code or other replicators' files.
