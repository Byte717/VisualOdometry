# D11_new, diagnosis of the N3 DIFFERS rows (task N3_54_56_S3_S5_6)

2026-12-25. The blind classes stand. This note explains them only. Everything ran on CPU only, with `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B`, from this folder. The source modules were imported read-only. Outputs are the `*.out.json` files here.

Scripts:
- `v_const.py`: c1_score.py `shift()`.
- `v_sets.py`: x29b_sets.py `over_sets`, `size_pairs`, the npz HAMMER signs.
- `v_ens.py`: r4_B covered photos.
- `v_null*.py`: x29e `swap_pass` and the replicator's `sim.run`.

| Row | NUMBERS | Printed | Source (file:line) | Trusted value | Cause |
|---|---|---|---|---|---|
| M273.5 | N997 | .04074 | results/r4_C1/verdict.json:3 (code/c1_score.py:36, 56) | .040744 | AMBIGUOUS_TEXT |
| M273.6 | N997 | .0407 | same, rounded | .0407 | AMBIGUOUS_TEXT |
| M309.2 | N856 | 19.6 [−17.9, 45.1] | experiments/X29b_sets_as_unit/RESULT.md:13 | 19.57 [−17.85, 45.11] | AMBIGUOUS_TEXT |
| M309.4 | N857 | 5.4 [−4.8, 14.7] | X29b RESULT.md:17 | 5.44 [−4.78, 14.66] | AMBIGUOUS_TEXT |
| M309.5 | N858 | −17.0 [−28.6, −6.4] | X29b RESULT.md:19 | −16.98 [−28.63, −6.39] | AMBIGUOUS_TEXT |
| M309.6 | N859 | 10 | X29b RESULT.md:32, sets.out.txt:154, x29b_sets.py:25 | 10 (13 pairs fixed in advance); 13 of all 16 | SOURCE_METHOD_DIFFERS_FROM_PAPER |
| M309.7 | N859 | 13 | same | 13 fixed / 16 by the words | SOURCE_METHOD_DIFFERS_FROM_PAPER |
| M309.w3 | N860 | 0 | X29b RESULT.md:33 | 0 of 21 (U and K) | AMBIGUOUS_TEXT |
| M315.4 | N869 | 24 | audits/A2_code_audit/RESULT.md:45 | 24 | REPLICATOR_ERROR |
| M315.5 | N869 | 25 | same; paper S8 l.683 | 25 | REPLICATOR_ERROR |
| M361.2 | N877 | .16 | experiments/R4_final/B_sources/RESULT.md:16 | .157 (SD on the 55 covered photos; stored .155) | AMBIGUOUS_TEXT (records of the second check not on file) |
| M370.5 | N991 | 7.7 | experiments/X29e_calibration/RESULT.md:7, calib.out.txt:16 | 7.72 (556 of 7,200) | REDRAW_NOISE |

## Findings
- **M273.5/.6:** `c1_score.rows()` keeps `v == 0` only. That is the full centred view of each photo. The `v == 1` views are random zoom and aspect crops (`code/scale_targets.py` `view()`). Fitted on `v == 0`, the constant is .0407436, equal to verdict.json, over 165 places and 1,129 photos. Fitted on both views, as the replicator did, it is .0624. The paper does not say which views. Clarify only.
- **M309.2/.4/.5:** The source's middle is 100(1 − exp(mean of the seven ln ratios)), with a t interval on the ln scale. Section 3.1 calls it "the typical gain of a set", and Table S8 says "their ratios count equally". Line 309 says "mean gain per set", which reads as the arithmetic mean: 13.9 / 4.9 / −17.5. Both readings give the same class in all three rows.
- **M309.6/.7:** X29b RULES §5 fixed 13 pairs and leaves out the largest Depth Pro 2 (H). The paper's words, "pairs of a larger and a smaller size of one model", cover 16 pairs, because Depth Pro 2 has four sizes. H beats all three smaller sizes, so it is 13 of 16. Under the source method, SIZE13 gives 10 of 13 and DPH3 gives 3 of 3. The replicator's 13 of 16 is right for the words. Its "10 of 13 without MoGe-2" matches the source only by chance: it is a different set of pairs.
- **M309.w3:** The source's seven are FIXED8 (line 158, "the models named under Table 3") without the older Depth Pro: MoGe-2, MoGe-3, MetricAnything, FoundationGeo-1.1, Depth Pro 2 L, UniDepthV2-L and UniK3D-L. None of their 21 pairs is decided, with U or with K. The replicator's primary seven held Depth Pro 2 H and L together, and its one decided pair is that size pair. Its alternative (`out_newer.json`, `distinct_L_incl_moge2`) gives 0, as the source does.
- **M315.4/.5:** The npz has 25 runs with the true camera. That is 23 `_withK` runs plus `metric3d_v2` and `metricanything_depthmap`, which carry no suffix (code/x4_constant.py:20 HAD_CAMERA). Paper S8 l.683 gives 25 = MoGe-2 + 18 + 6. Places are equal. The result is 24 too far; `metricanything_depthmap` is too near at −.144, and the middle run is +.242. The replicator selected runs by the suffix and missed the same two runs that audit A2 B01 found.
- **M361.2:** b_score.py stage 1 compares spreads: `sd_ens` is the population SD of the ensemble's ln error over the photos a source covers. Over B1's 55 covered photos the SD is .155 stored, .157 rebuilt from the four errors, and the RMS is .158. Other B1 versions give .153 to .159. Over all 100 photos the mean |e| is .136 and the SD .218. Only a spread on the covered photos gives .16. The three second-check agents' code and records are not on file, so neither the .16 nor the .24 can be rerun exactly.
- **M370.5:** The source run reproduces exactly: 556 of 7,200 = 7.722%. A 400-family estimate is Monte Carlo noisy:
  - The source design, over 14 blocks of 400 families, gives 6.78 to 8.57, mean 7.86, SD .46.
  - Six other sets of 10,000 draws give 7.68 to 7.96.
  - The replicator's design, over 6 runs at B = 10,000, gives 7.69 to 8.56, mean 8.10, SD .32.
  - The two designs agree within noise.
  - The tolerance of ±.055 is far below this noise.

## Proposed paper edits (exact text)
- l.273: "at 165 places outside the seven benchmarks," → "at 165 places outside the seven benchmarks (one full view per photo),"
- l.309: "the mean gain per set is 19.6% [−17.9, 45.1]" → "the typical gain per set (from the mean ln ratio) is 19.6% [−17.9, 45.1]"
- l.309: "does decide 10 of 13 pairs of a larger and a smaller size of one model" → "does decide 10 of 13 pairs of a larger and a smaller size of one model (a list fixed before, without the largest Depth Pro 2; with it 13 of 16)". Line 733 needs the same edit.
- l.309: "none of the 21 pairs among the seven newer large models" → "none of the 21 pairs among the seven newer large models (the fixed list of section 5.1 without Depth Pro)"
- l.361: "the average of four models is off by .16." → "the error of the average of four models spreads by .16 on the same photos (standard deviation)." Do this only after checking that the .24 is also a spread on those photos. It is not on file.
- M315.4/.5 and M370.5: no edit. "About 8%" would be the more precise null rate, but 7.7% is the source's own estimate.

No verdict or claim changes in any row.
