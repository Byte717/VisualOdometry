# A1 diagnosis, G03_lines: L225.1, L455.1, L455.2, L455.3

Written 2026-12-25 by the diagnostician. The blind classes are frozen and not changed here. Files in this folder:
- `verify_g03.py` re-implements the project's own methods on `results/dimed_errors/errors_44runs.npz`. It reads the source code but does not import or run it. It then moves from the source's method to the replicator's one difference at a time. Output: `verify_g03.json` and `verify_g03.out.txt`.
- `verify_l455_3_exact.py` follows the exact random path of `experiments/X6_claim1/lines/C/nums2.py`. Output: `verify_l455_3_exact.out.txt`.
- `verify_corr_label_only.py` runs the regression exactly as the paper's words describe it: correlation plus label, nothing else. Output: `verify_corr_label_only.out.txt`.

All runs were on CPU (`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I`) and took under 5 s each.

**Result in one line.** All four printed values come back from the stored raw file, to the last printed digit, with the project's own code paths. No row is a transcription error, a source bug, or a data difference. L225.1 differs because the paper does not say how pairs are combined. The three L455 rows differ because the paper leaves out the regression's accuracy terms and part of the family labels, and the replicator filled these from R2's protocol in a reasonable way that differs from the code.

---

## L225.1: same-line pairs, 5.8% [4.9, 7.0]

- **Printed:** 5.8 [4.9, 7.0]. **Replicator (primary):** 6.43 [5.41, 7.63].
- **Source:** `experiments/X6_claim1/LINES_RESULT.md:179` (table 7b, "U corrected": `5.8 [4.9, 7.0] | 16.1 [14.2, 18.2]`). This comes from `experiments/X6_claim1/lines/D/extra_pairs.json:30-36` (`"U_corr"`, `gain_same_line "5.8 [4.9, 7.0]"`), made by `lines/D/extras.py:58-65` (`pairs`). A second program gives the same value: `code/x12/e28_without_diode.py:127` → `e28_without_diode.out.txt:52`, also recorded as NUMBERS N411.
- **Source method:** each of the 8 models and each of the 28 pair averages gets a mean |e|, with photos averaged within a place, places within a set, and sets weighted equally. Places are the stored labels, so every NYUv2, DDAD and iBims-1 photo is its own place. Each pair's gain is 100·(1 − M_pair / ((M_a + M_b)/2)). The printed value is the **mean of the per-pair gains** over the 5 same-line pairs. The interval comes from 2,000 redraws of places within sets (rng 33). Lines are `final.py:18` `U_corr`: MoGe {MoGe-2, MoGe-3, MetricAnything}, Uni, Depth Pro {Depth Pro, Depth Pro 2 L}, FoundationGeo.
- **Verification:** re-implemented on the stored file with the same rng. Result: **5.838 [4.853, 6.976]**, printing as 5.8 [4.9, 7.0]. Different lines: 16.125 [14.191, 18.202], printing as 16.1 [14.2, 18.2]. With the same draws, the pooled ratio (the replicator's primary reading) gives 6.426 [5.330, 7.607]. That is the replicator's 6.43 [5.41, 7.63], with the interval ends moved by draw noise. The replicator's own alternative, the mean of per-pair gains, gave 5.84 [4.91, 6.98], which also matches. Per-pair gains: MoGe-2+MoGe-3 1.5, MoGe-2+MA 3.6, MoGe-3+MA 6.0, UniDepthV2+UniK3D 5.6, Depth Pro+Depth Pro 2 12.5. Pooling gives more weight to the Depth Pro pair, which has larger errors, so the pooled value is higher.
- **Cause: AMBIGUOUS_TEXT.** "Averaging two models of the same line gains 5.8% … over their mean" does not say whether the five pairs' gains are averaged or their errors pooled. The replicator flagged this ambiguity before running. Both readings are legitimate. Paper and source agree.
- **Correction (optional, for clarity):** "Averaging two models of the same line gains 5.8% [4.9, 7.0] over their mean, two models of different lines 16.1% [14.2, 18.2];" → "Averaging two models of the same line gains 5.8% [4.9, 7.0] over their mean, two models of different lines 16.1% [14.2, 18.2] (means of the gains of the 5 and the 23 pairs);"
- **Matters:** no. Under either reading, same-line pairs gain far less than different-line pairs (5.8 or 6.4 against 16.1). The advice in section 5.3 and the conclusion (line 374) stand.

---

## L455.1, L455.2, L455.3: common origin after error correlation

| Row | Printed | Source value (file) | Re-run of source on stored file | Replicator |
|---|---|---|---|---|
| L455.1 | −1.1 [−3.6, .8] | −1.0977 [−3.6131, .7767], `experiments/R2/a_dimed.json:150-154` (`lineage_fg_separate`, "same lineage, with rho"); NUMBERS N025 (`reports/NUMBERS.md:69`) | −1.0977 [−3.6131, .7767], exact | .19 [−2.72, 5.48] |
| L455.2 | −2.3 [−4.5, −.3] | −2.2521 [−4.4960, −.3276], `experiments/R2/a_dimed.json:175-179` (`lineage_fg_in_moge`); N189 (`NUMBERS.md:70`) | −2.2521 [−4.4960, −.3276], exact | −2.94 [−6.66, .54] |
| L455.3 | −4.2 [−5.6, −2.3] | −4.2 [−5.6, −2.3], `experiments/X6_claim1/lines/C/nums2.txt:82` (copied to `LINES_RESULT.md:238`); N305 (`NUMBERS.md:470`) | −4.1575 [−5.6248, −2.3059], exact random path | −2.54 [−6.88, 2.12] |

**Source method.** `experiments/R2/a_dimed.py:56-79` produces L455.1 and L455.2. `lines/C/nums2.py:44-58` does the same with its own code and produces L455.3. The method:
- 19 published unknown-camera checkpoints, including all sizes: MoGe-2 (4), MoGe-3 (2), MetricAnything, FoundationGeo, UniDepthV2 (3), UniK3D (3), Depth Pro, Depth Pro 2 (4). That gives 171 pairs.
- Per set, the pair's gain is 1 − mean|e|(pair average) / mean|e|(better member). **Photos count equally within a set**; place weighting is not used. The gain is averaged over the 7 sets.
- OLS over the 171 pairs, all predictors standardized. Predictors:
  - **three accuracy terms**: the mean over sets of the per-set ratio of the worse member's error to the better member's; the sum of the two members' overall errors; and the absolute difference of those errors;
  - the same-family label;
  - ρ, the Pearson correlation of the photo errors in each set, averaged over sets.
- The printed value is the standardized label coefficient.
- The interval redraws the 19 checkpoints with replacement and keeps only pairs of distinct draws. a_dimed uses 2,000 draws with rng 0, after its A1 bootstrap. nums2 uses 1,500 draws with rng 1, after its other tests.
- Families: in L455.1 and L455.2, **Depth Pro and Depth Pro 2 are separate families** (`FAM` keys `depthpro` and `depthpro2`). In L455.3 they are one family.

**Verification.**
1. Re-implemented on `errors_44runs.npz`, including the exact rng consumption of a_dimed's A1 bootstrap. All six numbers of `a_dimed.json` come back, for the label with and without ρ and for ρ: L455.1 is −1.0977 [−3.6131, .7767] and L455.2 is −2.2521 [−4.4960, −.3276], identical to the stored JSON to every digit shown. Following nums2.py's exact random path (place draws, 100,000 label permutations, then the model draws) reproduces all of `nums2.txt:80-82`, including L455.3 at −4.1575 [−5.6248, −2.3059]. So the stored data equal the source's data, and the paper copied all three correctly.
2. Steps from the source to the replicator (label with ρ, points only, from `verify_g03.json`):

| Step | L455.1 | L455.2 | L455.3 |
|---|---:|---:|---:|
| Source | −1.098 | −2.252 | −4.158 |
| + Depth Pro and Depth Pro 2 one family (replicator; same in L455.3) | −1.457 | −2.524 | −4.158 |
| + ratio term = overall worse/better instead of the mean of per-set ratios (replicator) | −.071 | −2.956 | −2.454 |
| + section 3.1 block places for the gain weighting (replicator) | **.193** | **−2.944** | **−2.540** |
| Replicator's printed value | .19 | −2.94 | −2.54 |

Each change on its own, starting from the source:
- **Ratio term only:** .885, −2.259 and −2.454.
- **Depth Pro family only:** −1.457, −2.524 (no change for L455.3).
- **Block places only:** −.974, −2.163 and −4.094.

The ratio term is the main cause for L455.1 and L455.3. For L455.2 the Depth Pro labelling and the ratio term contribute about equally. Place weighting matters by at most about .2 points.

With 1,500 draws (rng 1), the source's choices with only the ratio term changed give these intervals:
- L455.1: .89 [−2.47, 5.73]
- L455.2: −2.26 [−6.12, 1.25]
- L455.3: −2.45 [−6.51, 2.07]

These are close to the replicator's, so the moved interval ends follow from the method, not from draw noise.

3. The regression the paper's words describe, on correlation plus label only, with the source's data and labels, gives −1.64 [−6.31, 3.15], −3.61 [−8.16, .51] and −9.74 [−17.63, −1.15] (`verify_corr_label_only.out.txt`). These match none of the printed values. The accuracy terms carry real weight in the result.

**Cause, all three rows: SOURCE_METHOD_DIFFERS_FROM_PAPER.** The paper says the gain is taken against the better member per set, that the effect is given per standard deviation of the label "once the correlation of two models' errors is known", and that the intervals redraw models (line 518). It leaves out:
- (a) the three accuracy terms in the regression. They decide the value: with ρ and the label alone, the values are different again (point 3 of the verification). The ratio term has two natural readings, and they give .9 against −1.1 for L455.1.
- (b) that the 19 checkpoints include smaller sizes;
- (c) that photos, not places, count equally within a set, which departs from section 3.1's general rule (small effect);
- (d) for L455.1 and L455.2, that Depth Pro and Depth Pro 2 are separate families. The L455.1 wording names "UniDepthV2, UniK3D and FoundationGeo" as "three families of their own". Read against Table 3's lines, that suggests the Depth Pro line stays together, but in the source it does not.

The replicator filled (a) to (c) from `experiments/R2/PROTOCOL.md:10-11`. That file says "both members' |e| ratio" without saying per set, and it says nothing about Depth Pro. The replicator's choices are reasonable readings of that file, not an error. None of this is a bug in the source.

**Correction** (one method sentence, plus label wording). In S1, second paragraph:
- After "picked again on every data set." insert: "We regress this gain, over the 171 pairs of the 19 published unknown-camera checkpoints (all sizes; photos equal within a set), on the correlation of the two members' errors (per set, averaged over sets), the label, and three terms of accuracy: the mean over sets of the ratio of the worse to the better member's size error, and the sum and the difference of the two members' size errors."
- "is −1.1 [−3.6, .8] if UniDepthV2, UniK3D and FoundationGeo are three families of their own, −2.3 [−4.5, −.3] if FoundationGeo is counted with MoGe, and −4.2 [−5.6, −2.3] with the line table we had fixed first (this one computed later)." → "is −1.1 [−3.6, .8] if MoGe-2, MoGe-3 and MetricAnything are one family and UniDepthV2, UniK3D, FoundationGeo, Depth Pro and Depth Pro 2 each a family of its own, −2.3 [−4.5, −.3] if FoundationGeo is counted with MoGe, and −4.2 [−5.6, −2.3] with the line table we had fixed first (FoundationGeo with MoGe, UniDepthV2 with UniK3D, Depth Pro with Depth Pro 2; this one computed later)."
- Suggested, optional: "With the ratio taken of the two members' overall errors instead, the three values are .9 [−2.5, 5.7], −2.3 [−6.1, 1.3] and −2.5 [−6.5, 2.1]."

**Matters:** no. The paragraph ends "We draw no conclusion", and the paper makes no claim on these numbers. The analysis does show that the sign of L455.1, and whether the intervals of L455.2 and L455.3 exclude 0, depend on unstated choices of covariates. That supports the paper's refusal to conclude. Any later text that leans on "−4.2 [−5.6, −2.3]" as evidence of a common-origin effect would not be robust.
