# Diagnosis, group G13_test_not_run: the odds in S4 (paper line 509)

Rows: L509.1, L509.3, L509.4, L509.6, L509.7, L509.9, L509.10. Replicator task: G13_test_not_run__b.

## Short answer
The paper prints exactly what its source computes. The rerun of the source program gives .133, .067 and .682 (printed .13, .07 and .68). The blind replicator got 0, 0 and .991 because it made two choices that the paper does not settle. Both are reasonable readings of the paper's one sentence:
1. **Pooled places or one set at a time.** The replicator's primary reading R1 pooled the places of all old sets of a kind into one mock set. The source lets each old set in turn stand for the new set of its kind, and then averages the chances over the sets of that kind.
2. **How many photos make a place.** The replicator took the mean of all stored photos of a place. The source draws as many photos per place as the plan had: two for a truck place and up to three for a walking group. Other unstated details of the source matter little: 55 map cells as draw units on the trucks, and levelling of 29 quarter-size groups on foot.

Either choice alone brings "holds on both" to about 0. All seven rows: **AMBIGUOUS_TEXT**. No verdict of the paper changes. A method sentence should be added, because the size of the odds depends on these unstated choices.

## Sources
- Paper line 509 prints .13 and .68 at .020, and .07 and .68 at .025. Its comment gives: N448; OWNER_PAGE.md; ruler_check/ODDS.md; code/x6_odds.py; "FIORD on foot, no place lost".
- **N448** is at `reports/NUMBERS.md:612`, with values ".13, .07; .68". Its source is `code/paper_numbers_3.out.txt:29`, which reads "both sets pass .13 at a ruler bound of .020, .07 at .025; at least one refuted .68 at both".
- **PN3 does not compute.** `code/paper_numbers_3.py:63` only checks that the strings stand in these places:
  - `experiments/X6_claim1/ruler_check/ODDS.md:25`: `| none | .020 | .18 | .13 | ...`
  - `ODDS.md:26`: `| none | .025 | .10 | .07 | ...`
  - `ODDS.md:39`: `| none | .53 | .68 | ...`
  - `experiments/X6_claim1/OWNER_PAGE.md:36`: "about 1 chance in 8 ... and 2 in 3 to refute it on at least one (corrected odds, limit .020)"
  
  The program then prints a fixed text.
- **Where the numbers come from.** The ODDS.md values were made by `code/x6_odds.py` (FIORD on foot, no place lost, 1000 runs per old set). Its raw output was kept only in a scratchpad that is no longer in the repository. So I reran it.

## The source's method (`code/x6_odds.py`, with the verdict functions of `code/x6_score.py`)
**Data.** `experiments/X6_claim1/odds_exposed_errors.json.gz`, which holds per-photo e of five models on the ten old sets, camera unknown.

**One mock set.** Each old set stands in turn for the new set of its kind:
- **Trucks:** KITTI, DDAD and RELLIS-3D.
- **On foot:** NYUv2, ETH3D, iBims-1, DIODE, HAMMER, ZEDD and FIORD.

A run builds the mock set like this:
1. Draw places of that old set, with replacement: 75 truck places, or 104 walking groups.
2. For each drawn place, pick at random 2 photos (trucks) or up to 3 (on foot), and average them. The MoGe line is the mean of moge2 and metricanything_pointmap; the Uni line is the mean of unidepth_v2 and unik3d.
3. **Trucks only:** the 75 places are put into 55 map cells (4, 3, 15×2, 38×1), and the redraws use these cells.
4. **On foot only:** 29 of the 104 groups are marked as having quarter-size photos. The marks must then also hold after levelling.

**Verdict.** `x6_score.stats` and `x6_score.verdict` give it, with 2000 redraws. tau_total = tau_place = τ.
- **Holds:** every lower bound is at least .15, namely M1 (c_place less the ruler term), M2 (rank correlation) and the three versions of M3 (c corrected). The set is also not refuted.
- **Refuted:** the upper bound of c or of c_place, without correction, is below .25.

**Combining.** 1000 runs per old set. The chance for a kind is the mean over its old sets, and the two kinds are taken as independent:
- P(both hold) = P_trucks × P_foot
- P(refuted somewhere) = 1 − (1 − R_trucks)(1 − R_foot)

## Checks run (CPU, `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I`)
| Script (this folder) | What | Result: P(both hold) at .020 / .025; P(refuted on at least one) |
|---|---|---|
| `run_source_odds.py 1000` → `source_odds_1000.json` | The source's own `x6_odds.runs()`, imported unchanged. The seeds are those of x6_odds.py, so these are the 1000 runs behind ODDS.md | **.1330 / .0668; .6823**. By set at .020: DDAD .719 (KITTI and RELLIS-3D 0, both refuted 1.00); NYUv2 .23, ETH3D .00 (refuted .20), iBims-1 .895, DIODE .00 (refuted .128), HAMMER .977, ZEDD .999, FIORD .78. These equal the per-set table of ODDS.md |
| `run_variants.py 200`, V1 | Source code, but every photo of a place averaged (cells and levelling kept) | 0 / 0; .706. DDAD now holds in 0 of 200 runs |
| `run_variants.py 200`, V2 | Source code with the replicator's R2 choices: all photos, no cells, no levelling | 0 / 0; .706. By set it matches the replicator's own R2 (DDAD 0, ETH3D refuted .42 against .405, DIODE .40 against .353, FIORD holds .54 against .553). So the replicator's code has no bug |
| `run_variants.py 200`, V3 | Source code with 2 or 3 photos per place, no cells, no levelling | .142 / .079; .684. The photo count alone brings back the printed values; cells and levelling move them only by about .01 |
| `run_pooled_q23.py 200` | The replicator's pooling (R1), with the source's redraw and verdict | .004 / 0; .305. Pooling alone brings "both hold" to about 0. The replicator's .991 for "refuted" needs pooling and all-photo means together |

**Why the photo count matters on DDAD.** With all photos averaged, the centred place scatter is σ_p = .048, so τ/σ_p = .41 at τ = .020. M1 at the point is then (√.495 − .41)² = .08, below .15. With 2 random photos per place, σ_p = .099, τ/σ_p = .20, and M1 = (√.568 − .20)² = .30. Since only DDAD can pass among the truck sets, the whole chance of "holds on both" depends on this choice.

## Rows
| Row | Printed | Replicator (R1) | Source value | Verified (rerun) | Cause |
|---|---|---|---|---|---|
| L509.6 | .13 | 0 | .13 (ODDS.md:25; PN3:29; N448) | .1330 | AMBIGUOUS_TEXT |
| L509.7 | .68 | .991 | .68 (ODDS.md:39; PN3:29) | .6823 | AMBIGUOUS_TEXT |
| L509.9 | .07 | 0 | .07 (ODDS.md:26; PN3:29) | .0668 | AMBIGUOUS_TEXT |
| L509.10 | .68 | .991 | .68 (ODDS.md:39, "does not depend on tau") | .6823 (refutation uses no τ) | AMBIGUOUS_TEXT |
| L509.1 | 1 (in "1 chance in 8") | 0 (8P) | OWNER_PAGE.md:36, from .13 | 8 × .1330 = 1.06 | AMBIGUOUS_TEXT (follows L509.6) |
| L509.3 | 2 (in "2 in 3") | 2.973 (3Q) | OWNER_PAGE.md:36, from .68 | 3 × .6823 = 2.05 | AMBIGUOUS_TEXT (follows L509.7) |
| L509.4 | 3 (in "2 in 3") | 2.018 (2/Q) | OWNER_PAGE.md:36, from .68 | 2 / .6823 = 2.93 | AMBIGUOUS_TEXT (follows L509.7) |

**Why not another class:**
- **Not PAPER_TRANSCRIPTION:** the printed values equal the source, and the rounding is right.
- **Not SOURCE_ERROR:** the rerun reproduces ODDS.md, and the program does what its docstring says. A separate audit (`experiments/X6_claim1/audit_silent/odds.md`) had also matched its arithmetic.
- **Not REPLICATOR_ERROR:** the source's own code, given the replicator's choices, gives the replicator's numbers.
- **Not SOURCE_METHOD_DIFFERS_FROM_PAPER:** the sentence in the paper ("redrawing the places of the old sets as if they were the new ones") is not contradicted by the source. It is only incomplete, and it admits both readings.

## Proposed correction (one change covers all seven rows)
Paper line 509. Old:
> They come from redrawing the places of the old sets as if they were the new ones, with a bound on the ruler error of .020 (.13 and .68; at .025 it is .07 and .68).

New:
> They come from letting each old set in turn stand for the new set of its kind (KITTI, DDAD and RELLIS-3D for the trucks; the other seven, FIORD among them, for the walk), drawing from it as many places and photos as the plan had (75 places in 55 map cells with two photos each; 104 groups with up to three photos each), applying the plan's rule with a bound on the ruler error of .020, and averaging over the old sets of each kind, the two kinds taken as independent; 1,000 runs per old set (.13 and .68; at .025 it is .07 and .68). Only DDAD ever passes among the truck sets; with every photo of a place averaged, or with the places of a kind pooled, the claim would almost never hold.

## Does it matter?
**No verdict or claim changes.** The paper offers the odds only as a disclosure that low odds were known at the stop. It says that they are "no forecast", and it gives the stop another reason. Under every reading tried, the chance that the claim holds on both sets is low: 0 to .36 across the replicator's readings R1 to R5, and .13 in the source. Still, the printed .13 rests on unstated choices and on DDAD alone. The method sentence above tells the reader how fragile the number is.
