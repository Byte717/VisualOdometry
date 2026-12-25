# A1-I1 RULES: load-bearing method fields (frozen before adjudication)

Approved by the team lead (2026-12-25). Question: of the alternative readings that A1's blind replicators recorded (765 alternatives on 397 rows), which are admissible readings of the paper's text, and which of those would change a printed digit or a verdict class? Can at most 10 method fields resolve them all, together with the 43 DIFFERS rows whose cause was AMBIGUOUS_TEXT or SOURCE_METHOD_DIFFERS_FROM_PAPER?

## Inputs (read only)
- `returns/*/recomputed.json`, `recompute/second_chance/return.json` and `returns_fix/*/recomputed.json`: the alternatives, with point/lo/hi, and the primary values with their seed SDs.
- `COMPARE_FINAL.json`, `LIST.json`, `AMBIGUITIES.md`, `diagnose/*/diagnosis.json` and the paper.

## Fields (fixed here; X = needs free text)
| Field | Covers |
|---|---|
| F1 | Weighting of units: photos, places or sets equal; photos as places; drives equal. |
| F2 | Aggregation across sets: mean of per-set metrics vs pooled. |
| F3 | Run or model set: which runs, sizes, selection rule. |
| F4 | Kind of average: averaged map vs mean of members' signed errors; pooled vs mean of per-pair gains. |
| F5 | Geometry or measure: image plane, share measure, ray vs axis, mask. |
| F6 | Fitting or interpolation rule: criterion of a fitted constant, interpolation between grid points. |
| F7 | Resampling: number of draws, interval type, seed, percentile definition, exact vs redraw. |
| F8 | Refit inside each draw vs fit once. |
| F9 | Sensitivity or share rule: common vs per-model share, grid of shares. |
| F10 | Comparison definition: which comparison, reference or denominator, band or threshold, what is counted. |
| X | None of these. |

## Step 1. Blind adjudication (one agent)
- **What the adjudicator sees:** each alternative's label, the row's description, the replicator's primary method and ambiguity text, AMBIGUITIES.md and the paper.
- **Masking:** every number in these texts is masked, except digits inside names such as MoGe-2 or UniK3D. The adjudicator sees no recomputed value of the primary or of the alternative, and does not open `values.json`, `COMPARE*`, `returns*`, `recompute/` or `diagnose/`. It may read the paper's text, which holds the printed values.
- **Counts:** 762 recorded alternatives plus 3 planted, 765 in all. 160 percentile-definition alternatives are F7 automatically.
- **Files:** `items_blind.json`, `diag_blind.json`. Key sha256 `1d807b3f…0b21`. Recount sample: 76 alternatives and 4 rows, in `recount_sample.json`.
- **Admissible** means the alternative computes the same named quantity, on the same data and in the same unit, under a reading that the paper's text permits. In practice it traces to an AMBIGUITIES.md entry or to a paper sentence.
- **Inadmissible** means any of:
  - a data variant (another file or set, such as `rellis_nocomp`);
  - a different quantity or unit;
  - a confirmed error (suffix-based run selection, the mixed image plane of Table S5);
  - a robustness side analysis that the text does not claim;
  - a planted reading.
- **Output per alternative:** admissible yes/no, a field F1–F10 or X, and one line of reason.
- **The 43 diagnosed rows:** the adjudicator also assigns a field to each of the AMBIGUOUS_TEXT and SOURCE_METHOD_DIFFERS_FROM_PAPER rows from the diagnosis's explanation. The paper's value is masked in that text as well.
- **Planted readings:** 3 alternatives are mixed in at random (key sealed in `plant_key.json`). They are a nonsense weighting, a data variant, and a reading with no trace in the paper or in AMBIGUITIES.md. All 3 must be ruled inadmissible.

## Step 2. Recount
A second agent adjudicates a random 10% of the alternatives (seed 20261225) and 10% of the diagnosed rows, independently. Agreement on admissibility and on field is reported. If agreement on admissibility falls below 80%, the result is marked "adjudication unreliable".

## Step 3. Load-bearing test (mechanical, `i1.py`)
For each admissible alternative, it is compared with the **primary recomputed value** of its row, so the question is whether the choice between two readings matters:
- **Digit change:** the alternative and the primary round to different values at the row's printed precision, and they differ by more than the A1 tolerance. For points the tolerance is .55 of the last digit. For interval ends it is max(.55 of the last digit, 4 × the primary's seed SD of that end).
- **Verdict change** (rows with an interval only): the class of the interval against 0 (above, includes, below) differs between the alternative and the primary.
  - It counts as a flip only if the crossing end lies past 0 by more than 1.645 × the primary's seed SD of that end (D163).
  - Otherwise it counts as "edge".
  - For exact intervals (SD 0), any class difference counts.
- **Percentile alternatives:** the percentile-definition alternatives of exact intervals (`lo_alts`, `hi_alts`) are included automatically as admissible F7.

## Controls
- **Positive:**
  - Each group below must have at least one row with an admissible alternative flagged as a digit change, in the expected field:
    - L257.1–4, aggregation, F2;
    - L279.3, L287.11 or L287.13, refit, F8;
    - L536.7–10, share rule, F9.
  - All 3 planted readings must be ruled inadmissible.
- **Negative:**
  - The `rellis_nocomp` alternative of L372.1, if present, must be ruled inadmissible.
  - No F7 percentile-definition alternative may produce a verdict flip beyond the edge.

## Verdict
- **PASS:** all controls hold, at most 10% of admissible load-bearing alternatives are field X, and at least 95% of the 43 diagnosed rows map to F1–F10. The card then lists each field with the rows where it changes a digit or a verdict, and a proposed method sentence.
- **KILL:** more than 10% need field X, or any control fails. Then A1 part C's prose stays and no card is built.
- **Not read:** if adjudication is unreliable (step 2), the result is not read.
