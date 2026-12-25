# EFFICIENCY-1, result: NO MARK. Gate P1 failed, because I specified it wrongly. After the result, the ensemble at the fewest tokens is within about 2% of itself at full tokens, on whole and on cut photos.

2026-12-25, about 01:05 EST.
- **Rules:** `RULES.md`, with SHA-256 in `FROZEN_SHA256.txt` before the run. CPU only, uncommitted (the owner's scope question is open).
- **Program:** `eff1.py`, run once. The first attempt stopped in `load()` before any number: `read_public` returns 5 values, not 4. That was fixed and logged in `FROZEN_SHA256.txt`.
- **Output:** `eff1.out.txt`, read once (X29's rule).
- **Checks:** one reviewer before the run (`review/`) and a blind recount of the ratio (`recount/`). The recount AGREES on R (L and W), G (L), their intervals and the photo counts.

## The gate, and why it failed
- **The rule:** P1 asked the full-token cut ensemble to repeat R2.A, with an average |e| of .101 ± .001 and a gain of 12.3 ± .3 points **over MoGe-2**.
- **The result:** .0993, and a gain of 29.7 over MoGe-2. So P1 fails, and by the rules there is no mark.
- **After the result, the cause is my own wording.** R2.A's 12.3 [5.4, 18.1] is the gain **over MetricAnything**, not over MoGe-2 (`research_autonomy/experiments/R2/A_RESULT.md` l. 7-10).
- R2.A also counts with its own weights: equal weight per set and scene redraws. This run uses Table 5's counting, with places equal within a set.
- In this counting the full-token cut ensemble is .0993, against MetricAnything's .1122, a gain of 11.51 [4.74, 17.45] (`after_result.py`). R2.A's figure in its own counting is 12.3 [5.4, 18.1].
- So the reference was mis-specified. The data do not disagree with R2.A.

## The numbers, as description only (no mark; camera U; seven sets; 4,325 photos, none lost)
| | Cut photos (L) | Whole photos (W) |
|---|---|---|
| R = A(ensemble, few) / A(ensemble, most) | .9966 [.9772, 1.0184] | .9997 [.9795, 1.0223] |
| R with cross-fitted offsets | .9969 [.9769, 1.0195] | .9910 [.9705, 1.0148] |
| G = gain of the few-token ensemble over MetricAnything at most | 11.81 [4.71, 17.89] | 11.21 [3.48, 17.60] |
| Negative control (few := most) | R = 1 exactly | R = 1 exactly |
| Power: planted 5% rise detected | 200 of 200 | 200 of 200 |

- **Had P1 been specified as intended,** the marks would read PASS: R's upper end is at most 1.03 in both frames, and G's interval is above 0 on cut photos. That is a reading after the result, not a mark.
- **Per set, R varies:** KITTI 1.13 (cut) and 1.12 (whole), ETH3D 1.11 and 1.10, DIODE .88, NYUv2 .94 and .98. The average hides set-level moves of ±13%.
- **G is negative on ETH3D and DDAD** (-27 and -26), as R2.A already found for the ensemble against MetricAnything.
- **Each member's own few/most ratio:** MetricAnything 1.018 (cut) and 1.034 (whole); FoundationGeo 1.002 and 1.005; UniDepthV2-L .956 and .987; UniK3D-L .997 and .957. Members lose and gain differently, and the averaging cancels them.
- **Hybrid** (MetricAnything at full tokens, the other three at few): .989 (cut) and .975 (whole) of the full-token ensemble.
- **MoGe-2 on cut KITTI:** few minus most is +.040, the same sign as X17 (more tokens give a lower error).
- **Cost** (X25's A4000 timing): few-token ensemble 1.90 h, full-token ensemble 4.34 h, MetricAnything at full tokens 1.64 h. That is 1.16 and 2.65 times one model.

## What this means (the team lead decides; no paper text from me)
- No mark, by the frozen rules.
- If the team lead accepts this description, the paper could say: [E] only, on the seven exposed sets the ensemble's average error at the fewest tokens is within about 2% of its full-token value (R .997 [.977, 1.018] cut, 1.000 [.980, 1.022] whole), at about 1.2 times one model's cost. It is not shown on fresh data, and set by set it moves by up to ±13%.
- A clean test would need new rules with a correct gate (the gain over MetricAnything in R2.A's own counting), written before a new run. Since these numbers are now seen, it would not be blind.
- **Limits:**
  - The seven sets are exposed.
  - Gate 1's fresh 16.5% has no few-token runs.
  - With sets as units, ML-1 finds that the ensemble's lead does not hold.

## Forecast against result
PASS 25%, KILL 40%, otherwise 35%. Result: no mark, because the gate was mis-specified. The description points to the PASS side.
