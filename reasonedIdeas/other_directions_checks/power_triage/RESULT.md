# PT1, result: nothing on PA1's reopen list reopens as the same test. Two kills (K7, K13) were readable after all

2026-12-25, about 02:20 EST.
- **Rules:** `RULES.md`, with `pt_run.py`, `rule_types.json` and `supply.json`, frozen and committed as abeb861 (`HASHES.txt`) before the run.
- **Run:** one run (`result.json`), analytic and taking seconds of CPU, using PA1's committed extraction. No model, GPU, cluster or download.

## Controls: both pass

- **P1** (reproduce X26). Using X26's own planted trials (SE from the median lower half-width at c = .20; mean planted rise .222), the method gives **47%** power against X26's simulated **43%**. The window was 43% ± 10.
- **P2** (an informative kill must read as readable). Camera-3's consensus condition, 1.7 [1.1, 2.3] against a bar of 3, gives power **.99** at 1.25 × 3.

## Per item

**The margin:** 1.25 × bar for "≥ bar" rules, 0.75 × limit for "≤ limit" rules, and a 5% design effect (a default, flagged) for C1's "interval above 0".

**Columns:**
- **Power:** the test's own rule at that margin, with its own noise.
- **MDE80:** the true effect the test detects with 80% power.
- **Needed:** the units a test would need to reach 80% at the margin, against what the archive can supply.

| Item | Class | Power | MDE80 | Units used → needed (supply) | Note |
|---|---|---|---|---|---|
| R4.C1, C1 over MoGe-2 + constant | **not readable, stays closed** | .46 (other half .53) | 7.6% | 372 → 855 sites (442) | Supply would add the Gate 1 sets, which changes the 7-set estimand. Site scaling is optimistic for a set-equal macro, and PU1 shows these sites are not independent. |
| K44, did C1 learn lens repair | **closed by X26** | .15 / .32 / .43 at design effects .2 / .4 / .5 | — | — | K44 names no design effect (.5 was a self-test plant). X26's own control: 43% at .20. |
| R3.cam1A, same-camera focal averaging | **not readable, stays closed** | .67 (.70) | 7.3% | 14 → 49 scenes (30) | The 16 extra dev scenes were already seen. Only 3 camera types, so site scaling is optimistic. Largely answered since by K53 (7.0% [2.3, 11.5]). |
| R3.d11, regularised focal solve | **reopenable only as a new test** | .62 (.68) | 8.3% | 24 → 168 (386) | The supply is one-image exposed benchmark sites, not judge-half scenes, so it is another estimand. Needs GPU inference (one 24 GB GPU). |
| R3.d15, AbsRel-optimal shift | **reopenable only as a new test** | .62 (.60) | 2.5% | 24 → 182 (386) | As R3.d11. Site scaling is optimistic (leave-one-set-out over 4 families). |
| R3.sweep.4, stability weights | **not readable, stays closed** | .43 | — | 24 → 2,856 (386) | The gain's SE is driven by one outlier scene. |
| K7, lens blur gives scale | **readable as run** | .90 (other half .83) | sd .167 | 18 | Its test could see a true spread 25% under the limit. The kill (.252 [.149, .328] against .20) stands. |
| K13, stop sign as a size label | **readable as run** | .91 (.90) | sd .101 | 71 | As K7. The kill (.136 [.09, .18] against .12) stands. |
| R3.ws3, R3.tt1, X11.speed | **not triageable** | — | — | — | No interval to estimate noise from (PA1: unreadable). |
| TB1 | **not applicable** | — | — | — | A one-sided bound; its question is now with PU1 and X20. |

**Which half of the interval:** "power" uses the half on the side the estimate must cross when the true value lies beyond the bar: the lower half for gains, the upper half for spreads. The other half is given in brackets. No class changes either way, and K7 is the closest, at .83.

## What it means

- **Nothing on PA1's reopen list reopens as the same test** under the rule that a reopen needs a positive control that passes on the real test bed.
- **Two items could be retested only as new tests,** on other units with GPU inference: R3.d11, the regularised focal solve, and R3.d15, the AbsRel-optimal shift. Each needs about 170 to 180 exposed benchmark sites, with the site scaling optimistic for R3.d15. That is input for the lead's ranking, not a plan.
- **K7 and K13 move out of PA1's "borderline":** their tests could see a modest effect past their limit with ≥ 80% power, so their kills are informative at that margin.
  - PA1 counted them borderline because their intervals contain the limit. That is still true, and both kills stand.
  - **PA1's count** reads 31 informative of 43. With these two read as informative at a margin it would be 33 of 43 (77%), still under PA1's 80% mark.
- **C1's failed third condition** (3.8% [−1.3, 8.4]) could not see a 5% gain: power .46 at 5%, needing about 2.3 times the sites, from a set-equal estimand that has no spare sites.
  - So "C1 failed" is a not-shown, not a shown absence. This agrees with PA1 and with the paper's own wording.

## Checks

- **Blind recount:** a fresh agent wrote its own code from the rules and inputs only, without opening `pt_run.py`.
  - For K7, K13, R3.d11 and R3.d15 it agrees on every class, and on powers and MDE80 within .01.
  - It first chose the other half of the interval; its figures for that half match the bracketed values.
  - It also notes that `result.json` floors the unit factor at 1 for readable items: n_needed shows 18 and 71, where the plain formula gives 8 and 29. No class changes.
- **The single review's findings** were all taken in before the freeze (RULES, "Fixes after the single review").

## Limits

- The method is a normal approximation from each test's printed interval. It has no access to raw per-unit data, and treats multi-quantity tests as independent; the fully dependent value is reported too.
- The supply counts come from an agent's reading of the archive, with citations in `supply.json`. Several supplies change the estimand, and those are not called reopenable.
- The design effect for C1 (5%) is a default, not a registered mark.
