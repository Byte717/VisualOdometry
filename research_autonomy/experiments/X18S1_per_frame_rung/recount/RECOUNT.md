# X18-S1 blind recount (verdict-bearing numbers)

One fresh agent (sonnet), 2026-12-25. It was given RULES.md and the devpack only; it was barred from out.txt, err.txt, REVIEW.md and code/. It wrote its own program (`recount.py`, sha256 10b90b8b…, 88 lines) and returned the report below. It used its own random streams and 2,000 place redraws per family, so its intervals differ slightly from the run's.

## Agreement with the run (out.txt)

| quantity | run | recount |
|---|---|---|
| R2 / R4 / R5\* / R7 pooled | .0781 / .0715 / .0620 / .0496 | .0781 / .0715 / .0620 / .0496 |
| K+Z1 pooled; ARKit / AV2 / ETH3D | .0767; .0387 / .1449 / .0465 | .0767; .0386 / .1449 / .0465 |
| K+B1 pooled | .1683 | .1683 |
| (i) D(K+Z1 − R5\*) | +.0147 [−.0039, +.0352] | +.0147 [−.0032, +.0354] |
| family gains over R5\* | +36.9, −323.5, +48.6 | 37.0, −323.4, 48.6 |
| (ii) D(U+Z1 − R4) | +.0061 [−.0133, +.0277] | +.0061 [−.0125, +.0279] |
| K+Z1 over R4 | −7.2 [−37.7, +19.1] | −7.16 [−38.04, +17.85] |
| K+B1 over R4 | −135.2 [−192.8, −86.6] | −135.2 [−193.6, −84.0] |
| no ARKit: K+Z1 / K+B1 over R4 | −28.1 [−72.0, +8.9] / −208.3 [−297.8, −139.0] | −28.16 [−72.32, 8.24] / −208.3 [−296.0, −134.3] |
| no AV2 | +46.5 [+36.5, +55.4] / +29.6 [+12.0, +45.6] | 46.53 [36.10, 55.08] / 29.58 [11.72, 46.19] |
| no ETH3D | −52.1 [−104.4, −7.5] / −262.4 [−370.7, −174.3] | −52.01 [−103.8, −8.46] / −262.3 [−373.3, −168.9] |
| KILL with each family left out | [False, False, True] | [False, False, True] (from its upper ends) |
| placebo D (σ 0) | −.0495 [−.0586, −.0418] | −.0495 [−.0579, −.0416] |
| C2 junk σ .50 kills in every family | holds | holds (upper ends −425, −574, −243) |
| verdict | inconclusive | inconclusive |

Every verdict-bearing number agrees to the third decimal (points) or within bootstrap noise (intervals). Not recounted: C1, C3, C4 (description or mechanical; C4's 8.9e-16 is a code identity check). The Arm W k-curve and the description lines were not recounted (no verdict rests on them).

## The recounter's report (verbatim)

**Verdict (RULES §5): INCONCLUSIVE.** No PASS (both conditions fail). No KILL: K+Z1's upper gain over R4 is 17.8, not < 5. Not "between", since the lower end is −38.0.

Arm P, σ .02, point [95%]. Own program: /private/tmp/s1recount/r.py. 800/799/373 frames, 20/20/10 places.

**Rungs: pooled; ARKit / AV2 / ETH3D**
- R2 .07812 [.06747, .09024]; .07228 / .05366 / .10841
- R4 .07154 [.06319, .08029]; .06531 / .05539 / .09393
- R5* .06199 [.05519, .06899]; .06135 / .03421 / .09041
- R7 .04963 [.04329, .05605]; .05513 / .02566 / .06811

**Arms, pooled**
- K+Z1 .07667 [.05866, .09814]; .03863 / .14485 / .04651
- U+Z1 .07762 [.05920, .09942]
- K+B1 .16830 [.13092, .20823]
- U+B1 .17144 [.13329, .21197]

**Marks**
- (i) D(K+Z1−R5*) +.01468 [−.00319, +.03544]. Family gains: ARKit 37.0, AV2 −323.4, ETH3D 48.6.
- (ii) D(U+Z1−R4) +.00608 [−.01251, +.02792].

**KILL quantities (gain % over R4)**

| Families | K+Z1 | K+B1 | D(U+Z1−R4) |
|---|---|---|---|
| all | −7.16 [−38.04, 17.85] | −135.2 [−193.6, −84.0] | as (ii) |
| no ARKit | −28.16 [−72.32, 8.24] | −208.3 [−296.0, −134.3] | +.02249 [−.00513, .05474] |
| no AV2 | 46.53 [36.10, 55.08] | 29.58 [11.72, 46.19] | −.03817 [−.04889, −.02733] |
| no ETH3D | −52.01 [−103.8, −8.46] | −262.3 [−373.3, −168.9] | +.03391 [.00754, .06484] |

**Placebo control (σ 0)**
- K+Z1 .07169, placebo .12121.
- D = −.04952 [−.05787, −.04156].
- By family: ARKit −.0664, AV2 −.0093 [−.0145, −.0046], ETH3D −.0728.

**Junk (σ .50), gain over R4, upper ends:** ARKit −425, AV2 −574, ETH3D −243. All < 5, so the control holds.

**Readings I chose**
- R5* and R7 constants are fixed from the data, not refitted per bootstrap redraw. Refitting R5* gives D(i) [−.00198, .03695], with the same outcome.
- The placebo follows your definition: average of the per-donor errors, with |e_K| only if no other frame in the place returns. A frame whose own Z1 is missing still gets donors in the placebo.
- A Z1 or B1 fallback takes the rung value without noise.
- Random streams are my own, so noisy values and intervals will differ slightly from yours.

I did not run C1, C3 or C4 (not in your list). I did not open the forbidden files and wrote nothing in the repo.
