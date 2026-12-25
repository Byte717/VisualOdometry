# A3-S1 result: the place part with the seven benchmarks as units

**Class: PASS on cut and on whole photos, camera unknown. The proviso is closed: K4 holds with PU1's NYUv2 rooms (section at the end).** [E], post hoc: a description with a registered wording rule, not a confirmatory test. The pass marks were known to be met before the run; only the gate, the controls and K4 could have changed the class (RULES, "What is known").

- Rules and program frozen in commit 811fc60 (`RULES.md`, `s1.py`; one review, 11 points taken over) before any real error was read. Run once: `run.out.txt` (exit 0, 12.6 s CPU). Blind recount by a fresh agent from the rules alone: `recount/rc.py`, `recount/rc.out`.

## Numbers (camera unknown, paper places, sets equal)
| | Cut photos | Whole photos |
|---|---|---|
| Per set: NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER | .772, .686, .198, .730, .495, .141, .767 | .760, .494, .208, .646, .459, .141, .778 |
| Pooled mean, t(6) 95% interval | .54 [.29, .79] | .50 [.26, .73] |
| Exact sign-flip p over 2^7 | .016 (all seven positive; the smallest p possible) | .016 |
| Leave one set out (worst lower end; every p) | .21 (without iBims-1); .031 | .19 (without iBims-1); .031 |
| Prediction interval for one more set (Fisher z) | [−.31, .93] | [−.32, .91] |
| K4: DDAD as its 23 drive groups, DIODE as its 6 scenes | .55 [.30, .80] | .51 [.28, .74] |

- **Controls (5,000 null shuffles, 2,000 plants, seed 20261225):** reproduction gate holds (28 values within .0045 of X22's `shared.out.txt`); N1, the share of null values above 0 per set, lies between .471 and .523 (KITTI on cut photos is the lowest); N2, the false-positive rate, is .045 (cut) and .043 (whole), against a size of .047; PC, a plant at .40, is found in .877 and .875 of plants (with the bar of .15 as well, .656 and .651; plants at .25 are found in .615).
- **True camera (description):** pooled .52 [.08, .96] cut and .51 [.08, .95] whole, sign-flip p .047; P2 and P3 fail (with any one set left out except DIODE the lower end is below 0; DIODE is −.52).
- **Ten sets of Table 4** (description; ZEDD, RELLIS-3D and FIORD are [P]): .53 [.35, .70], sign-flip p .002.

## Recount
A fresh agent wrote its own program from `RULES.md` and did not see `s1.py` or the output. It agrees on every deterministic number to within .001 (pooled .5411 [.2902, .7920] and .4981 [.2646, .7315]; all 14 leave-one-out values; K4 .5528 [.3037, .8018] and .5114 [.2792, .7435]), on N2 (.049, .044) and PC (.888, .888) within the tolerances, and on the class. **One Monte Carlo number misses its tolerance:** N1 for KITTI on whole photos, .512 here and .486 in the recount (tolerance ±.02; about 2.6 standard errors of the difference of two 5,000-shuffle estimates). N1 holds in both programs; the recount's KITTI value on cut photos, .455, is close to the edge of .45. The recount also notes that the plant gives a realised mean c_place of about .36, not .40 (bias of the ratio c_place on few places), so the positive control is slightly conservative.

## What the main lead may do with it (in words; no paper text here)
- The front matter's vote count ("on five of seven benchmarks … place part .46 to .78 … not clearly on two") can be replaced by the pooled place part with the benchmarks as units, camera unknown: about .54 on cut and .50 on whole photos, all seven sets positive, and no single set needed. This also removes the dependence on HAMMER's lower end of .04 and on counting a set as "shown" (A3 F003, part of F002).
- It must carry, beside it or one step away: [E]; computed after the per-set values were known; the prediction interval for one more benchmark reaches below 0, so a new benchmark may show none; with the true camera the pooled value is not robust (P2 and P3 fail, DIODE is negative); a wrong measured depth that scatters from place to place gives the same signal (section 3.4; A3 F039; S1 does not touch this); and the number .15 of section 4.1 is not met by this, because that bar was for corrected values at new places.
- K4 is provisional: when PU1 reports NYUv2 at its real rooms, the pooled lower end must be recomputed with that value (RULES, K4). On DDAD the place part still hangs on UniDepthV2-L (A3 F095).

## Files
`RULES.md`, `s1.py` (frozen, 811fc60), `run.out.txt`, `run.err.txt`, `recount/rc.py`, `recount/rc.out`, this page.

## K4 after PU1 (added 2026-12-25, at the team lead's request; class unchanged, so no recount)
PU1 has reported (commit cc44a8d; `reasonedIdeas/other_directions_checks/place_units/RESULT.md`). From its rerun of `code/x22/shared.py` at real units (`out.tar.gz`, `out/drive/x22_shared.out.txt`), NYUv2's c_place at its 215 real rooms is .76 on cut and .74 on whole photos (paper blocks: .772 and .760). PU1's DDAD drive-group values, .57 and .55, agree with S1's .571 and .547. As K4 says, NYUv2's room value replaces the paper-block value, DDAD stays at its 23 drive groups and DIODE at its 6 scenes (`k4_pu1.out.txt`):

| Camera unknown | Pooled, t(6) | Sign-flip p | Worst leave-one-out lower end; largest leave-one-out p |
|---|---|---|---|
| Cut | .55 [.30, .80] | .016 | .23; .031 |
| Whole | .51 [.28, .74] | .016 | .21; .031 |

- **K4 holds, and P1 to P3 still hold.** S1 is PASS, no longer provisional.
- **PU1's caveat applies to every per-set value:** no available unit covers. Under PU1's two-level plant the paper's 90% intervals cover 32.5% on NYUv2 and 63% on DDAD, and rooms, scenes and drive groups do no better. NYUv2 behaves like about 10 independent places and DDAD like about 15, if that structure is random.
- **This touches S1 less than the per-set intervals.** S1 uses the seven sets as units and only their point values, which hardly move with the unit (NYUv2 .77 to .76, DDAD .49 to .57). The sets themselves remain a fixed, chosen seven, and the prediction interval for a new set still reaches below 0.
