# Check of capacity (shared-bias-1, error-model-1, other-fields-3): kills confirmed
Code: `check.py` (own implementation; `check.py extra` for the last two items). Protocol as in `PLAN.md`: published per-image errors, no intrinsics unless stated, raw. Gain = % lower macro mean |e|, 95% scene bootstrap.

**Reproduction.** All 23 dev arms rerun exactly. Own code gives the same k values and gains: ensemble .1009 to .1002, 0.75% [0.2, 1.2] judge, -0.72% [-3.4, 1.1] dev; three large models .1160 to .1152, 0.69% [-0.4, 1.7] judge, -1.50% [-4.3, 0.7] dev.

**No leakage found.** k comes from the dev half of the other six sets, truth cancels in Delta, no image is dropped, thresholds match the idea texts. One judge run, 23 logged calls, as reported. `test.py` was last saved after the dev output and before the judge run; it still reproduces the dev output exactly.

**Could a better version have passed? No.** These are upper bounds, with k chosen on the scored scenes themselves:
| Choice (ensemble, L minus S, all scenes) | gain |
|---|---:|
| one k (.06) | 0.4% |
| one k per lineage | 0.9% |
| one k per benchmark set | 1.2% |

- The rules need 4 to 6%. Other forms (L-B, B-S, scene-median Delta, no MoGe-2, Depth Pro 2 H-S added) reach at most 1.6% with one best k.
- Single lineages with their own best k: 0.0 to 0.6%, against 3% and 5% required.
- Fitting k on all scenes of the other six sets: 0.46% [0.0, 0.8] judge.

**Why it fails.** Delta points the right way for the ensemble's set bias in 3 of 7 sets (ETH3D, iBims-1, HAMMER). On DIODE and DDAD the small models are on average nearer the truth than the large ones, so there is no common pull that grows as models shrink.

**Corrections to RESULT.md (verdicts unchanged)**
- "Without ETH3D both arms are about 1% worse" is wrong for the ensemble: it is -0.1% [-0.7, 0.4]. It holds for the three large models (-0.9% [-1.8, -0.2]).
- The Depth Pro 2 arm uses the L checkpoint; the ideas name H. With H the best possible gain is 0.3%.
- shared-bias-1 also asked for separate camera and size parts; this was skipped without a note. Dev: size part 0.6% [-3.5, 3.2], camera part -0.5% [-1.6, 0.6].
- The judge interval [0.2, 1.2] holds k fixed. The dev half has the opposite sign, so it is not evidence of a small real gain.

**Stand-in for maps.** On 52 pack images (dev half, three video sets) the mean of per-image errors gives .0858 and the log-averaged map .0854. Fine for this purpose.

**Still untested.** The "no gain on training families" prediction (no training lists). It cannot rescue the ideas, given the bounds above.

**Judge looks by this check:** 7 logged calls with "check" in the note. The upper bounds, slopes and set means also read judge scenes through `lib.published` and are not in the log.
