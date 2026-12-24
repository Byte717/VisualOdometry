**Lead, 2026-12-23:** accepted. Runs after K2's score.

**AMENDMENT 1 to K13c. It rules over the driver's text. No PASS becomes easier.**

**Data.** K2's 387 different objects of used classes, without the 201 MetricScenes people (depth not measured; reported apart). One object a site, first by sha256 of `x4:<obj key>`; in a band, the first of that band. None dropped for its error. Score once, after K2's score.

**Map.** MoGe-2 once on each untouched stored photo, normal setting, true focal given.

**Statistic.** r = ln(K2 height x focal / (mask rows x median map depth in the mask)) - ln(median of true / map depth outside the mask), on pixels with known depth and finite map. Spread = sample sd.

**Bands.** L = ln(median true depth in the mask / median true depth of the photo). Near: L <= -.35. Far: L >= .35. Middle: between. Count sites before any map is made (expected: near 44, middle 76, far 22). Near or middle under 20: not read. Far under 20: far is not judged.

**PASS, all of:**
- spread <= .08 over all sites, in each judged band, and on PanoInfinigen alone (at least 20 sites);
- |median r| <= .05 in each judged band;
- at most 2 objects without a finite map on half their mask.

**KILL:** spread > .12 over all sites or in the middle band. Only near or far > .12: KILL for that band. Each must hold without the site farthest from the median (KILL gets harder). **Else:** between, no support.

**A PASS shows** that MoGe-2's shape suffices at one spot when height, mask and focal are perfect, mostly in families it trained on. It shows nothing about open photos, hands, signs or house fronts, and replaces none of K13 part B, K28, K32.

**A KILL shows** that shape alone spoils one-spot rulers on familiar data. It closes X1.16, X2.7 and every X2.4 class without its own passed S check. If near is killed, X3.6 is parked (no K28). K13, K18, K32 keep their marks. X1.4 and X3.14 stay open: they pool many regions.

**Report only:** MoGe-2's own focal; MetricScenes; robust spread.

## Judge's note

**Decision:** build. It is cheap, no stored number implies the outcome, and a KILL has real consequences.

**Accepted from the attacker:** MoGe-2 must be run again, MetricScenes people are left out, distance bands, PanoInfinigen must pass alone.

**Confirmed by reading:**
- `x1_size.py` saves no maps.
- K2's height is rows x true depth / focal, so height and focal cancel.
- MoGe-2 trained on ARKitScenes, Hypersim and TartanAir V1, but not on PanoInfinigen (`train_overlap.md`).
- The video part of MetricScenes was filtered to .5 to 2 times MoGe-2's own scale (PROTOCOL.md).

**Changed, because the attacker's version had a hole:** bands alone hide steady flattening. If the map flattens depth by 20%, an object at half the median distance is off by .14, yet the spread inside a band is only about .04. That would pass his marks. So the driver's mark over all sites stays, and each band needs |median r| <= .05, the limit K13 already uses.

**Also changed:**
- His "reach" text left the test deciding almost nothing. Now a near KILL parks X3.6 before K28 is paid for, and a full KILL closes untested X2.4 classes, X1.16 and X2.7.
- One bad object cannot cause a KILL. An error of .56 among 22 sites that otherwise spread .06 gives .134.
- The rule on who may cite a PASS is dropped. The line with MoGe-2's own focal is report only.

**Odds, closed form, normal errors, bands treated as independent, median limit left out:** if every band truly spreads .06, a PASS comes up in about 97% of draws; at .07 in 63%; at .08 in 8%. At a true .15 a band is above .12 in 89% (22 sites) to 99% (76 sites), before the one-site rule. The attacker's 38% PASS at pooled spread .082 agrees with my 37%.

**Not verified:** the site counts 44, 76, 22 and 27 and the nearest distance of .73 m. `objects.jsonl` is on ilab1 and the cluster login has expired. The build must recount before any map is made.
