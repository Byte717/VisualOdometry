**Lead, 2026-12-23:** accepted: not run. X4.1 stays open and untested; its place in the queue is the driver's next decision.

**AMENDMENT 1 (K38), before any K38 code or score. Overrules `X4_ideas.md`, X4.1 points 2 and 3.**

**K38 is not run. Record it as "not valid as a kill test for X4.1". It has no PASS and no KILL.**

**Correction to the text.** "a0 had the same learning rate without them" is wrong. a0 and c0 loaded the same photos and trained on the same sites. c0 only drew two families, MetricScenes and PanoInfinigen, more often: 50% of its samples against 29%. Samples from places that no member lists as training data: about 55% in c0 against 40% in a0. A diet of outsiders only would be 100%, so K38 would see about a quarter of the step that X4.1 proposes.

**What this means for X4.1**
- X4.1 is "untested". Nothing here supports it or speaks against it.
- *Easier for X4.1, named as such:* it loses its KILL (drop below .03). It also loses its cheap test, so the lead sets its place in the queue again.
- Its first test is its prototype: an outsider-only arm against S0, same steps, learning rate and seeds 0 and 1. Mark P2s, unchanged. The recipe gets its own attack and judge before training.
- **Photos allowed from C1's data:** PanoInfinigen, CARLA, and MetricScenes without every id that starts with `amd_` (MegaDepth photos, which three members trained on).
- **Printed beside P2s, never deciding:** the correlation with the ensemble's error for each seed of both arms. Dev rows of the Block B panel only (330 photos, 198 sites, ten families). Ensemble error = `e_ens`. Each family's own mean removed; photos equal within a site, sites within a family, families equal. If the two arms' means differ by less than twice the range over S0's seeds at the same step count, write "within seed noise".
- The gain as a fifth member is printed only beside the gain after both sides get their own constant.

**a0 and c0 stay set aside.** Do not score them on any benchmark or dev photo. The permission in D30 (7) is not used.

## Judge's note

**Do not build.**

**Checked myself**
- The configs of a0 and c0 have the same data key and learning rate. Only `new` differs (0 against .5).
- Outsider share, from the 203 MetricScenes photo places in K23's list: 40% against 55%, so 25% of the full step. The attacker is right.
- By formula, the KILL at .03 hits a proportional full-diet drop of .10 in 53 to 67% of cases, whatever the seed noise.
- The driver's table (0% at .05, 50% at .10) needs a seed noise of about .02 or less in the drop. At .045 to .075, the correlation mark alone passes 1 to 9% with no effect, before the "or" adds more.

**Not checked:** the 11 to 12% power and the false PASS rates of the "or" clause. My ruling does not rest on them. The cluster login lapsed at 12:12, so I used formulas, configs and counts instead of simulations.

**Rejected:** the printed version of K38. It needs copied files, new code and a review, reads the dev half with two set-aside runs, and no result could change a decision. The noise rule moves to X4.1's prototype, where S0's seeds give it for free. The best-step problem (1,020 against 1,700) falls away with the test.

**Disclosure (all three tests):** I read no C1 score. A git commit subject showed me that C1's verdict is FAIL on the families mark. I wrote the boxes after that.
