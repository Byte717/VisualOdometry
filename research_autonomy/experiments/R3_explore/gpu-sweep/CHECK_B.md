# Second check: shared-bias-3, error-model-5, test-time-3 (2026-12-23)
**All three stay killed.** Own code (`check_b.py`, `check_b_result.json`). Judge half: 190 images, 24 scenes, 95% scene-bootstrap intervals.

**Reproduction.** Spreads, moves, correlations and the shared-bias-3 gains match `result.json` exactly. Fitted gains differ by up to 1.3 points because my grids are finer. No image or value is missing, and base errors equal the earlier saved records.

| Idea | Rerun | Upper bound, tuned on the judge scenes | Bar |
|---|---|---|---|
| shared-bias-3, ensemble | -23.5% [-29.9, -18.0] | best of all 255 subsets of looks: -0.3% [-1.2, 0.7] | 3% |
| error-model-5, MoGe-2 | -0.7% [-6.7, 5.6] | one k: 4.8% [0.4, 9.3] | 5% in both |
| error-model-5, MetricAnything | -8.8% [-12.9, -5.1] | one k: 0.6% [-1.7, 3.0] | |
| test-time-3, MoGe-2 | -4.9% [-7.6, -2.1] | offset and b per family: 17.3% [6.5, 27.9] | 5% in both |
| test-time-3, UniDepthV2 | -6.4% [-9.4, -2.5] | offset and b per family: 0.8% [-3.3, 3.6] | |

**shared-bias-3: averaging is a robust kill; one clause of the rule is fragile**
- Averaging also fails without ETH3D: -25.3% [-42.1, -11.3].
- The clause "no family mean moves .03 toward zero" depends on 2 to 5 outdoor scenes. The ensemble's largest move is .017 on judge, .053 on dev and .035 [-.025, .066] on all scenes. Taking ETH3D as one family gives .025 on all scenes.
- `RESULT.md` gives only the ensemble's .017. Four single models pass .03 on judge. UniDepthV2 alone escapes the written rule (spread .052, move .044 on two scenes), but averaging makes it 31% worse.
- MoGe-2, the model named in the idea, falls to the first clause: spread .025 [.024, .026], limit .03. It has one solid effect: JPEG 30 moves Argoverse .063 [.051, .074] toward zero.

**error-model-5: robust kill, ETH3D cannot change it.** Two of three families must be at or below -.20. ARKit and Argoverse both fail.

| Correlation of drift with error | ARKit | Argoverse | ETH3D |
|---|---|---|---|
| MoGe-2, scene means, judge | -.10 [-.78, .58] | .34 [-.32, .83] | -.66 [-1, 1], four points |
| same, all scenes | .34 [-.20, .65] | .49 [.08, .81] | -.01 [-.69, .67] |
| average within scene, judge | .04 [-.14, .24] | .37 [.14, .58] | .04 [-.38, .49] |
| MetricAnything, scene means, judge | .04 [-.46, .70] | .50 [-.06, .94] | -.39 [-1, 1], four points |
| same, all scenes | .20 [-.33, .54] | .59 [.26, .84] | .19 [-.53, .74] |
| average within scene, judge | .02 [-.24, .29] | .39 [-.07, .77] | -.05 [-.37, .33] |

- MoGe-2's best k is negative, the opposite of the idea. With the idea's sign its best gain is 0.
- MoGe-2's gain does depend on ETH3D: without it, 11.9% [3.2, 21.2], still with negative k. MetricAnything is then -23.1%.
- A separate k per family reaches 13.1% and 7.2%, with signs that differ between families.
- 600 tokens is below MoGe-2's default range (1,200 to 3,600). Using 1,200 to 2,400 also fails: -8.5% and -2.3%.

**test-time-3: robust kill, decided by ARKit and not ETH3D**
- V against error on ARKit, limit .32: MoGe-2 -.12 [-.40, .17] on judge, .07 [-.09, .19] on all 20 rooms; UniDepthV2 .06 [-.05, .25] and .17 [.06, .28].
- MoGe-2 on ETH3D: -.58 [-.78, -.22] on four scenes, -.34 [-.58, .00] on ten. Average within scene: -.50, then -.13 [-.41, .13].
- MoGe-2's 17.3% comes from two outdoor scenes (outdoor 34.8%, ARKit 0.0%). On all scenes it is 5.3% [-3.6, 13.1].

**Judge looks.** 33 through `lib.judge`, marked "check". Correlations, spreads, parameter searches, all-scene numbers and a look at sample images used judge scenes outside `lib.judge`.

**Limits**
- `relief` and `relief_2` show the same corridor, so ETH3D judge has three places, not four. Some of their images are stored sideways, so "top" is not up. The ARKit samples I viewed are upright.
- Not checked: the GPU runs, the pixelwise ensemble under each look (maps not saved), full-resolution originals, patch dropping, and the training version of shared-bias-3.
