# architecture-1 (relief-gauge head), offline part: INCONCLUSIVE, head not tested

**Question.** If MoGe-2's depth is rescaled by f_new/f_own, is there enough room for a trained focal head to meet the idea's thresholds?

**Method.** See PLAN.md (frozen before the judge look), code in test.py. e_new = e_MoGe2,U + ln(f_new/f_own). The head itself needs panorama crops (download not approved) and MoGe-2 inference; neither was done.

**Judge half** (938 images; scenes ETH3D 4, ARKit 10, Argoverse 10; dev has 6/10/10, 1,034 images). Raw metric, no-intrinsics MoGe-2 depth, |median ln(pred/truth)|, scene then dataset then three-dataset mean. No failures or exclusions.

| focal used | |e| 3-set | ETH3D | ARKit | Argo | gain vs own % [95% scene bootstrap] | focal error | dev |e| |
|---|---|---|---|---|---|---|---|
| own (baseline) | .0905 | .1161 | .0690 | .0863 | - | .0769 | .0824 |
| **true (CEILING, not a method)** | .0725 | .1114 | .0633 | .0427 | 19.9 [7.9, 30.3] | 0 | .0699 |
| UniK3D | .0828 | .1252 | .0709 | .0521 | 8.5 [-8.4, 21.5] | .0632 | .1011 |
| UniDepthV2 | .0982 | .1447 | .0715 | .0785 | -8.5 [-23.3, 6.1] | .0622 | .1288 |
| constant offset (other datasets' dev) | .0969 | .1618 | .0728 | .0562 | -7.1 [-18.0, 5.1] | .0749 | .0852 |
| ln f_own + aspect (other datasets' dev) | .2208 | .4366 | .1849 | .0409 | -144 [-182, -114] | .2133 | .2087 |
| MoGe-2 true-focal mode (reference) | .0754 | .1091 | .0589 | .0583 | 16.7 [9.2, 24.5] | - | .0694 |
| four-model ensemble (reference) | .0768 | .1153 | .0920 | .0231 | 15.1 [-5.9, 31.5] | - | .0892 |

Ceiling gain per dataset: ETH3D +4.1 [-12.1, 13.9], ARKit +8.2 [-19.3, 31.0], Argoverse +50.5 [29.6, 65.7]. On dev ETH3D was -3.8 [-47.0, 25.0].
Ceiling against the ensemble: macro +5.6 [-14.0, 22.2]; ETH3D +3.3 [-29.3, 34.5], ARKit +31.2 [18.1, 42.6], Argoverse -85.2 [-163.1, -28.3].

**Verdict: inconclusive.** The ceiling passes the two thresholds it can be tested on (.0725 <= .081 and 19.9% >= 10%; no dataset worse), so the idea is not killed offline. The focal-error and token-head criteria were not testable.

**What this does say**
- The room is thin. To reach .081 a head must get about half of the true-focal gain (.0905 to .0725).
- Most of the ceiling gain is Argoverse. ETH3D and ARKit intervals include zero.
- Even a perfect focal is not clearly better than the ensemble (+5.6%, interval includes zero) and is much worse than it on Argoverse.
- Borrowed focals are not stable: UniK3D is worse than own on dev and better on judge, neither a usable control for a general claim.
- The ln f_own + aspect control extrapolates badly across datasets; beating it would mean little. It is not the panorama-trained control the idea describes.

**Caveats.** Both halves are exposed data used in earlier rounds, and this is one of about 51 ideas. ETH3D judge has 4 scenes. Seven-benchmark numbers in the idea text were not re-run. judge() was called 7 times (1 ceiling, 5 controls/references, 1 ceiling vs ensemble); judge_log.jsonl splits ETH3D into indoor and outdoor, so its macro is over four families and differs from the table. Focal errors were computed once on judge.
