# Rangefinder: distillation-1 step 1 and weak-supervision-1 step 1

**SIMULATION.** No photo metadata was read. The "autofocus reading" is LiDAR truth in a window plus noise. Real tag quality, units, availability and window location are untested. Exposed data only. No intrinsics for distillation-1; true focal for weak-supervision-1. Raw, unaligned.

**Question.** Can one noisy distance per photo (a) stand in for the image's scale error, and (b) teach a correction that transfers across families?

Scenes dev / judge: ETH3D-indoor 3/2, ETH3D-outdoor 3/2, ARKit 10/10, Argoverse 10/10. Method frozen in PLAN.md (central window .15, sensor noise .05, censor at 5 m, gate 3 m). Numbers: judge.json, dev.json.

## distillation-1: KILLED (transfer of the correction)

(a) Label check, judge half, r - e per image (limit |mean| .03, sd .20): passes.

| set | n | mean | sd |
|---|---:|---:|---:|
| ETH3D | 138 | -.003 | .079 |
| ARKit | 400 | -.008 | .099 |

On dev, a reading taken at one random point of the window (full within-window spread) gave ETH3D mean .027, sd .27 (robust sd .07), which fails the sd limit. The pass depends on reading the window median.

(b) Mean |e| over the ensemble, judge half (need >= 8% and interval above 0, both directions):

| correction | ETH3D-fit on ARKit | ARKit-fit on ETH3D |
|---|---|---|
| base abs e | .0920 | .1153 |
| simulated labels | .0882, 4.2% [-39, 33] | .1112, 3.5% [1.2, 5.6] |
| true-label ceiling | .0733, 20.4% [-14, 44] | .1120, 2.8% [1.0, 4.4] |

Per family, simulated labels: ARKit 4.2% [-39, 33]; ETH3D-indoor 2.8% [1.0, 4.2]; ETH3D-outdoor 4.3% [1.5, 7.2].
- Both directions miss 8%. ETH3D->ARKit also has an interval spanning 0 while its ceiling is above 8%.
- ARKit->ETH3D: ceiling below 8%, so by the idea's own rule that direction is uninformative on transfer.
- Dev (not the verdict): 22.3% [-6, 40] and 5.0% [-0.2, 8.6].
- ETH3D-fit uses only 49 images with predicted window depth under 3 m.
- Dev sweep, ETH3D->ARKit: the gain runs from -120% to +32% with window position and size. Upper window -73 to -120%. Noise 0 to .20 at the central window: 24% to 15%. Sensor offset -3% / +3%: 10% / 31%. 20 noise seeds: 11 to 31%.
- Dev sweep, ARKit->ETH3D: 2 to 5% everywhere.

(c) Censoring. The Tobit term is **inert**: selecting on predicted window depth under 3 m left 0 censored readings in either source, so "with" and "without" are identical. ARKit truth stops at 5 m and can never be censored.
- No predicted-depth selection and censored readings dropped (selection on truth): 29.0% [5, 47] and 4.0% [1.2, 6.5]. This is a control, not the frozen method, and is not a pass. Its fitted constant moves by -.015 (ETH3D) and +.010 (ARKit), so it shows no consistent false bias in the fit.
- In the labels alone (dev), dropping readings over 5 m raised ETH3D mean(r - e) from .014 to .029 (outdoor .014 to .072).
- ARKit clipping: applying a truth < 5 m clip to ETH3D moves e by -.001 indoor and +.009 outdoor on judge (+.047 outdoor on dev). The ensemble predicts over 4.5 m on only 0.1% of ARKit judge pixels, so clipping probably explains little of ARKit's positive bias (judge mean e .080). This is inferred, not measured on ARKit.

(d) Argoverse: |e| .0231 unchanged under both fits. The 3 m gate never reaches the median, so this passes by construction.

## weak-supervision-1 step 1: passes, narrowly on ARKit

sd of ln S_A - ln S_true (limit .08 with a perfect distance), judge half, computed once, not logged in judge_log.jsonl.

| reading | ARKit (n 400) | ETH3D-indoor (n 62) |
|---|---:|---:|
| perfect | **.080** (.07956), scene interval [.053, .101] | **.045** [.035, .054], 2 scenes |
| 5% error | .098 | .073 |
| 10% error | .137 | .119 |
| 20% error | .232 | .218 |
| ten coarse steps | .112 | .583 (robust .245) |

- Perfect-reading robust sd is .016 / .019 and mean offset .008 / -.001: most images are fixed well, and a tail drives the sd.
- ARKit is at the limit (.0796 against .08), and its interval includes values over it. Dev: .060 and .033.
- Any 5% distance error puts ARKit over .08, and coarse Canon-like steps do too. The ETH3D step figure is inflated because depths beyond the 5 m top step were clipped into it.
- Context (context.json, post hoc): sd of the true scale error itself on judge is .082 ARKit and .089 ETH3D-indoor. On ARKit a perfect point removes the mean offset but barely narrows the sd.
- A pass of step 1 says only that one point can label an image's scale. It says nothing about tag supply (step 2), tag accuracy (step 3), aperture, or training.

## Caveats
- Few scenes. ETH3D judge has 4, so its bootstrap intervals are not reliable.
- The simulated window is always central. Real AF windows follow subjects.
- Readings are paired with predictions at the same truth pixels, which is favourable.
- Images whose window has under 5 truth samples give no label (dev: 16 of 235 ETH3D, 2 of 400 ARKit). They stay in all |e| scores.
- Ideas tried this round: 51 listed. Treat any pass as a ticket to a registered test.
