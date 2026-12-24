# Second agent's check of physics-2: KILLED, confirmed on both halves
Common pack, raw e, no intrinsics unless stated, 95% scene bootstrap. Code: `check.py` (modes dev, sweep, judge; the tester's original check.py is kept unchanged as mode `tester`).

**Reproduction.** A rerun of final_dev.py gives a byte-identical result.json (macro -3.1%, ARKit -6.9%).

**Code review.** Correct: plane normal (a f, b f, c), focal in image widths, horizontal field of view on portrait images, image-centre principal point (within .016 of the true one on the images sampled), id matching, scene then family averaging, error signs. The focal prior and depth slope come from other datasets. No truth reaches the prediction, no images are dropped, and the log had no earlier physics-2 look.

**Problems found; none changes the verdict**
1. The first kill reason (oracle sd .129 to .239) is mostly the tester's estimator: it accepts pairs that barely see the focal, and on ETH3D the prior sd (.043) is already under the .07 gate, so every pair is accepted. With my own plane fitter, closed-form focal, a 5 degree gate and a slope limit of .5, the dev oracle sd is .048 to .053 on ARKit, .027 to .037 indoor, .025 to .031 outdoor, .076 on AV2 (16 images). My gate also caps the possible correction, which lowers sd. Read the oracle rule as borderline on ARKit and passed on ETH3D, not as a wide failure.
2. RESULT.md cites a README early-stop rule. The README has none. I scored the judge half to close that gap.
3. Pair weights w from the idea text were left out. Area weights do not help (sweep below).
4. PLAN.md was written after the dev runs, as the tester says.

**Why it still dies**
- Predicted depth does not carry the information. On ARKit the correlation between the proposed and the needed focal correction is .02 dev and .01 judge (own method).
- It follows the focal it was given. ARKit slope: tester 1.09 dev, .99 judge; own method .82 and .88.
- 192 solver settings on the tester's planes (gate, sigma, area weight, prior sd, acceptance rule): none improves ARKit or macro on dev. The best are settings that change nothing.

| judge half (scenes: ARKit 10, AV2 10, ETH3D 2 + 2) | macro gain % | ARKit gain % | ETH-in | ETH-out |
|---|---|---|---|---|
| tester's nominal method | -2.5 [-3.6, -1.5] | -10.4 [-15.7, -7.0] | +1.7 | -0.7 |
| own method, half step, fixed on dev | -0.1 [-0.7, .4] | -2.4 [-3.7, -1.2] | +0.9 | +0.5 |
| control: TRUE focal on the tester's accepted images | +11.4 [7.4, 15.4] | +8.6 [1.5, 15.8] | +20.2 | +7.3 |

AV2 gets no accepted image on the judge half. The kill rule needs ARKit +4% and a fused focal error 15% lower; on judge ARKit the fused error is .054 against .033 for the ensemble.

**Judge looks:** three, all logged with "check". **Not tested:** rerunning the members with the new focal, and the optional depth shift. The control shows that a correct focal would help, so the missing piece is a focal source that does not come from the models' own depth.
