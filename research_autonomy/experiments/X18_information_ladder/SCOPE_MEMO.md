# X18 scope memo: should the true focal, labels per deployment, or a metric sensor enter the goal?

**Feedings: numbers on whole photos [P_whole], verdicts on both feedings (whole and benchmark-cut photos). Every set was seen before [E]: scope input, not a method claim.** Rules fixed and reviewed before any score (RULES.md, 3e80172). Each run was scored once and recounted blind. Details: RESULT.md.

## The two verdicts
- **(c) Metric sensor, Test A: KILL, decisive, on both feedings (protocol-robust).** On KITTI, an anchor from 3 frames of the same drive, taken from the laser truth itself, buys **at most +.0040 ln [E, P_whole]** beyond a constant fitted on the other drives of the same car. For MoGe-2, even a perfect per-drive offset buys only **+.0061 [.0029, .0100] ln [E, P_whole]**, at KITTI's truth doubt. Beyond a constant from other sets, the same anchor buys MoGe-2 **+61.5% [52.3, 69.1] [E, P_whole]**. That part is a per-camera calibration: on whole photos MoGe-2 with the true camera is too near on KITTI, and any same-car source removes it. The drive-level part adds nothing measurable. A real VO/IMU/GPS anchor is noisier.
- **(b) Labels, Test B: not shown, on both feedings (by the brief's own marks a KILL on both).** Five labelled photos from other places of the same set, on top of the true camera (MoGe-2): **−2.7% [−10.1, +3.2] [E, P_whole]** over the true camera alone. Over the camera with a sensor-free constant: **+2.2% [−4.1, +7.4] [E, P_whole]**. With KITTI left out: **−7.7% [−17.3, −0.3] [E, P_whole]**. KITTI on whole photos is the only set where they help. The verdict stays "not shown" because the estimator fixed in advance failed its positive control on both feedings. It shrinks too hard, and on skewed sets (HAMMER, DIODE) the labels' mean cannot reach the median the control is centred on.

## The rest of the ladder (description)
- **(a) True focal:** beyond camera unknown + the frozen constant it buys **+19.5% [13.1, 26.5] [E, P_whole]** for MoGe-2. The pooled own lens, K53, buys **7.0% [2.3, 11.5] [E, P_cut]** (cited).

## Recommendation to the team lead (mapping fixed in RULES §12 before the run)
- **(a) True focal:** the calibrated track the mission already allows stays separate. It is worth a scope decision only as that separate track. No change to the RGB-only goal.
- **(b) A few labelled photos per deployment:** do not widen the goal on this evidence. Labels help where a camera carries one offset (KITTI whole) and not elsewhere. What would decide it: a pre-registered label estimator that passes its positive control, scored on deployments not seen before.
- **(c) Metric sensor (VO, IMU, GPS):** do not widen the goal for a drive-level metric correction of a monocular model. The useful part is a one-off per-camera calibration: a same-car constant gives it as well, five labels give part of it on KITTI. A per-frame metric source, i.e. VO or SLAM triangulating depth at the frame itself, is not bounded by this test and would be a different project (AGENTS.md §2 scope).

## Data-access blockers (for any follow-up)
- KITTI raw plus OXTS (real GPS/IMU) needs a registration form that only the owner can fill.
- Argoverse 2 is in the training data of all four ensemble members.
- DDAD has no drive structure in the stored file, and MetricAnything trained on DDAD.
- MAN TruckScenes and Wanderland stay closed to depth models (D131).

## Limits
Anchors and labels come from the scoring truth: optimistic about noise, pessimistic about timing. (c) rests on one car and mostly one day; smaller drive-to-drive spreads than the power curve in RESULT.md shows would go unseen. On P_cut, "camera unknown" photos were cut with the true camera.
