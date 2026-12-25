> **DRAFT, not sent. The owner decides whether, how and to whom to send it.**

**Suggested title (GitHub issue on lpiccinelli-eth/UniK3D):** DIODE Indoor ρA is scored against DIODE's published camera (886.81 / 927.06 px), which seems not to fit the photos

Hello UniK3D authors,

Thank you for releasing UniK3D with its full evaluation code; it made this easy to check. While reading how ρA is computed for DIODE Indoor, we noticed something that may interest you.

- **The released code takes its ground-truth camera from DIODE's published intrinsics.** At commit 29f7862, `DiodeIndoor.CAM_INTRINSIC` holds fx 886.81, fy 927.06 (a 60° × 45° view), and `camera_original.reconstruct(depth)` builds the ground-truth rays from it.
- **That camera appears not to match DIODE's photos.**
  - Fitting the focal on pairs of photos from the same scan that differ by a 20° pan or tilt gives about 1320–1336 px (a view of about 42° × 32°). The fitted turn comes out at 20.0°.
  - DIODE devkit issue #20 reports a similar 42.3° × 32.4°, and MoGe's evaluation data applies that correction (about 1321 px).
- **Under the released code, a model predicting the fitted lens exactly would score ρA ≈ 60.8** on DIODE val indoor, with the makers' validity masks. That is below every ρA in Table 22 (70.2–96.1).

We do not know whether the ranking itself changes, because each published ρA is consistent with a focal guess on either side of 886.81 px. We also assume Table 22 was produced with this released code and camera file. We also did not look at FA, which uses the same ground-truth camera.

A self-contained write-up with file:line references, results and a script that reads `rho()` and the camera directly from a UniK3D checkout is here: [link to be added]. It runs in seconds; the per-image mask check needs DIODE's val split.

If it would help, we would be glad to rerun the DIODE camera numbers with a corrected camera, or to prepare a small pull request (for example, an option to use the measured intrinsics), whichever you prefer. And please tell us if we have misread anything.

Best regards,
[name]
