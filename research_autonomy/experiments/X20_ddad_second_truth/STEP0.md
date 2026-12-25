# X20, step 0: where DDAD's poses come from, and its licence
2026-12-24, before any data was fetched. Only text pages were read.

- **Pose source: not stated by the makers.** Read: the README of TRI-ML/DDAD, the paper that introduced the set (arXiv 1905.02693), a later paper of the same group (2104.00152), the comments in DGP's `sample.proto` and `image.proto` ("Ego-pose of this datum with respect to the first sample in the scene"), and the makers' answers to DDAD issues 5, 15, 17, 20, 26, 29, 36, 37.
- **The only hint** is a maker's answer in issue 29: it is possible "that the odometry i.e. the `pose` datum is not accurate for some sequences".
- **So we take the worse case: the poses may come from the laser.** Every verdict of X20 carries the label **"registration only"**: it tests the laser's fit to the photo, its timing and its mounting, not its range.
- **Calibration changes between scenes** (issue 20: the vehicle is recalibrated). So a misfit that differs from place to place is possible here.
- **Photos are undistorted** (issue 26, said by a user and first by a maker who wanted to check it).
- **Laser:** Luminar-H2, range precision below 1 cm by the README, several sensors joined into one cloud, not joined over time.
- **Licence:** CC BY-NC-SA 4.0, direct link in the README, no form, no account, no click-through.
- **Size:** 275,266,242,560 bytes; the server allows reading in parts.
- **Our copy** (MoGe's): 1,000 photos, 905 of the 3,950 validation time steps; front camera 217, cameras 05, 06, 09: 290, 261, 232. Full width of 1936 pixels, side photos cut in height.
