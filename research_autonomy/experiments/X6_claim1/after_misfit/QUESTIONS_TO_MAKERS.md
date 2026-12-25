# Two questions to the makers of the data (drafts, NOT sent)
For the owner to send in their own name, or not. An issue on GitHub is public; an e-mail is not. Numbers: `fault_hunt/`, hand-read pairs, redrawn with the lead's program. Everything above the first line `---` stays out when sending.

---
## 1. MAN TruckScenes (github.com/TUMFTM/truckscenes-devkit, new issue)
**Title: What moment does a camera `timestamp` stand for? Still objects are off by a different time in different scenes**

Hello, and thank you for this data set. We project laser points into the front cameras (v1.2). Each point is moved with its own time stamp and the interpolated `ego_pose` to the camera's `timestamp`, so the gap between the two file stamps (issue 27) is already taken out. Points and photo then agree in one scene, but not in two others. There, still objects fit only if the photo was taken **later** than its stamp:

| Scene (key-frame sample) | Speed, turning | Delay that fits, left and right front camera |
|---|---|---|
| scene-23160c4bff134cdd86b96ee822b4aca9-4 (b75ff77d487648ce9def337b14df9898) | 9.1 m/s, straight | about 0 ms in both |
| scene-30b0fa9fa9ec4284961734504bd5ca1e-1 (749add466c0d4cd99eb635d6fde80690) | 16.0 m/s, -2.9 deg/s | about 21 and 20 ms |
| scene-0044384af3d8494e913fb8b14915239e-11 (5625ca697ecf4bd7ab2322e546e66e44) | 2.1 m/s, 6.2 deg/s | about 30 ms in both (rough: 25 to 45) |

Examples to reproduce it (point in the frame of the side laser, in m; image column in the published 1980 x 943 photo):

| Scene, camera | Object | Laser point (x, y, z) | Seen at | Projected at the stamp | Projected with the delay above |
|---|---|---|---|---|---|
| 30b0fa9f, RIGHT_FRONT | post, 5 m ahead | 5.69, 0.85, -1.58 | 1290 | 1270 | 1295 |
| 30b0fa9f, RIGHT_FRONT | post with white top, 9 m | 8.63, 3.19, -1.71 | 1125 | 1117 | 1125 |
| 30b0fa9f, RIGHT_FRONT | left leg of a mast, 15 m | 7.63, 16.52, -0.72 | 561 | 570 | 562 |
| 0044384a, RIGHT_FRONT | trunk, left side, 4 m | 4.41, 1.44, -0.95 | 1156 | 1145 | 1154 |
| 23160c4b, RIGHT_FRONT | red and white post, 27 m | 25.91, 10.22, -0.85 | 1101 | 1102 | 1102 |

A fixed error of the calibration does not explain this: the offsets go to both sides and grow with speed and nearness.

1. Does the camera `timestamp` mean the planned trigger, or the start, middle or end of the exposure?
2. Were there recordings in which the cameras did not follow the laser trigger? If so, is there a list, or a log of the true exposure times?
3. How long does the camera take to read out one image, from the first row to the last?

Thank you very much.

---
## 2. Wanderland (github.com/ai4ce/wanderland, new issue)
**Title: Camera positions about 6 cm off against `raw_pcd.ply` in a v1 scene: is the step from laser to motion sensor missing?**

Hello, and thank you for releasing Wanderland. In the v1 scene `1-9ZBpkKoZwtjTHtv76NwaWM8uQwhi3RD` (revision 2ef8b26) far points of `raw_pcd.ply` fall in the right place in the photos, near ones do not. `transforms.json` and `sparse/0/images.bin` hold the same poses. Examples in your straightened 800 x 800 photos (focal length 400, centre 400):

| Photo | Object | Cloud point (x, y, z), m | Seen at | Projected |
|---|---|---|---|---|
| left_1754966861472662000 (at rest) | tank block, front top corner, 2.5 m | 2.186, 0.174, -1.355 | 440, 418 | 446, 411 |
| the same | tank block, far top corner, 2.8 m | 2.525, 0.175, -1.352 | 417, 417 | 419, 409 |
| left_1754966904970003000 | centre of the round flow-meter display, 0.4 m | -0.295, -0.760, -10.205 | 375, 266 | 404, 210 |

- One shift fixed to the scanner removes most of it: the left lens seems to sit about 25 mm further right, 46 to 60 mm higher and 17 to 20 mm further back (camera axes) than its pose says.
- Matched image points and the poses alone, **without the cloud**, ask for nearly the same shift (25 +- 3, 46 +- 11 and 17 +- 3 mm; 85,779 matches in 185 left photos).
- It is close to the 51 mm between the laser's origin and its motion sensor in the Livox Mid-360 manual (x 11.0, y 23.29, z -44.12 mm). About 8 to 19 mm remain.
- The poses also seem to be about 10 ms early for the middle of the photo, and the photo to be read out over about 29 ms.

1. Do the camera poses start from the laser's origin or from the motion sensor, and from which one does the cloud start? Could the step between the two be missing in the export?
2. Does this concern all v1 scenes and all scanners, or only some? Was it among the known issues you mentioned in spring 2026?
3. Could you publish the camera-to-laser and laser-to-motion-sensor tables per scanner, and say which moment of the exposure a photo's time stamp stands for?
4. Do the v2 scenes use the same export?

Thank you very much.
