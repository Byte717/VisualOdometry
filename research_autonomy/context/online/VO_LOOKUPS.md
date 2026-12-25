# Online look-ups for the VO track

25 December 2026. Q-VO-3 and Q-VO-4 only. One reader; the passages marked † were opened a second time. "Read" means seen in the source, "inferred" means our conclusion, [calc] means our arithmetic.

## Q-VO-3. Is the within/between-sequence split of depth scale error published?

1. **Not as a number for any single-image metric model, but the raw picture exists for 8 sequences.** "What the Averages Hide" plots, for 12 metric models including MoGe-2, the mean log scale error of each sequence and its spread over that sequence's frames. It does not divide the variance into the two parts.
2. **By the rule in the question file this is "fewer than 30 places", so VO-0\* narrows; it does not close.** The video-depth papers opened score with one scale (or scale and shift) per sequence, or raw metric, and none shows a split.

**Sources**

| Paper | What it shows | Status |
|---|---|---|
| What the Averages Hide, [2611.20518](https://arxiv.org/abs/2611.20518), Fig. J.3 p. 47, App. J p. 46 † | 8 TUM Freiburg 3 sequences, 514 frames, true intrinsics given. Bars are "dispersion std(ln s*)" over frames. In the 12×8 table of **means**, sequence explains 84 %, model 7 %, interaction 10 % | read |
| The same figure, MoGe-2 only † | Means run from about −1.0 to +0.45. Spread between sequences about 0.58, within about 0.17, so roughly 92 % of the variance is between [calc from values read off the plot]. The sequences vary board texture, structure and distance on purpose, so this share does not carry over to ordinary video | inferred |
| CUT3R, [2501.12387](https://arxiv.org/abs/2501.12387), Table 2 p. 6 | Both forms side by side. AbsRel with one scale per sequence / raw metric: Sintel .421/1.029, Bonn .078/.103, KITTI .118/.122. Multi-frame model; sequence counts not stated | read |
| FlashDepth, [2504.07093](https://arxiv.org/abs/2504.07093), supplement Fig. 5 p. 14 † | Spread of per-frame scale **within** a sequence, averaged over the Waymo test sequences of 200 frames; video models only | read |
| SA4Depth, [2605.28477](https://arxiv.org/abs/2605.28477), Table VIII p. 9 † | Spread of scale **between** KITTI sequences of 110 frames: DepthCrafter .193, Video Depth Anything .083, MonoViT .093, theirs .055 | read |
| Video Depth Anything [2501.12375](https://arxiv.org/abs/2501.12375), DepthCrafter [2409.02095](https://arxiv.org/abs/2409.02095), MonST3R [2410.03825](https://arxiv.org/abs/2410.03825), Align3R [2412.03079](https://arxiv.org/abs/2412.03079), GeometryCrafter [2504.01016](https://arxiv.org/abs/2504.01016), MegaSaM [2412.04463](https://arxiv.org/abs/2412.04463) | One scale, or scale and shift, per sequence. No split. Typical sizes: Sintel 18–23 sequences, ScanNet 100, Bonn 5, KITTI 13 | read; some counts inferred |
| Metric3D v2 [2404.15506](https://arxiv.org/abs/2404.15506), Depth Pro 2 [2611.26603](https://arxiv.org/abs/2611.26603), VeloDepth [2512.10725](https://arxiv.org/abs/2512.10725), MapAnything [2509.13414](https://arxiv.org/abs/2509.13414), FrozenRecon [2308.05733](https://arxiv.org/abs/2308.05733) | Metric, per-frame or multi-view scoring. No split. FrozenRecon does not state its alignment | read |
| MoGe-2, VGGT, Depth Pro, UniDepthV2 | No video-depth table found by text search | read |

Limits: six web searches. Not found: a metric-variant table in the version of Video Depth Anything opened. Seen but not opened: StableDepth (ICCV 2025).

## Q-VO-4. NYU Depth V2 raw access

1. **37 separate zip parts by room type, 407.6 GB in total, no form or click-through; the largest part is 27.05 GB.** There is no official per-scene download. No licence line is on the page; it asks for a citation.
2. **Frames are not synchronised, and no page or file found says which scenes share a home.** A Python version of the official projection exists with the same constants, but it is GPL-3.0 and we did not run it.

**Sources and details**

- **Parts and sizes:** the [NYU page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) lists the parts and says "~428 GB". The sizes here are what the server reported for each file on 25 December 2026; no part was downloaded (read). 1 GB = 10⁹ bytes.
  - 18 groups: basements 1.82; bathrooms 6.23, 5.00, 5.95, 4.78; bedrooms 15.48, 11.72, 12.50, 11.90, 10.61, 11.14, 10.79; bookstore 9.34, 7.66, 7.63; cafe 1.67; dining rooms 18.12, 23.25; furniture stores 9.68; home offices 10.19; kitchens 14.83, 23.41, 21.30; libraries 14.61; living rooms 13.85, 17.55, 23.00, 27.05; misc 7.15, 3.87; office kitchens 2.40; offices 15.12, 8.37; playrooms 5.61; reception rooms 3.35; studies 3.08; study rooms 7.59.
  - Every part is far below the 300 GB cap. The four smallest types together are about 9 GB [calc].
- **Per-scene copies:** a third party's index points to one zip per scene on Google Drive ([nyuv2toolbox](https://github.com/jungerm2/nyuv2toolbox)). It is not NYU's, and its files were not checked (read).
- **Rate and length:** the page says 20 to 30 frames per second, "variable over time", and 407,024 unlabelled frames in 464 scenes (read). That is about 880 frames or 29–44 s per scene on average [calc, if a frame is an RGB and depth pair]. Lengths per scene were not found; the time stamps in the file names would give them.
- **Synchronising:** the official `get_synched_frames.m` keeps every depth frame and takes the RGB frame nearest in time. It sets no limit on the time gap (read in the code), so check the gap yourself.
- **Python projection:** `project_depth_map` in [nyuv2toolbox](https://github.com/jungerm2/nyuv2toolbox) has the official camera constants and the same steps (undistort, mask, project, keep the nearest depth). It undistorts with OpenCV instead of the MATLAB code, so expect small pixel differences (read; not run). The better-known [nyuv2-python-toolbox](https://github.com/GabrielMajeri/nyuv2-python-toolbox) (MIT) only pairs frames and converts raw depth to metres; it has no projection.
- **Depth unit:** raw values become metres by one fixed formula, 351.3 / (1092.5 − raw), for all scenes (read in the code). Any error in that calibration is therefore shared by all scenes (inferred).
- **Homes:** a scene is a room. The page says only that the scenes come from 3 cities (read). See "Q-NYU-scenes" in `ANSWERS.md` for the scene list.
