**Not used: C1 failed on 2026-12-23.**

# C2 virtual views: state of the code when C2 was called off (2026-12-23, 12:10 EST)
No full view set was made and no C2 model was trained. The code passes its self test and is kept for other tests.
Files: `code/c2_views.py` (version `fa74d0a9100c`), `code/c2_train.patch`, `code/c2_make.sh`, `code/c2_run.sh`; logs in `results/r4_C2/`.

## What the views are
From each training frame, up to 8 pinhole pictures are cut as if the camera had been turned and zoomed (rules: `PROTOCOL.md`, Amendment 4). Rotation only, always inside the photo, no pixel enlarged. The depth is turned with the camera, and frozen MoGe-2's error is computed again on each view. In training, half of the samples of a frame that has views would be views.

## What was fixed
| # | Fault | Now |
|---|---|---|
| 1 | Pictures too soft | Sampled once with Lanczos. The finer grid is used only where the view has 1.2 or more photo pixels per pixel (0 to 2% of views per family) |
| 2 | Saved at up to 700 px, then enlarged by up to 1.24 | Saved at up to 868 px and never below the network input. Planned views enlarged from photo to network input: **0 of 98,856** |
| 3 | Views could be missing without notice | The trainer stops if `virt` and `vdirs` are not given together, if no view was loaded, or if views come from several code versions |
| 4 | Cache of frozen values blind to picture changes | Its name depends on the view code version, which every row carries. The cache name of the native views is unchanged, so C1's file is reused. New folder `c2v2`; a finished folder is refused |
| 5 | Wrong wording on the view angle | Docstring corrected. Angles are only proposed log-uniformly; the kept ones are thinned at both ends |
| 6 | ARKitScenes, Argoverse 2 untested | Sources copied to ilab1 `train/src/{ark,av2}` (1,798 and 2,361 frames, 4.2 GB each, checksums equal on both nodes). Both pass the self test |

**Fine detail kept**, against the unturned photo (median over 96 views of 12 frames per family; 1 = nothing lost). "At network input" compares with a plain crop of the same size and centre.

| Family | As rendered: before | now | At network input: before | now | Same, inputs over 700 px: before | now |
|---|---:|---:|---:|---:|---:|---:|
| ARKitScenes | .82 | .99 | .87 | 1.00 | .75 | 1.00 |
| Argoverse 2 | .76 | .97 | .84 | .99 | none | none |
| Hypersim | .74 | .96 | .82 | .99 | .81 | .99 |
| MetricScenes photo | .80 | .99 | .84 | 1.00 | .72 | 1.00 |
| PanoInfinigen | .85 | .99 | .89 | 1.00 | none | none |
| CARLA | .80 | .98 | none | none | .70 | .99 |

TartanAir was not measured. Plain cubic keeps .93 to .98 as rendered, a little less than Lanczos.

## Numbers per family (all frames, cameras only)
Zoom = focal length at network input over that of the full photo. Angles are horizontal; percentiles are 10 / 50 / 90.

| Family | Usable frames | With views | Views | Photo angle | View angle | Zoom | Views with zoom > 1.1 | > 1.25 |
|---|---:|---:|---:|---|---|---|---:|---:|
| ARKitScenes | 1,798 | 1,798 | 14,384 | 48 / 62 / 62 | 29 / 41 / 56 | 1.24 / 1.56 / 1.76 | 99% | 90% |
| Argoverse 2 | 2,346 | 2,346 | 18,768 | 47 / 47 / 47 | 29 / 38 / 45 | 1.23 / 1.54 / 1.77 | 99% | 88% |
| Hypersim | 1,040 | 1,040 | 8,320 | 60 / 60 / 60 | 27 / 42 / 56 | 1.26 / 1.57 / 1.76 | 99% | 91% |
| MetricScenes photo | 1,984 | 1,936 | 15,488 | 19 / 41 / 61 | 13 / 30 / 48 | 1.18 / 1.42 / 1.69 | 97% | 82% |
| PanoInfinigen | 3,057 | 3,057 | 24,456 | 41 / 66 / 93 | 34 / 57 / 83 | 1.09 / 1.18 / 1.31 | 87% | 26% |
| CARLA | 1,985 | 1,985 | 15,880 | 46 / 70 / 94 | 42 / 65 / 89 | 1.04 / 1.10 / 1.15 | 50% | 0% |
| TartanAir | 1,972 | 195 | 1,560 | 78 / 85 / 89 | 71 / 79 / 85 | 1.04 / 1.10 / 1.19 | 53% | 1% |
| MetricScenes video | 5,216 | 0 | 0 | | | | | |

**Dropped by the training filter.** Only the Argoverse 2 line is from the fixed code. The others are the first version's GPU pilot (same cameras, softer pictures).

| Family | Views tried | Dropped | Unusable |
|---|---:|---:|---:|
| Argoverse 2 (100 frames, 2 views each, CPU) | 200 | 1.0% | 0 |
| ARKitScenes | none scored | not measured | not measured |
| Hypersim / CARLA / TartanAir | 800 each | 0.2% / 0.5% / 1.9% | 0 |
| PanoInfinigen | 800 | 4.4% | 0 |
| MetricScenes photo | 808 | 5.2%; 28% (17 of 60) for views under 10 degrees, from few frames | 0 |

**Argoverse 2's sparse depth is enough.** Depth is known on 2.0% of a view's pixels (median; lowest .8%, highest 3.9%). In the self test 99.0% of the lidar returns inside a view are found again there, with a 99th percentile depth difference of .008%.

**Pictures looked at:** 10 Argoverse 2 and 5 ARKitScenes frames with two views each. Outlines, pictures and depth agree.

## Known limits
- **The arm would partly teach a zoom correction.** Frozen MoGe-2 calls scenes nearer when the view is narrower. Change of its log error per unit of log zoom: Argoverse 2 -.41, PanoInfinigen -.32, CARLA -.31, TartanAir -.26, MetricScenes photo -.09, Hypersim -.04 (the last five from the first version). On Argoverse 2 the mean abs(e) is .076 on full photos and .242 on views. Plain centre crops, which do not use this code, show the same there (-.42), so it is the model and not the re-projection.
- 41% of training samples would be views, not 50%: 36% with zoom above 1.1 and 25% above 1.25. TartanAir and MetricScenes video add almost none; CARLA's hardly narrow.
- The arm changes more than the angle. Its mix of input shapes differs (420 x 560 falls from 28% to 21% of samples, 560 x 420 from 22% to 16%), and it has no mild crops, which are 20% of C1's samples.
- Full photos are still saved at up to 700 px, so in the wide shapes they are softer than the views.

## Open
- **Pilots stopped when C1 failed.** ARKitScenes stopped at 57 of 200 views and its errors were not saved. The other five families were not run again with the fixed code.
- **The fixed code has not run on a GPU.** The views ran on the CPU. The patched trainer ran start to finish on the CPU with a two-layer stand-in for the network, real index files and C1's real cache. The version before these fixes trained 20 steps on a GPU.
- There is no scoring code for C2 against the native arm.

## Commands, if the views are ever wanted
Do not run them for C2: it is closed. Slurm accepted both job forms with `--test-only`; nothing was submitted. Estimated cost: 3 GPU hours and about 8 GB for the 98,856 views, then under 4 hours per seed.
```sh
# on ilab1; the code is already in $VO/code/ra (train_c2.py = train_c1.py + c2_train.patch)
export VO=/common/users/$USER/vo; cd $VO/code/ra
J=$(for i in 0 1 2 3 4 5; do sbatch --parsable -w ilab1 -J c2v$i gpu.sbatch ./c2_make.sh $i/6; done | cut -d';' -f1 | paste -sd:)
for s in 0 1 2; do sbatch -w ilab1 --mem=40G -t 08:00:00 -d afterok:$J -J c2_s$s gpu.sbatch ./c2_run.sh c2_s$s seed=$s; done
# check the views (CPU)
V=/freespace/local/$USER/train/c2v2; python c2_views.py report $V/ark,$V/av2,$V/ca,$V/hs,$V/pi,$V/ta,$V/ms1
```
Self test (CPU, about 5 minutes): `python c2_views.py selftest /freespace/local/$USER/train`. Pilot views, picture sheets and camera lists stay on ilab1 in `/freespace/local/$USER/train/c2v2_pilot`; the helper scripts are in `$VO/c2prep`. Before using them, change the last folder in `$VO/c2prep/env.sh` from `c2prep/code` (removed) to `code/ra`; the iLab login closed before this could be done.
