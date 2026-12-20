# Focused experiments prepared for cloud execution

| Arm | Change | Initialization | Calibration structure |
|---|---|---|---|
| A | Unmodified pretrained reference | Pinned MoGe-2 ViT-B | No trained correction |
| B | A1 supervision and calibration replication | Same backbone, zero-initialized A1 head | Original A1 |
| C | Observed-camera availability in training 0.8 instead of 0.5 | Same backbone and head initialization | Original A1 |
| D | Equalize occupied metric-depth bins within each image for the supervised log-depth L1 term | Same backbone and head initialization | Original A1 |
| E | Real indoor/outdoor NYU and DIODE supervision using the existing domain-balanced sampler | Same backbone and head initialization | Original A1 |
| F | Geometry-preserving adaptation contingent on real outdoor development evidence | Pending | Disabled |

The B–E recipes use 1,250 optimizer updates, effective batch 16, identical token limits, validation interval 250 and seeds 17, 29 and 41. Log data exposure, draws, worker GPU-hours and batch-one inference p50/p90. C changes observed-camera exposure and the camera input delivered to the adapter, so it estimates the effect of the training policy. D retains the calibration target and weights supervised log-depth error across occupied 0–2, 2–5, 5–15, 15–40 and 40+ meter bands. E changes supervision while keeping architecture, exposure and optimization fixed.

## Gates before publication

1. Acquire real outdoor metric-depth development data from independent drives. Keep a second group-disjoint final cohort inaccessible to selection. A source such as Waymo Perception requires documented calibration, camera/LiDAR projection, licensing and sequence provenance. Use global group IDs across re-encodings so clones stay in one role. [Waymo Perception dataset and SDK](https://github.com/waymo-research/waymo-open-dataset)
2. Freeze the protocol before training. Supply a `datasets` object containing `training`, `development` and `final` arrays. Each row has `source_group`, `rgb_sha256`, `real`, `outdoor` and `metric`. Set `final_opened` and `selection_reads_final` to false. The validator requires at least three independent real outdoor metric groups per development/final cohort as a procedural floor. Set the actual group count using the precision required before collecting final results.
3. Train B–E at matched exposure. Choose a family on the separately reserved real-development drives using raw AbsRel as the primary outcome. Predeclare a scale-aligned non-inferiority margin and a same-card cost constraint. The existing KITTI, GSO, NYU, DIODE, iBims-1, ETH3D, HAMMER and DDAD results are already open.
4. Evaluate the frozen model and comparators on the unopened final drives once. Publish domain results, preregistered aggregate, raw/aligned paired intervals, exclusions and invalid predictions. Protect final labels through a separate evaluation-only account or storage path. Filename and hash validation cannot establish upstream pretrained-data independence.
5. Enable F only if the matched B–E arms reveal a replicated relative-shape limitation that scalar calibration cannot address and a predeclared benefit justifies its compute. Keep the same backbone and a limited fixed exposure. The current evidence supplies no reason to run F now.

Before publication, the essential remaining work is independent real outdoor confirmation, replication across seeds, an equivalence study against UniDepth with a predeclared margin, and runtime reproduction on the rented GPU type. The historical evidence supports a paper on metric scale calibration and its failure modes.
