# VO track: questions for the online lookups chat (for the team lead to route)

From the VO-plan session, 2026-12-25. This final list replaces every Q-VO number used in the drafts and critiques. It is taken from `judge/JUDGE_NOTES.md` §7, which merged `critiques/X_novelty.md` §3 and `critiques/X_compliance.md` §D.

**Route Q-VO-3 and Q-VO-4 first.** Either one alone can close the line or change its data.

For each question the answer should give the source, page or table, and whether the point was read in the paper or inferred.

---

**Q-VO-1. Metric3D's SLAM setup.** Look in the SLAM tables of Metric3D v1 (arXiv 2307.10984) and v2 (arXiv 2404.15506), their appendices and their code. Find:
- the back end and its mode;
- the sequences;
- the metrics;
- how the monocular baseline was scaled: Sim(3) to truth, unaligned, or once from depth;
- whether the global scale error of the depth-fed run is shown.

*Changes the plan:* if a Sim(3)-aligned baseline was beaten, a stage-2 "per-frame depth beats one scalar" result is a replication. Only the floor F and the realised share R stay new.

**Q-VO-2. A deployable control.** Does any depth-fed monocular VO paper report any of these?
- a "scale once from the depth model" control;
- a per-camera-calibrated control;
- unaligned per-segment scale error.

Look in Yin et al. 2017, CNN-SVO, DVSO, D3VO, DF-VO (and its 2021 journal version), Tiwari et al. 2020, XVO, ZeroVO, VGGT-Long, MegaSaM, and the 2024-26 papers that cite Metric3D v2 or UniDepth for scale.

*Changes:* if yes on ≥ 10 sequences, stage 2's TA arm is not new.

**For Q-VO-1 and Q-VO-2, extract one row per paper:** alignment (SE(3), Sim(3), or scale from the first frames), feeding (crop, rectification), whether intrinsics were given, training overlap with the scored sequences, and any ground-truth scale or true camera used at test time without saying so. This lets each paper be read once (from the killed idea VO-P2 in the ideation cycle).

**Q-VO-3. Is the split already published? (FIRST)** Cover the metric models Metric3D v2, UniDepthV2, Depth Pro, MoGe-2, metric Video Depth Anything, MapAnything, CUT3R and VGGT. Is their video depth error reported in any of these forms?
- unaligned;
- per-sequence-scaled;
- as a within/between-sequence variance split.

On which sets, with how many sequences? Look in the video-depth tables of CUT3R, Video Depth Anything, DepthCrafter, MonST3R, Align3R, GeometryCrafter, MegaSaM and FrozenRecon, and in the MoGe-2 paper.

*Changes:* if the split is shown for a MoGe-2-class model on ≥ 30 places, the plan becomes "not at all". If it is shown on fewer, VO-0* narrows to the calibrated baseline and the truth-noise bracket.

**Q-VO-4. NYU Depth V2 raw access. (FIRST)** Find:
- whether it downloads per scene, per scene-type part, or as one archive, and the size of each;
- whether there is any click-through or form;
- scene durations and frame rates;
- how RGB and depth are synchronised;
- whether a Python raw-depth-to-RGB projection exists that matches the official toolbox (`get_synched_frames`, `project_depth_map`);
- how scenes map to homes.

*Changes:* a single 428 GB archive (over the 300 GB per-set cap) or a click-through the owner declines means "not at all". Per-type parts mean the hash pick is made over parts and must span ≥ 4 scene types.

**Q-VO-5. Unaligned KITTI drift.** Find drift on KITTI 00-10 with no scale fit (t_rel %, % per km, or window scale ratio over 100-200 m) for:
- ORB-SLAM3 monocular without loops;
- DSO;
- DROID-SLAM monocular;
- DPVO;
- DPV-SLAM.

Look in DPV-SLAM's KITTI table and supplement, DF-VO and VGGT-Long.

*Changes:* the size of stage 2's T0-to-TA gap. If it is ≥ 2-3% per 100-200 m, that gap is foregone and stage 2 reads only F and R.

**Q-VO-6. Back ends.** Cover DROID-SLAM, DPVO/DPV-SLAM, ORB-SLAM3, MASt3R-SLAM, VGGT(-Long) and evo. For each:
- licence and where the weights are hosted;
- reports of a conda-free build on Ubuntu 24.04 / Python 3.12 / CUDA 12 for sm_86 (A6000/A4500) and sm_89 (RTX 4500 Ada), from repositories, issues and forks.

Also find:
- whether DROID-SLAM has a pure VO mode (no back end, no final global BA);
- whether its RGB-D scale follows the input depth;
- whether DPVO accepts a depth prior as input;
- peak GPU memory on KITTI 00 (24 GB or 48 GB?).

*Changes:* which back end is primary in stage 2, and which node it needs.

**Q-VO-7. KITTI odometry and raw.** Find:
- the form, licence and sizes: odometry colour, calib and poses; raw `image_02` + `oxts` per drive; whether HTTP range reads work;
- the raw drive behind each of 00-10 (00 = 2011_10_03_drive_0027 and 04-10 = 2011_09_30 drives [MEMORY]);
- overlap with the Eigen and MoGe test drives, and with Virtual KITTI 2 clones;
- OXTS accuracy and GPS outages;
- how much of the raw frames Uhrig et al. 2017's annotated depth covers.

*Changes:* the exact owner ask, and which units X18 has already seen (X18 files name 2011_09_30 drives 0016, 0018, 0027 and 2011_10_03 drives 0027, 0047).

**Q-VO-8. Training lists.** Are any of these sets:
- TUM RGB-D, EuRoC, 7-Scenes, ScanNet, NYU raw, MuSHRoom, VOID, Bonn RGB-D, ETH3D SLAM, 4Seasons, NCLT, Map-free

in the training data of any of these models?
- MoGe-2, MetricAnything, FoundationGeo, UniDepthV2, UniK3D, DROID-SLAM, DPVO, MASt3R(-SLAM), VGGT

Look in data tables, appendices and dataset configs.

*Changes:* the pool of fresh and exposed sets. Extends `research_autonomy/code/train_overlap.md`.

**Q-VO-9. Fresh beds.** Find open colour video that has all of these:
- independent metric pose truth;
- per-frame depth;
- no form;
- ≥ 30 places;
- no entry in Q-VO-8's lists.

Check VBR, Brno Urban, UrbanNav, FusionPortable v2, 4Seasons, Boreas, NCLT, Map-free, DDAD val, TUM RGB-D and EuRoC: licence or form, colour or grey, truth source and accuracy, places, km, size.

*Changes:* if none qualifies, every result of this track stays [E] (it can gate or limit, never establish).

**Q-VO-10. TUM RGB-D and ARKitScenes raw.** For TUM RGB-D:
- licence;
- the number of distinct rooms;
- RGB-depth sync;
- whether DIMED's TUM-Ref was drawn from it.

For ARKitScenes raw:
- are the `lowres_wide.traj` poses raw ARKit VIO or refined with the Faro scans?
- is `lowres_depth` raw LiDAR or fused?
- does the licence the owner accepted on 2026-12-20 cover raw video, depth and trajectory files?
- how many bytes per video?
- access terms for 7-Scenes, EuRoC, 4Seasons and Boreas.

*Changes:* stage-2 beds, and whether ARKit truth is independent of ARKit poses.
