# SESSION 2 STATE (update after every step; read SESSION2_RULES.md + PREREGISTRATION.md first)
Env: `source /Users/Shared/Code/Globals/globalEnv/bin/activate`; scripts in session2/src (REPO=parents[5]); library additions: depthModelMax/v6/{s2cohort,robust}.py (uncommitted -> commit before closeout).
## Done
- V6S2-01 audit (session2/experiments/V6S2-01_audit/*.json): seedmean = ensemble of per-seed log-scale corrections; fit/val = 1129/216 views (report said 1,174); features GT-independent (bit-identical under GT/K perturbation); wrapper parity 2e-8.
- V6S2-02 data: ARKitScenes 783 views/261 visits (train 432, dev 237, confirm 114 NOT cached), 2.69 GB; verified FARO vs LiDAR (ratio 1.016, slope 0.03 -> planar z). TUM streaming (b06) in progress/finished: see logs/b06_fetch_tum.log. DIML blocked, ScanNet++/Waymo/nuScenes owner action, Boreas/DurLAR deferred (manifests/DATA_COST_BENEFIT.md). SUN extension dropped: SUN realsense/xtion have only ~28/6 proxy groups in the whole dataset.
- PREREGISTRATION.md written before any new-domain evaluation.
## SESSION 2 COMPLETE (see ../CURRENT_STATE.md)
## Historical running notes
- s2_02_cache.py ARKit train,dev for A.vitb, A.vitl, foundationgeo (log: logs/s2_02_cache_arkit.log) -> then TUM caches (datasets=tum, buckets=train,dev,confirm? NO: confirm only at the end).
- Then: s2_03_zeroshot.py (arkit, then +tum) -> V6S2-04 ablations -> 05 robust training -> 06 scaling -> 07 LOFO/LODO -> 08 ensemble -> 09 full-map -> 10 confirm once -> report.
