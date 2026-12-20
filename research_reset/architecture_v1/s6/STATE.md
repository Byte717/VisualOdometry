# S6 · baseline 6fde97c

Closed. Measurements, decision, reproduction path and GPU controls in `../ARCHITECTURE_REPORT.md`. No job running. All disposable scratch verified removed; two approved weights and inventory ledgers retained. Independent review is next, not training.

GPU configs generated and CPU tests passed, including staged real ViT-L + DA3 pretrained forward, exact initialization and checkpointed backward in the proposed freeze regime. `start.seed` in historical logs is setup seed 61; arm/step seed and actual argv govern replay, now called `setup_seed`. No CUDA executed. Next: verify cleanup and finalize report.

S6e e8ec994 exit 0: 800 updates on L1728, all 1,856 score rows verified. Common U raw AbsRel L pretrained .10998 → ordinary .09885, DA concat .10024, capacity .10093, plain bins .09985, transport .09990. Primary choice ordinary adaptation at high resolution. Only conditional challenger DA3 concat, marginal contribution over capacity, worse than ordinary; no claim of architectural improvement. Final configs in gpu.json. No further fitting.

S6d e8ec994 exit 0, 1,600 more updates, 1,285.56 s; 5,120 paired rows verified. Common U raw AbsRel seed 73: ordinary .13906, high .12521, DA concat .13749 vs capacity concat .13676, bins .13774 vs transport .13791. Density benefit stable; no advantage attributable to second tower. S6e proceeding as frozen: separate L_high and da3_high cache invocations then five transfer arms, no extra downloads.

S6c complete, 21aae1b exit 0 for each invocation, 1,920 updates. 128 dev, common U raw AbsRel: FT .14029 vs high FT .12627, best augmented .13878 DA concat, interpolation attention .13903; untouched L high .10998. All live checks passed. 3,200 scored rows verified. Peak sampled MPS 7.17 GB; swap down. No claim of learned gain.

S6d follow-up, fixed **before** second seed: seed 73, same groups, all 160 updates with changed scene order and adapter init. Repeat ft, high_ft, capacity, B_tiles, L_attention, DA_concat, DA_attention, bins, transport and add same-parameter `capacity_concat` (interpolated B). 40 min cap. S6e transfer challenge (post hoc, same dev, not independent evidence): keep best untouched L1728 as primary, fit ordinary L, DA3 concat (best B raw), interpolation concat, ordered transport and plain bins on L1728 with seed 73. Same loss, no tuning, 20 min/cache job, 40 min training. Explicitly test whether the low-grid gain survives stronger pretraining and resolution. Stop there. Use separate matched tables to retain S6c unchanged.

S6b exit 0, `ea89569`, 887.29 s, RSS peak 4.53 GB, no swap growth, all six cache stages completed. S6c start `21aae1b` (only documentation/logs pending): run ft separately as control then remaining 11 arms; fixed seed 61, 160 updates per arm, no retuning.

S6c before launch: in addition to frozen protocol, hash endpoint trainable tensors, reattach each frozen tower and compare recomputed vs cached point/scale/mask outputs at identical output size on first panel image. Check native RGB-only `infer` separately. No fitted checkpoints kept. S6b feature pass is independent of this audit.

Independent check `411b2f4`: AV2 all 144 labels reproduced, zero finite-mask changes, max z discrepancy 9.54e−7 m. No resampling. Add GPU option to exclude all current learn/dev groups from future development frame selection and to budget a higher-resolution ordinary arm.

S6b prepared 288 unique original RGB hashes. S4 AV2 projection issued BLAS RuntimeWarnings during preparation; verify every cached sparse label with independent solve/einsum arithmetic before training. Split and synthetic scoring tests passed. `score.py` precommitted to equal scenes, paired intervals, fixed curves. Per-image metrics and irregularities will be retained, cache files removed.

Fetch 99a9c6b exit 0; 583,598,871 B reserved including first attempt, 288 frames in 72 disjoint groups; 80+80 train, 64+64 dev, 32 intermediate panel. S6b cache next: `python -m research_reset.architecture_v1.s6.cache prepare B L vitb vitl da3 pro`, bounded by PROTOCOL.md. S6c: 12 matched arms, 160 updates each, 40 min cap per invocation.

S6a 3d215de exit 0: both strict external towers and RGB-only inference passed; `smoke.txt`. S6 data fetch first attempt terminated after 48,777,708 reserved bytes: S4 RangeFile cached a truncated nonterminal block, causing subsequent reads to loop without advancing. Fix rounds up block boundaries; retry uses completed files and same frozen groups and cumulative meter.

Before acquisition: choose DA3-Metric-Large (1,336,734,448 B) for single-frame sharp canonical supervision and four aligned 1024-channel taps, no focal input; DA3-Large (1,643,843,860 B) invests in cross-view attention and a 2048-channel dual readout. No measured superiority assumed. Apple's original Depth Pro (1,904,446,787 B) fits; MetricAnything (1,304,997,680 B) is absent and cannot fit as a third. Source/metadata and dependencies isolated. Owner accepted ARKitScenes and AV2 terms in S4. Only fresh unlocked training-family groups usable, no unseen-family claim. 32 GiB arm64, MPS torch 2.8, 605 GiB disk free, 3433 MiB swap used initially. Scratch under `DepthModelMax_Research/.scratch/research_reset_s6`.

Both weights verified for size and SHA recorded. Before sample fetch: `groups.json` fixes 20 learning and 16 evaluation groups per family (ARKit visits and AV2 logs); train source folds only. Exclude V6 locked, S4 held, S4 samples and conservative V6 acquisition prefixes; S4 dev only for evaluation. Up to four frames per group. No confirmation or test. Persist source identifiers and hash records, remove disposable raw/feature caches after validation. One heavy job at a time.
