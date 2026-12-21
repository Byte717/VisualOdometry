# CURRENT STATE - research_reset, session 7 COMPLETE

**Dense metric consensus rejected.** [Session 7 report](architecture_v1/s7/SESSION7_REPORT.md) · [protocol](architecture_v1/s7/PROTOCOL.md) · [state](architecture_v1/s7/STATE.md). MoGe-2 ViT-L, 3 seeds per trained arm, seed-inclusive hierarchical bootstrap, common mask, regime U, raw AbsRel. DMC_W vs retrained CLS scale head: dev −10.7% [−17.7, −3.6], SUN RGB-D −33.2% [−60.1, −12.0]. Weighted vs uniform consensus in-domain: −0.0% [−6.1, 5.7]. S6 fine-tuning gain vs a matched calibration offset: +5.3% [−2.3, 11.0] (not established). Full-objective decoder fine-tuning at LR 2.5e−5 beats calibration: dev +10.1%, SUN +13.1%. That is a baseline, not a contribution. No GPU experiment prepared; the 16 GPU-hour estimate is withdrawn as unmeasured. Retained scratch is 6.2 GB under `DepthModelMax_Research/.scratch/research_reset_s7/`. No active jobs, nothing pushed.

## Session 6 handoff (historical)

**Independent review next.** [Architecture report](architecture_v1/ARCHITECTURE_REPORT.md) · [protocol](architecture_v1/s6/PROTOCOL.md) · [short GPU config](architecture_v1/s6/gpu_short.json). Best local result: MoGe-2 ViT-L 1,728-token ordinary adaptation, common raw U AbsRel .09885 vs .10998 untouched on 128 scene-separated dev images (one seed, exposed families; boundary F1 declined). DA3 concat .10024: only conditional challenger. 288 real frames, 27 fitted runs, all individual records in `architecture_v1/s6/`. Caches removed, verified DA3/Depth Pro weights retained under `DepthModelMax_Research/.scratch/research_reset_s6/weights/`. No active jobs. No GPU work authorized or performed.

## Session 5 handoff (historical)

**B — two credible architectures for a controlled screen.** [Architecture report](architecture_v1/ARCHITECTURE_REPORT.md) · [state](architecture_v1/STATE.md) · [stage matrix](architecture_v1/screen.json). MoGe B/L split fusion and a distribution-guided MoGe decoder ran locally. Neither beat the fixed ensemble on the procedural smoke set. Real dev staging, matched preflight and owner authorization precede GPU work. The optional DA3 branch requires its absent checkpoint and source dependencies. No jobs active.

## Session 4 handoff (historical)

**Decision (FINAL_RECOMMENDATION.md):** NOT yet ready to rent a GPU for training. Stage data on a CPU machine first (~47 GB download, persistent storage), then the 10-20 minute startup check (~$0.5 on an A100) and experiment E1 under an explicit spending cap. Architecture: A. NOT READY (not disproven). Large-scale training: no.

## Done this session
- **Datasets:** ARKitScenes, Taskonomy, Argoverse 2 validated on real files (with Hypersim and TartanAir from session 3: 5 of 6); IRS pending the owner's manual archive (`deploy/validate_irs.sh`). One CLI (`prep/cli.py`, `deploy/prepare_data.sh`) does acquisition, selective download, resumable/checksummed transfer, conversion, splits, weights, integrity checks, provenance and manifests; sample mode run end to end, pilot mode planned (47 GB) but not downloaded (DATASET_READINESS.md).
- **Environment:** pinned Python 3.10 / torch 2.8.0 (cu126, cu128) / dependency lock resolved for Linux x86_64; vendored MoGe + utils3d verified byte-identical to upstream commits; weights checksums match the official repos; setup script, Dockerfile (unbuilt) - none executed on Linux (GPU_READINESS.md).
- **Trainer:** three upstream-faithfulness gaps closed (CUDA flags, construction order, threaded loader), B1x arm added, B0 evaluation precision confound fixed; bit-identical parity with upstream `train_moge12.py` re-verified (`experiments/S4_parity/`).
- **Experiment E1 prepared** (zoom consistency vs B0 / B1 / B1x, 2 seeds, tiers, budget enforcement, evaluation, early stops, resume, gate analysis); CPU smoke runs verified resume, budget stop and futility; startup check passes in CPU quick mode.
- **Deliverables:** GPU_READINESS.md, DEPLOYMENT.md, DATASET_READINESS.md, COMPUTE_BUDGET.md, FINAL_RECOMMENDATION.md, deploy/ package, tests.

## Tests (before scratch deletion)
Shared environment (stub `pipeline`, no h5py/OpenEXR): 77 passed, 4 skipped. Session-4 venv (real `pipeline`, h5py, OpenEXR): 79 passed, 2 skipped (the real-sample tests skip when their samples are absent). The skipped tests are environment-gated, not failing.

## Not done
- No CUDA execution of anything; no Linux execution of the shell scripts; no container build; no pilot-scale download; IRS real-sample validation; unseen-family dev sets (SUN RGB-D, TUM, nuScenes) not staged; no GPU provisioned, nothing pushed.

## Integrity and resources
- Downloads ~0.33 GB of the 2 GB allowance (`manifests/download_ledger_s4.json`); no weights downloaded; peak scratch ~14.5 GB (smoke-run checkpoints), deleted at closeout except the manual IRS drop folder (`manifests/storage_ledger_s4.json`).
- Locked partitions untouched: V6 confirm/final buckets of ARKitScenes visits/videos and Argoverse 2 logs are never listed for fetching; the nine contaminated ETH3D images remain excluded; historical evidence untouched; session-3 evidence not overwritten (parity re-run wrote `experiments/S4_parity/`). Shared Python environment untouched. Credentials not opened.
- Pre-existing uncommitted edit `depthModelMax/v6/mv/tests/test_av2_eth3d.py` untouched.

## Resume
1. Read RULES.md (session 4), this file, FINAL_RECOMMENDATION.md, DEPLOYMENT.md, GPU_READINESS.md.
2. Nothing is running. Next actions need the owner: a CPU staging host (+ volume), the IRS decision, then GPU hardware and a spending cap.
