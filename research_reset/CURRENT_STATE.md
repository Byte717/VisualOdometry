# CURRENT STATE - research_reset, session 3 COMPLETE (2026-12-19)

**Decision (FINAL_RECOMMENDATION.md):** architectural modifications **A. NOT READY** (not disproven; see its section 4); training pipeline **correct on CPU/MPS for real Hypersim + TartanAir data, identical to upstream; CUDA unvalidated**; real data **2 of 6 datasets validated**; zoom-consistency pilot **not authorised, budget revised**; large-scale training **no**.

## Done this session
- **Isolated environment** (scratch venv, shared env untouched and verified): accelerate 1.10.1, MoGe `pipeline` 1.0.0 (real threaded loader), h5py 3.14.0, OpenEXR 3.5.2 (import only), pyarrow 21.0.0 (shared, import only).
- **Real data** (Hypersim, TartanAir; 41.9 MB network, openly licensed): all adapter checks + figures (DATASET_READINESS.md; `experiments/S3_real_data/`).
- **Upstream-vs-port parity on real data: bit-identical** (`experiments/S3_parity/`). Inference parity, loading, freezing, accumulation, EMA, resume, zoom hook, sanity learning (`experiments/S3_engineering/`).
- **Three pipeline defects fixed with regression tests** (RNG alignment, non-CPU resume, MPS multinomial segfault -> CPU loss). Tests: 62 pass + 1 skip (shared env) and 63 pass (venv) before cleanup; after scratch deletion 61 pass + 2 skip in the shared env (the real-sample tests skip when the samples are absent).
- **Costs**: exact FLOPs, MacBook profile, loader rate, scenario model; E-test does not fit 30 GPU-h except on an A100 (optimistic) (COMPUTE_BUDGET.md).
- **Independence audit** (INDEPENDENCE_AUDIT.md); **GPU launcher + monitor** for Stage 0-1 (`scripts/s3_gpu_stage0.sh`, dry-run verified on the Mac).

## Not done (authorisation boundaries)
- No GPU work (no GPU host reachable; no cloud provisioned; owner's RTX 3090/4080 not accessible from here).
- IRS, ARKitScenes, Taskonomy, Argoverse 2: not downloaded (access/licence); no agreement accepted.
- No Stage 2-3, no new weights, no new architecture, nothing pushed.

## Integrity and resources
- Downloads this session: 41,867,591 B dataset sample bytes (range requests) + 4,519,661 B wheels + ~0.3 MB source clone + ~1.9 MB of web pages/papers (a 29.8 MB arXiv PDF was fetched to read one number, found not to contain it, and deleted; an HTML copy of the paper, 1.2 MB, was used instead) - ledger `manifests/download_ledger_s3.json`. Peak scratch ~4.3 GB; scratch deleted at closeout; retained < 25 MB (`manifests/storage_ledger_s3.json`).
- Shared Python environment: no file modified. Credentials: not opened.
- Nine contaminated ETH3D images remain excluded and documented (manifests/LOCKED_PARTITION_DISCLOSURE.md); V6 locked partitions untouched; historical evidence untouched; pre-existing uncommitted edit `depthModelMax/v6/mv/tests/test_av2_eth3d.py` untouched.

## Resume
1. Read RULES.md (session 3 section), this file, FINAL_RECOMMENDATION.md, COMPUTE_BUDGET.md, STAGED_PILOT.md.
2. Re-creating the scratch environment: `scripts/s3_gpu_stage0.sh` phases 2-4 do it (venv + pip + sample re-fetch + conversion); or see the ledger for exact sources and checksums.
3. Nothing is running. Next authorised step needs the owner: GPU for Stage 0-1 and decisions on the gated datasets.
