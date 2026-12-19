# CURRENT STATE — research_reset, session 2 COMPLETE (2026-12-19)

**Decision (FINAL_RECOMMENDATION.md):** architectural modifications **A. NOT READY**; training pipeline + zoom-consistency objective **B. READY FOR CONTROLLED GPU PILOT** (Stages 0–3 of STAGED_PILOT.md, ≤ 35 GPU-h, needs authorisation); large-scale training **no**.

## Done this session
- **E020 audit** (E020_AUDIT_REPORT.md): MoGe-2 B/L, MetricAnything, FoundationGeo, UniDepthV2 (U and K) and DA3-Metric (K) on 191 non-locked images. Gate: stop rule not triggered; proceed rule met. Camera inconsistency is universal under unknown intrinsics (|Δ| 0.10–0.22 at 1.5×); known intrinsics remove its systematic part.
- **Training infrastructure** (TRAINING_PIPELINE_REPORT.md, DATASET_READINESS.md): upstream MoGe-2 data/loss/optimiser code runs unmodified via `training/compat.py`; trainer port with exact resume, freezing, accumulation, EMA and research hooks; format writer, split isolation, 24-dataset conversion specs and primitives.
- **Architecture investigation** (ARCHITECTURE_INVESTIGATION.md): source-level review of seven models. Prototypes P1 `lsf`/`lsf_ctrl`, P2 `ngr` implemented and tested; both rejected by preregistered checks (E021, E022). P3 (camera-coupled scale) and the UniDepthV2-style camera module rejected by E020 evidence.
- Staged pilot (STAGED_PILOT.md); novelty update (NOVELTY_REVIEW.md); decision record (ARCHITECTURE_DECISION.md).
- Tests: `python -B -m pytest -p no:cacheprovider research_reset/tests` → **54 pass** (the integration and trainer tests need the local MoGe-2 ViT-B checkpoint).

## Integrity and resources
- Downloads: 5,441,852,099 B of the 7 GB allowance: FoundationGeo-1.1, DA3METRIC-LARGE, MetricAnything student_pointmap, UniDepthV2-L, three source clones, five small wheels. All are SHA-256-verified and recorded in `manifests/download_ledger_s2.json`.
- Scratch `DepthModelMax_Research/.scratch/research_reset_s2_20261219/` (peak ≈ 5.3 GB) has been **deleted**. The adapters for the four external models need it re-created (URLs and checksums are in the ledger).
- The shared Python environment is untouched: dependencies went to a scratch `--target` directory, now deleted. No dataset downloads. No remote or paid compute. Nothing pushed.
- The 9 ETH3D images in V6-locked scenes stay excluded and documented as contaminated by sessions 1–2.
- Pre-existing uncommitted edit `depthModelMax/v6/mv/tests/test_av2_eth3d.py` untouched.

## Resume
1. Read RULES.md (session 2 section), this file, FINAL_RECOMMENDATION.md, RESEARCH_JOURNAL.md.
2. Nothing is running. Any GPU work needs the authorisation listed in FINAL_RECOMMENDATION.md §8.
