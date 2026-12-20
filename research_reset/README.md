# research_reset — monocular metric depth research reset (2026-12-18)

Session 4 (pre-GPU preparation): start with `FINAL_RECOMMENDATION.md`, then `DEPLOYMENT.md`, `GPU_READINESS.md`, `DATASET_READINESS.md`.

Start with `FINAL_RECOMMENDATION.md` (session 3: architecture **A. NOT READY** and not disproven; pipeline correct on CPU/MPS, CUDA open; 2 of 6 datasets validated), then `CURRENT_STATE.md`.
Campaign rules and the full prompt: `RULES.md`. Chronology: `RESEARCH_JOURNAL.md`.

| Topic | Document |
|---|---|
| Previous V1–V7 research, verified | PREVIOUS_RESEARCH_REVIEW.md |
| Literature and comparison matrix | LITERATURE_REVIEW.md |
| Frontier models, measured | FOUNDATION_MODEL_COMPARISON.md |
| What current models get wrong | FAILURE_MODE_ANALYSIS.md |
| Data methodology / manifest | DATA_METHODOLOGY.md, DATASET_MANIFEST.json |
| Candidates, novelty, decision | ARCHITECTURE_CANDIDATES.md, NOVELTY_REVIEW.md, ARCHITECTURE_DECISION.md |
| Local experiments | LOCAL_EXPERIMENT_REPORT.md, results.csv |
| Pilot design (conditional) | EXPERIMENTAL_PROTOCOL.md, TRAINING_PLAN.md, COMPUTE_BUDGET.md, configs/pilot_P1.json |

Environment: `source /Users/Shared/Code/Globals/globalEnv/bin/activate`; tests: `python -B -m pytest -p no:cacheprovider research_reset/tests`.

Session 3 additions: `INDEPENDENCE_AUDIT.md`, `TRAINING_PIPELINE_REPORT.md` (S3), `DATASET_READINESS.md` (S3), `COMPUTE_BUDGET.md` (S3), `STAGED_PILOT.md` (revised), `manifests/real_data_access_s3.json`, `manifests/download_ledger_s3.json`, `manifests/storage_ledger_s3.json`, `scripts/s3_*`, `experiments/S3_*`.
GPU Stage 0-1: `bash research_reset/scripts/s3_gpu_stage0.sh start | status`. Tests: shared env `python -B -m pytest -p no:cacheprovider research_reset/tests`; the session-3 venv additionally covers real-sample and MPS tests.

Session 4 additions: `deploy/` (setup / prepare_data / preflight / train / status / stop / export scripts, lock, checksums, Dockerfile), `prep/` (data-preparation CLI), `training/{preflight,run_experiment,analysis,monitor}.py`, `evaluation/dev_eval.py`, `configs/experiment_E1.json`, `third_party/` (verified vendored MoGe/utils3d), `fixtures/parity/`, `experiments/S4_*`, `manifests/{download,storage}_ledger_s4.json`.
