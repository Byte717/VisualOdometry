# S7 state

- `ee5c48c`: protocol and groups frozen before any fetch.
- **Environment.** Repo `.venv`: Python 3.14, torch 2.13, MPS. Owner-approved installs only: scipy, pytest, huggingface_hub, pandas, pyarrow. Hardware: Apple M5, 16 GiB.
- **Weights.** MoGe-2 ViT-L downloaded (1,323,815,904 B), SHA-256 `280741fd…` verified.
- **S6 frozen manifest.** All 288 frames re-fetched and **bit-identical to `s6/audit.jsonl`**: RGB SHA-256 and projected label SHA-256 both match 288/288, including the AV2 LiDAR projections. This was on a different Mac with a different Python/torch/numpy.
- **Cohorts.** 1,365 frames fetched (`frames.jsonl`). Downloads 3.83 GB of 6 GB (ledger `DepthModelMax_Research/.scratch/research_reset_s7/downloads.jsonl`).
- **COMPLETE.** All stages ran (exit 0): cache → compact → parity → aux → calibrate → CLS → DMC select/final → 9 FT runs → score → calib. Report: `SESSION7_REPORT.md`. Decision: **reject DMC**; no GPU work prepared.
- **Scratch.** Encoder feature caches removed (13.8 GB); 6.2 GB retained for re-scoring (`storage.json`). No active jobs.
