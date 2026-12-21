# S7 state

- `ee5c48c`: protocol and groups frozen before any fetch.
- **Environment.** Repo `.venv`: Python 3.14, torch 2.13, MPS. Owner-approved installs only: scipy, pytest, huggingface_hub, pandas, pyarrow. Hardware: Apple M5, 16 GiB.
- **Weights.** MoGe-2 ViT-L downloaded (1,323,815,904 B), SHA-256 `280741fd…` verified.
- **S6 frozen manifest.** All 288 frames re-fetched and **bit-identical to `s6/audit.jsonl`**: RGB SHA-256 and projected label SHA-256 both match 288/288, including the AV2 LiDAR projections. This was on a different Mac with a different Python/torch/numpy.
- **Remaining cohorts.** Fetch for train/inner/dev/sun is in progress. Download ledger: `DepthModelMax_Research/.scratch/research_reset_s7/downloads.jsonl`, 6 GB cap.
- **Next steps:** manifest → `cache run` → `cache parity` → `fit aux` → `calibrate` → `cls` → `dmc` → `ft` → `score` → `calib`.
