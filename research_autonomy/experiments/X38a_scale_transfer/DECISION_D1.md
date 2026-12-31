# X38a decision D1 (2026-12-29 07:45 EST; before any fit; no arm result exists)

Recorded as the planned amendment of RUN_ORDER.md §2 "Decision D1". RULES.md is unchanged.

- **Measured speed (2.8):** `img_s_steady` 89.53 views/s (arm a, job 2134563) and 89.36 (arm c, 2134564), steps 50–250, wait_frac .031–.032, 1.98 GB; RTX 4500 Ada.
- **GPU-h spent (sacct over every job id in `$X/jobs.txt`):** 15.75 (base 12.84, labels of C1 1.84, dev B-only .52, power .22, audit .16, timing .17).
- **Remaining, estimated:** training 13 × 192,000 / 89.4 ≈ 7.8; dev ≈ 1.6; CPU steps .5; reserve 3 → total ≈ 28.7 ≤ 45; training ≈ 7.8 ≤ 10.
- **Cuts:** none (89.4 ≥ 69.3 views/s needed for 13 runs).
- **decision.json:** `{"run_tag": "", "cut": [], "views_s": 89.4, "gpu_h_spent": 15.75}`.
- **Power (2.9, B-only dev on the ranked tier, 3,029 photos, 0 failed):** positive_control_passes true, kill_powered true, design_can_pass true; P(PASS | c β .5) 1.0; P(PASS | c β .35) .52–.555; P(PASS | c β .15) 0. `power.json` sha256 9a5f737fb50ed367d49e0a03deb98015ff145a468ef8f35f2eed26498a773bb7, journalled before any arm's dev output.
- **Targets:** `targets.jsonl` sha256 4d63ac4de54af6b9fd74bdf32b01caa2e3d2c43ef7b7d54be9ed3200dbcc0af1 (merge complete).
- **Known limitation noted before fits:** unidepth_v2 enters the consensus at ~660 m on ~0.5% of web photos where UniK3D fails (X38_nextgen/UNIK3D_FAILURES.md); targets unchanged (frozen).

## Run note 2026-12-30 16:37 EST (no rule or code change)
- Fits a0–a2 completed (2134786–88, ~37 min each). The home dev step 2134789 failed at load: `torch.load(..., weights_only=True)` in `dev_score.py` rejects the `TorchVersion` object that `train_tower.py` stores in `final.pt`. Validity 2134790 and the dependent jobs 2134791–801 were therefore never started; they were cancelled.
- Fix without touching the X38a code (so every run's code digest stays identical): `research_autonomy/code/nextgen/x38a_pyfix/sitecustomize.py`, put on `PYTHONPATH` for the X38a jobs, allowlists that one safe type (`torch.serialization.add_safe_globals([TorchVersion])`); weights-only loading stays on. Verified by loading `runs/a0/final.pt` on ilab3.
- Resubmitted with the fix: dev_validity 2152585 → validity 2152586 → 10 fits 2152587–97 (4 lanes) → dev 2152598.
