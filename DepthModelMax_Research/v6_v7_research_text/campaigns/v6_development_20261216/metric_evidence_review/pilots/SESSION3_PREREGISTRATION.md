# Session 3 pre-registration (written 2026-12-17 15:1x EST, BEFORE any GroundingDINO/SAM 2.1 inference and before the dense-pass results were analysed)

Scope: executes the pilots prepared in `PILOT_READINESS.md`. Frozen thresholds: `thresholds.json` (unchanged since before the first data; SHA recorded in every run config). Gate G (session 2) is unchanged.
All cohorts are the repeatedly examined session-2 train/dev cohorts: every result is **exploratory development evidence, not confirmation**. `confirm`/`final` partitions are never read.

## What was already observed when this was written (disclosure)
- PC-0 cached Depth Pro 2 analysis (complete); GeoCalib on all 2816 train+dev views (complete; focal tables, HA1/HA2 computed); GeoCalib smoke / gravity-convention results (below).
- The first ~1000 views (AV2 and part of ARKit) of the ViT-L dense pass were glanced at (per-arm AbsRel) while it ran. No decision depends on them.
- Amendments made after seeing A3 (gravity convention): the GT-floor check requires a plausible floor normal (|n_z| <= 0.85) because 8 of 48 GT-floor fits had normals along the optical axis (a wall, not a floor) and disagreed
  by ~90 deg with any gravity estimate; unfiltered fractions are reported too (79 % within 10 deg unfiltered, 95 % filtered). GeoCalib's `vec3d` is the UP vector (level camera -> (0,-1,0)); the wrapper stores the canonical DOWN vector.

## Phase A retention rules
- GeoCalib is retained **for metric depth** only if some GeoCalib-assisted arm (A1/A2 single foundation, or A4 ensemble vs A3) meets HA3 (aggregate <= -3 % with bootstrap CI upper < 0, >= 60 % of adequate families improved, worst adequate family <= +3 %) AND is not worse than the matched training-only constant. Otherwise it is not retained for metric depth.
- GeoCalib is retained **for gravity** only if HA4 holds: agreement with a (plausible) GT-derived floor normal <= 15 deg on >= 85 % of views where a plausible floor exists (the covariance criterion is not applied; its layout is unverified).
- A5 (true intrinsics) is an oracle control, evaluation only.

## Phase B Tier-1 rule (`pb/tier1.py`)
Sample: per family up to 24 scene groups (CRC32 order of the group key), one view per group (CRC32 of the view id), train+dev only. The full detection/fusion pilot runs only if
S1 (availability of >= 1 GT-measurable instance of an externally sourced category per view: point >= 0.25 and Wilson-95 % upper bound >= 0.50) AND S2 (>= 2 externally sourced categories with >= 10 valid instances, |bias| <= 0.10, robust log-SD <= 0.20) hold.
Otherwise the pilot STOPs at Tier 1 and the negative result is reported (launcher exit code 3). Detections computed at Tier 1 are reused by the full run (no repeated inference).
Prior variants stay separate: P-phys (external centre and spread), P-phys+meas (external centre, dataset-fitted spread), P-emp (dataset-fitted). The size table is not extended.

## Cross-cutting
- Per-family tables use scene-cluster paired bootstrap (2000 resamples); aggregates over adequate families (>= 20 scene groups) only; underpowered families are listed as unresolved.
- Constants are TRAINING-ONLY (median oracle scale of TRAIN-bucket views of the other families, leave-one-family-out).
- Pixel metrics are at the sampled GT-valid cache pixels; full-map metrics are produced only for surviving candidates, otherwise reported as not measured.
- Depth Pro 2 is not re-run (weights deleted at session 1; no re-download authorised); its cached cue stays NON_DEPLOYABLE.
