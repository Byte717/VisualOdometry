# DepthModelMax V6/V7 research archive (2026-12-18)

Consolidated evidence for the discontinued V6 campaign (`campaigns/v6_development_20261216/`) and the V7 proposal (`v7_proposal/`). Paths inside this archive are relative to `DepthModelMax_Research/`.

## Contents
- Final and session reports, state files, RULES, research journals, NEXT_EXPERIMENTS, results.csv, events.jsonl.
- Pre-registrations, session RULES, independent strategic review, independent theory review, the V7 architecture proposal.
- Experimental metrics: per-image and per-view CSV/JSON/JSONL results, fullmap and eval_arms records, training curves, configurations, logs, figures and tables.
- Negative results and aborted runs (`session4/aborted/`).
- Dataset and sample manifests, cache manifests, checksum files, cohort definitions.
- Download and cleanup ledgers (copies; originals kept in place): `download_ledger*.json`, `session5/cleanup_ledger.json`, `pilots/runs/download_attempts.jsonl`, `pilots/runs/ledger_proposals.jsonl`, `pilots/AUTHORIZATION*.json`.
- Locked-partition record: `session5/quarantine_locked_partition/`.
- Important checkpoints: `checkpoints/*.pt` and `session4/checkpoints/*/final.pt` (small trained heads).
- Copy of the GeoCalib source tree at commit 1dedb29 (`.scratch/v6_development_20261216/metric_evidence_pilots/src/GeoCalib`).
- FoundationGeo local compatibility patch (`campaigns/v6_development_20261216/third_party_patches/FoundationGeo_py39_local_changes.diff`).

## Not archived (removed as reproducible bulk or pretrained material)
- Downloaded datasets and extracted images, depth maps and feature caches (`session5/data`, `.scratch/v6_development_20261216/{data,cache*,session5_cache,cache_itr05,sunrgbd_index.json}`).
- Pretrained weights (`FoundationGeo-1.1.pt`, SAM2.1 and Grounding DINO safetensors, GeoCalib tar). Their checksums are in `meta/DELETION_LEDGER.json`.
- Pip wheels and vendored pylibs (dependency versions in `metric_evidence_review/pilots/DEPENDENCY_MANIFEST.json`).
- Third-party FoundationGeo clone (remote and HEAD in `meta/THIRD_PARTY_IDENTITY.json`).
- Per-pixel dense predictions of the pilot dense arms (`pilots/runs/dense_*/{dense,arms_logD}/*.npz`); the per-view metrics are kept in `eval_arms.jsonl`.
- Session-4 `predictions.npz` (raw predictions with dataset GT copies); per-view metrics are kept in `fullmap.json` and `metrics.jsonl`.

## Verification
- `xz -t` integrity test and full extraction to a scratch directory, with SHA-256 of every file compared to `meta/FILE_SHA256.txt`.
- `meta/DELETED_PATHS.txt` lists every removed file.

To extract and verify a copy:
```
tar -xJf DepthModelMax_V6_V7_research_archive_20261218.tar.xz -C <dir>
cd <dir> && awk '{print $1"  "$3}' meta/FILE_SHA256.txt | shasum -a 256 -c -
```

## Protected and untouched
V2, V3, V4 and V5 implementations; V4/V5 model exports and Lambda evidence (`models/`, `benchmarks/`, `paper/`, `cloud/`, `manifests/`); the V5 MacBook campaign (`campaigns/v5_macos_20261216/`, `.scratch/v5_macos_20261216/`); all V6/V7 source code (`depthModelMax/v6`, the `src/` and `tests/` directories in the campaign); the shared Python environment; AGENTS.md; git history and uncommitted source changes.
