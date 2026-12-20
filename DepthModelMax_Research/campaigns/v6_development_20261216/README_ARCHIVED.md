# V6/V7 campaign: archived (2026-12-18)

The V6/V7 experimental campaign was discontinued. Its research evidence (reports, journals, results, per-image and per-view metrics, manifests, pre-registrations, independent reviews, logs, figures, checkpoints and download/cleanup ledgers) was consolidated into:

`DepthModelMax_Research/archives/DepthModelMax_V6_V7_research_archive_20261218.tar.xz`

Its `meta/ARCHIVE_README.md`, `meta/FILE_SHA256.txt`, `meta/DELETION_LEDGER.json` and `meta/DELETED_PATHS.txt` describe the contents, checksums, and every removed path.

Kept in place:
- Source code (`src/`, `tests/`, `pilots/` code, scripts, `source_snapshot.tar.gz`).
- Download and cleanup ledgers (`download_ledger*.json`, `session5/cleanup_ledger.json`, `pilots/runs/download_attempts.jsonl`, `pilots/runs/ledger_proposals.jsonl`, `pilots/AUTHORIZATION*.json`). Cumulative download accounting: 22,833,268,137 B.
- Locked partition record (`session5/quarantine_locked_partition/`).
- `third_party_patches/FoundationGeo_py39_local_changes.diff` (local compatibility patch to the removed FoundationGeo clone at HEAD 66cf25886b34808405049a8b4579ed9c583a22e9).

Removed: downloaded datasets, extracted images and depth maps, feature caches, temporary predictions, pretrained weights, pip wheels and third-party clones, plus the evidence originals now held in the archive.
