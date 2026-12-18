# CURRENT STATE — research_reset_20261218 (session 1 COMPLETE, 2026-12-18 ~17:40 EST)

**Conclusion: A. NOT READY** (FINAL_RECOMMENDATION.md). No GPU pilot or large-scale training is recommended yet. Next step: the inference-only camera-consistency audit E020, which needs owner approval for ≈ 5–7 GB of public weight downloads.

## What exists
- Reports: PREVIOUS_RESEARCH_REVIEW, LITERATURE_REVIEW, FOUNDATION_MODEL_COMPARISON, DATA_METHODOLOGY (+ DATASET_MANIFEST.json), FAILURE_MODE_ANALYSIS, ARCHITECTURE_CANDIDATES, NOVELTY_REVIEW, ARCHITECTURE_DECISION, LOCAL_EXPERIMENT_REPORT, EXPERIMENTAL_PROTOCOL, TRAINING_PLAN, COMPUTE_BUDGET, FINAL_RECOMMENDATION, NEXT_EXPERIMENTS, RESEARCH_JOURNAL, RULES (full prompt).
- Code: `models/` (MoGe-2 adapter with exact parity, GLX / LocalControl / RegionalField modules, batched zoom-consistency loss), `data/interface.py` (unified sample interface, locked-scene exclusion), `evaluation/` (metric suite, historical cross-model analysis), `experiments/` (E001, screen harness, E013, E014, analyses), `scripts/` (figures, overhead, E012 driver), `configs/` (upstream MoGe-2 config with hash, pilot draft).
- Tests: `python -B -m pytest -p no:cacheprovider research_reset/tests` → 32 pass (needs the local MoGe-2 ViT-B checkpoint and the V5 cohort for the integration tests; they skip otherwise).
- Results: `results.csv` (110 rows, source-tagged), `events.jsonl`, per-image JSONL in each experiment directory, 14 figures with their data JSON in `figures/` (PNG files are git-ignored by the repository rules and are reproducible with `scripts/make_figures_*.py` and `experiments/screen_analysis.py`).

## Key measured facts (details in the reports)
- Reproduced V5: MoGe-2 ViT-L composite raw AbsRel 0.1184 (U) / 0.0997 (K) on the 200-image cohort; 0.1216 / 0.1012 on the 191 non-locked images.
- Scale errors are shared across 5 frontier families (HAMMER corr 0.84–0.85; historical records).
- MoGe-2 metric depth is zoom-inconsistent: |Δ| 0.10 (ViT-L) / 0.12 (ViT-B) log under a 1.5× zoom; zoomed views 50 % less accurate.
- Screens: GLX worse than plain fine-tuning (+5.7 %); zoom-consistency objective −0.3 % (n.s.), consistency barely moved at weight 0.5, accuracy cost at high weight.

## Integrity notes
- 9 ETH3D cohort images lie in V6-locked scenes; used inadvertently in E001/E010, then excluded everywhere (`manifests/LOCKED_PARTITION_DISCLOSURE.md`).
- No dataset or weight downloads; no remote or paid compute; no subagents. One 23 kB upstream config file retrieved.
- Scratch `DepthModelMax_Research/.scratch/research_reset_20261218/` created (peak ≈ 3.2 GB) and deleted; ledger in `manifests/storage_ledger.json`.
- Pre-existing uncommitted edit in `depthModelMax/v6/mv/tests/test_av2_eth3d.py` untouched. Historical code and evidence untouched.

## Resume checklist
1. Read RULES.md, this file, RESEARCH_JOURNAL.md, FINAL_RECOMMENDATION.md.
2. `ps aux | grep screen.py` — nothing should be running.
3. If the owner approves E020 downloads: record them in a new ledger entry before fetching; reuse `experiments/E001_foundation_diagnostics.py` measurement code (adapters for the new models are needed).
