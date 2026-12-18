# research_reset — monocular metric depth research reset (2026-12-18)

Start with `FINAL_RECOMMENDATION.md` (decision: **A. NOT READY**), then `CURRENT_STATE.md`.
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
