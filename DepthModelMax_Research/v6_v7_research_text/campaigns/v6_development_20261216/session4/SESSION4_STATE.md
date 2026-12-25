# Session 4 state (updated 2026-12-17 19:10 EST) — RESUME HERE
- Goal/rules: RULES.md (+ owner's overnight authorization 18:40 Dec 17 → 08:40 Dec 18), PREREGISTRATION.md (frozen before screening results).
- Code: `depthModelMax/v6/rep/` (committed e37b46e + later uncommitted edits: fullmap option in train.py). 16 tests pass.
- Supervisor (detached, started 19:00): `src/supervisor.py` → queue `queue/queue.jsonl`, state `queue/state.json`, log `logs/supervisor.log`, health `logs/health.jsonl`, planner decisions `logs/planner_decisions.jsonl`. Hard stop 08:30 (graceful SIGTERM→checkpoint). Exits writing `queue/SUPERVISOR_EXITED`.
- To check: `tail logs/supervisor.log`; per-run: `experiments/<run_id>/{train_log.txt,metrics.jsonl,summary.json,predictions.npz,DONE}`; checkpoints `checkpoints/<run_id>/{final,best,last}.pt`.
- Restart if supervisor died: `python src/supervisor.py` (runs resume from last.pt / skip DONE).
- Analysis: `src/s4analysis.py <run_id>`, controls `tables/controls_lofo.json`, headlines `tables/headline_*.json`.
- Stage plan: S1 screening (T2,T2b,T3,T3u × arkit_ipad/av2_ring, 150 steps) → S2 camera-aware → S3 LOFO-5+indist → S4/S5 per planner.

## Status 2026-12-18 00:55
- Done: S1 (T2,T2b,T3,T3u x arkit/av2), S1o (T2o,T3o x arkit/av2), S1x (within-SUN: T3,T2 kv2 done; kv1 done/running), S1i (in-dist T3,T2), S3i T3o LOFO-5 (gate FAIL: U agg -3.9% = constant -3.8%; ARKit +19%, realsense +14%).
- Key findings so far: every arm regresses on held-out ARKit (+18..+115% U); in-dist gain -13% (U) is domain fine-tuning; geometry preserved (scalar-aligned AbsRel unchanged).
- Queue remaining: S3i T3 LOFO-5, S1s T3o seeds 1,2 (arkit, av2), S3l T3o LODO sunrgbd, then planner (S2 camera-aware T4 on both folds; S4 scaling check 600 steps).
- Report to write: V6_REPRESENTATION_LEARNING_REPORT.md in campaign dir (tables via src/gate_eval.py, src/build_results.py, src/make_figures.py, src/s4analysis.py transfer_diag, tables/controls_lofo.json).

## FINAL 2026-12-18 06:55 — campaign complete
All queued jobs done (40 runs, state.json: 0 failed/skipped). Supervisor stopped. Report: ../V6_REPRESENTATION_LEARNING_REPORT.md (assembled by `build_report.py` from `report_parts/` + `tables/`). Nothing is running. Verdict: negative (see report A).
