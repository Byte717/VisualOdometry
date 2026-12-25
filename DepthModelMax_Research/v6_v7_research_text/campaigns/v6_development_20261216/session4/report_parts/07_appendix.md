## Appendix A — Deviations, corrections and disclosures (chronological)
1. **A1 (19:05) design error fixed before any held-out result:** shared U/K decoder output → separate outputs (`aborted/`; PREREGISTRATION Addendum 1).
2. **Addendum 2 (19:20):** after seeing the first held-out result (T2/ARKit +110 %), a diagnostic offset-robust arm (T2o/T3o) was added; it is a *diagnostic*, not used to rank S1 candidates.
3. **Addendum 3 (22:35):** S3 rule (promising candidates only) was not triggered; LOFO-5 was run anyway for T3 and T3o ("informational"), choosing arms after seeing S1; ARKit/AV2 folds re-use S1 checkpoints with the whole family evaluated.
4. **Addendum 4 (03:30):** T4o/T5o added; S4 scaling check run with T3o on the ARKit fold instead of T2+T3. Within-SUN holdouts (`lofosun`), in-distribution references (`S1i`), seeds (`S1s`) and one LODO (`S3l`) were also added after seeing screening results; all are logged in `queue/queue.jsonl`.
5. The planner (`src/planner.py`) applied the pre-registered rules automatically (decisions in `logs/planner_decisions.jsonl`: S2 launched; S3 skipped "no promising candidate"); several jobs were added or re-ordered by hand (documented above).
6. Known implementation caveats: monitor/drift statistics are computed on withheld scene groups of the *fit* families (not on the held-out family); the 200-view screening subset is a fixed stable-hash subset of the held-out family (identical across arms); full-map metrics use ≤ 12 dev views per family; cached-pixel evaluation reproduces T0 bit-exactly.
7. Held-out family data (train+dev buckets) were never used for fitting, early stopping, selection of the final step (final-step weights are always evaluated), or normalisation; the "best" monitor checkpoints were not used for any reported number. Scene-group disjointness between fit and held-out sets is asserted in code for every fold.

## Appendix B — Reproduction
```
source /Users/Shared/Code/Globals/globalEnv/bin/activate
python -m pytest depthModelMax/v6/rep/tests -q                      # 16 tests
python -m depthModelMax.v6.rep.train arm=T3o scheme=lofo unit=arkit_ipad seed=0 steps=150 eval_n=200 monitor_every=50 n_monitor=64 tag=S1o
python DepthModelMax_Research/campaigns/v6_development_20261216/session4/src/gate_eval.py S3i T3o      # gate G, tables/gate_S3i_T3o.json
python DepthModelMax_Research/campaigns/v6_development_20261216/session4/src/{controls,build_results,report_tables,fig_lofo,make_figures}.py
python DepthModelMax_Research/campaigns/v6_development_20261216/session4/src/supervisor.py      # queue (resumable)
```
Files: `session4/{RULES,PREREGISTRATION,SESSION4_STATE,RESEARCH_JOURNAL_S4}.md`, `results.csv` (118 rows: run × family × regime with protocol, controls, diagnostics, identities), `experiments/<run>/{config.json,metrics.jsonl,train_log.txt,summary.json,predictions.npz,fullmap.json}`, `tables/`, `figures/`, `checkpoints/CHECKPOINTS_MANIFEST.json`, `logs/{supervisor.log,health.jsonl,planner_decisions.jsonl}`, `aborted/`.

## Appendix C — Per-run resources, gradients and update magnitudes
{{T7}}
