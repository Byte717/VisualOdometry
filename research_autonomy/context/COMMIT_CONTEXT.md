# Commit context

## 5c224ab (2026-12-22)
- Changed: created the campaign folder, context, inventory and plan. Why: persistent memory for the campaign.
- Experiments: none. Results: none. Failures: none.
- Hypothesis: per-image scale error may be partly reducible at view level (untested).
- Next: GPU parity check, multi-view panel, frozen protocol. Active jobs: environment install on ilab3.

## e7442b7 and 9d4f3ed (2026-12-22)
- Changed: protocol frozen, literature saved, R1.0 run with three analysis scripts. Why: settle whether scale error is reducible before designing a method.
- Results: averaging five lineages 22.7% [17.6, 27.1] better than best single model; correlation .48, not .84. Mostly camera part.
- Failures: learned combination weights lost to equal weights. A detached install on ilab3 was killed at logout; use Slurm or a live connection.
- Hypothesis: one model can absorb the cross-lineage agreement. Next: driver round 2. Active jobs: weight download on ilab3.

## f98820d and next (2026-12-22)
- Changed: R2 protocol frozen before Block A; model runner; Block A and parity results. Why: driver round 2.
- Results: frozen 4-model ensemble beats MetricAnything 12.3% [5.4, 18.1] on exposed sets; one-camera swap does not explain it; lineage claim dropped; parity passes for 6 models.
- Failures: raw-frame inference did not match the benchmark; MoGe-3 blocked on FlexGEMM.
- Next: fresh families ZEDD, FIORD, RELLIS-3D (Gate 1).

## d181698 to 4db0d1a (2026-12-22 to 23)
- Changed: Gate 2 data, SfM and label rules registered (amendments 1 to 3), scored on three sets; fresh panels ZEDD and RELLIS-3D fixed; Block D control written, gated and submitted (amendment 4).
- Results: multi-view labels win on ETH3D only. Not passed as a general claim. SfM focal is excellent on ETH3D, wrong on about half the Argoverse drives. View pooling cannot remove a bias shared by all views of a scene.
- Failures: ARKit sparse frames unusable; one deadlock from the thread limit; first Block D evaluator used the wrong token count (fixed before use); an amendment softened the Gate 1 rule by mistake (restored before scoring).
- Hypothesis: on ordinary video the usable gain comes from measured focal, not pooled size (post hoc).
- Next: FIORD review, Gate 1 once, Block D scores, driver round 2. Active jobs: see `ACTIVE_JOBS.md`.

## 5e1cdee to a4e6d18 (2026-12-23)
- Changed: FIORD accepted and Gate 1 panel frozen (ebe7df5); round 3 idea tests (42c334e); Gate 1 scored once (5fcc649) and written up (6884ba5); Block D result (ee4aaf5); sweep plans frozen (68c0646); round 3 directive and rulings (6a874f5); narrow-lens check (a478622, a6a990c, 796835d); final round protocol (a4e6d18).
- Results: Gate 1 PASS with limits; Gate 2 not passed; Block D fails by overfitting; recombining predictions is exhausted.
- Failures: narrow-lens jobs first launched on 4,325 images by mistake, stopped unread; "true focal hurts" was overstated and corrected.
- Hypothesis left: an RGB-only source with different errors, or properly run scale training on broader data. The driver expects both to fail.
- Next: score the sweep, the narrow-lens check, fix Block B and C choices from the scouts.

## c096854 to d31bb3f (2026-12-23)
- Changed: sweep scored and rechecked (c096854, 03633fe, 311f129); narrow-lens check (7f9051c); Block B and C1 protocol amendments (56714a6, d31bb3f); new code `b_panel.py`, `b_score.py`, `train_c1.py`.
- Results: every idea that reuses existing predictions has failed. Narrow lens is not the cause of the true-focal errors in Gate 1; that stays unexplained.
- Failures: none of code; the painted-border control in the lens check was a poor control.
- Hypothesis left: a source that sees object size (editor, vision-language model), or scale training on broad data with MAGE's low learning rate.
- Next: Stage 1 for the three sources; three C1 configurations, then the gate.
