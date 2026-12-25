# Pilot status after session 3 (2026-12-17): **EXECUTED** — read this block first; the text below it is the pre-execution readiness record (kept as written; items it lists as "not run / unverified" are answered here)

| Pre-execution open item | Outcome in session 3 (details: `../../V6_PHYSICAL_EVIDENCE_REPORT.md`) |
|---|---|
| GeoCalib weights-only load, kornia import, CPU/MPS | verified (weights_only=True; kornia 0.8.2 from the scratch target; parity 1e-6 after seeding; GeoCalib is stochastic -> seeded) |
| Gravity sign / covariance layout | `vec3d` is UP (canonical down = -vec3d); 95 % (plausible floors) within 10°; covariance layout still unverified (criterion not applied) |
| V6 solver parity with the NumPy reference | ViT-L: median relative difference 1.3e-3..2.1e-3; FoundationGeo scale-field path **not tested** |
| Cache parity of the dense pass | 4e-8..7e-6 (ViT-L, FoundationGeo; CPU and MPS) |
| GroundingDINO / SAM 2.1 load and run, `Sam2Model` on the `sam2_video` checkpoint | works (transformers warning); detector parity fine; **SAM mask parity CPU/MPS fails (IoU min 0.84) -> SAM on CPU** |
| Detection recall / availability / extent accuracy | availability of GT-measurable sourced categories 3.7 % (Tier-1 STOP); extent reconstruction accurate (robust SD 0.02-0.10 given scale); recall vs labels **not measured** |
| Real timings | GeoCalib 0.23 s/view MPS; dense pass 0.85 s/view (14 arms); detect+segment 4.8 s/view (SAM on CPU) |
| Real-data exercise of the fusion code | **not exercised** (pilot stopped at Tier 1); only synthetic/mock-verified |

Stages run for real: `pc0`, `pc0_ext`, `pa_geocalib`, `pa_analysis`, `pa_gravity`, `pa_lodo_focal`, `dense_A.vitl`, `dense_foundationgeo` (+ `_ctrl` control passes), `pa_eval_<F>`, `pa_controls_<F>`, `pa_eval_ensemble`, `pa_fullmap`, `pb_detect_bal24`, `pb_audit_bal24`, `pb_tier1_diag`; not run: B3/B4/B5/B6 (Tier-1 STOP).
Added this session: scene-balanced Tier-1 rule (`pb/tier1.py`, pre-registered in `SESSION3_PREREGISTRATION.md`), matched-constant control (`pa/run_controls.py`), ensemble/oracle/constant evaluation (`pa/evaluate_ensemble.py`), gravity and leave-dataset-out focal analyses, full-map evaluation, session-allowance cap and ledger reconciliation (`launch/reconcile_ledger.py`), `StageAbort`/`FailureBreaker`, digest-scheme fix, zero-detection fix, GeoCalib seeding and sign convention, hermetic test fixture. **136 tests pass** (`python -B -m pytest -p no:cacheprovider -q pilots/tests`, CPU, 2.7 min; includes the full mock launcher with the network blocked).
`AUTHORIZATION.json` was consumed (`AUTHORIZATION.session3.consumed.json`); real steps are refused again until a new grant exists.
**Errata to this document's earlier claims:** (i) "planned downloads total 1,949,420,364 B" excluded the GeoCalib source files (4,250,078 B as individual files; the repository zip would have been ~28 MB); (ii) "mask IoU > 0.95 for MPS" is now a per-model device-selection rule, not a pass/fail of the whole smoke test; (iii) the earlier statement that the AST scan alone suffices is superseded by the runtime leak tests.

---

# Pilot readiness: final implementation status (PA GeoCalib · PB object-size priors · PC cached Depth Pro 2)

Closed 2026-12-17. **No pilot has been launched.** No real model was loaded or run, no weights/packages were downloaded or installed, no MPS workload was started, no shared V6 source,
AGENTS.md, campaign state, download ledger or active experiment file was edited, and no real-campaign file was written. Everything lives under `metric_evidence_review/pilots/`.
The primary session was computing while this was done; `launch/preflight.py` detects it and refuses every real step. All compute here was single-threaded NumPy on synthetic data
(mock worlds in a temporary directory outside the research tree). Pre-registered thresholds (`thresholds.json`, last edited before the previous closing; this session did not touch
it) and the frozen size table (SHA-256 `a3c2083e…11c8`, verified on load) are unchanged; the table was not extended.

Evidence labels: **[tested-synthetic]** exercised by the test suite on synthetic data / mock models (arithmetic, plumbing, resumption, accounting, isolation — *not* model behaviour);
**[prepared]** written, importable, plan/dry-run exercised, never run on real data or models; **[blocked]** needs an owner authorisation or decision.

## 1. Final implementation status

| Piece | Status |
|---|---|
| All pilot-B driver loops: `focal-arms`, `detect`, `audit`, `measure-fuse`, `evaluate` (`pb/stages.py`, `pb/run_pb.py`) | **[tested-synthetic]** end to end through the launcher |
| PA drivers: GeoCalib stage, focal analysis + LOFO consensus, dense pass with predicted-focal arms and finite-difference arms, PA evaluation + gate G | **[tested-synthetic]** (mock backends); real-model paths **[prepared]** |
| PC-0 cached Depth Pro 2 analysis | **[tested-synthetic]**; run on the real cache **[prepared]** |
| Sequential launcher: 33 steps, `--execute-all`, skip-if-done, stop-on-first-failure, single-heavy-job lock, mock mode | **[tested-synthetic]** full sequence against mock assets, network blocked |
| Interruption / incremental output / checkpoints / resumption / refusal of changed inputs | **[tested-synthetic]** (§4) |
| Download accounting (attempts, failures, retries, orphan partials, unmerged proposals; shared ledger read-only) | **[tested-synthetic]** (§5) |
| Source-snapshot identification without touching the working tree | **[tested-synthetic]**, including a read-only check on the real tree (§6) |
| Static + runtime isolation of evaluation-only data from deployment outputs | **[tested-synthetic]** (§7) |
| GeoCalib / GroundingDINO / SAM 2.1 / ViT-L / FoundationGeo real backends | **[prepared]** (see §9: nothing observed) |
| Real downloads, kornia `--target` install, MPS execution | **[blocked]** (§8) |

## 2. What the synthetic end-to-end test covers (`tests/test_launcher_mock_e2e.py`)

One session fixture builds a mock world (87 views, 5 families, 21 scene groups per main family, 8 % atypically sized "people") and runs **the real launcher** over it
(`--execute-all --skip T0`; subprocesses; `sitecustomize` makes any socket call raise; mock backends only). The mock models are functions of the RGB image alone
(scene parameters are embedded losslessly in the first pixels; the person is a pure-red rectangle); GT files are read only by evaluation code.

| Required element | Where verified |
|---|---|
| Synthetic RGB image and point map | mock foundation builds an affine-invariant point map from the image; dense pass re-solves the shift at predicted focals |
| Mock detections and segmentation masks | mock detector/segmenter (RGB only) → detection files → masks resized to the depth grid |
| Object-extent recovery | median log-error of the measured person extent vs the known (scaled) height < 0.03, sd < 0.06; cue vs oracle log scale correlation > 0.6, mean bias < 0.03 |
| Physical-size prior lookup | provenance of every used object: `P-phys` centre and spread from the frozen table; `P-phys+meas` centre external / spread dataset-fitted; `P-emp` fully dataset-fitted |
| Joint focal + scale estimation | unknown-camera arm: calibrator focal cue + solver prior; RMSE of the correction beats the constant baseline by > 10 %; δ posterior moves toward the truth |
| Robust evidence fusion | Student-t weights against the cues' own consensus, category caps, common-error floor, GLS posterior |
| Refusal and baseline fallback | no-anchor views equal the baseline exactly; giant "person" views stay within the ±0.10 single-category cap; weights ∈ [0,1]; no silent skips |
| Metric evaluation, per-family aggregation, generalisation gate | per-family tables with scene-cluster bootstrap, aggregate over adequate families (4 of 5; TUM unresolved), session-2 gate G with criteria 5–7 reported *not measured / not applicable* → never PASS |

## 3. Test results

`python -B -m pytest -p no:cacheprovider -q pilots/tests` (CPU, single thread): **RESULT_LINE**
Groups: numerics/stats/weights/resolve/sampling, governance (exposure wording, gate G, preflight, static scan), PA (consensus, GeoCalib helpers, deployment recomposition), PB
(geometry, extents, fusion, priors, audit), integration (PC-0, glue, launch tooling), mock end-to-end launcher, resume/checkpoint, accounting + snapshot, math review, runtime leak, mock guard.
The full run takes minutes of single-core time because the launcher test executes the whole pipeline; individual files run in seconds to ~2 minutes.

## 4. Interruption, checkpointing, resumption (what is guaranteed and tested)

- Every stage has a **stable id and directory** (`runs/<stage>/`), a `stage_state.json` (`running | failed | complete`, progress, input digest, number of resumes) and `config.json` written once;
  re-invocation resumes. Per-view outputs are **fsync'd JSONL** and **atomic `.npz`** writes. A `KeyboardInterrupt`/crash leaves usable partial output and `status: failed`.
- A view whose checkpoint files exist but whose log line is missing (crash between the two writes) is **re-logged without a network forward** (test: 6 views, zero new `foundation_raw` calls).
- Interrupted GeoCalib run: interrupted at the 50th model call (the views logged before it are on disk) → the resumed run computes only the remaining views (exact call counts asserted); earlier launcher steps print "already completed … skipped".
- Interrupted dense pass: 30 forwards before the interruption + 57 after = 87, none repeated.
- A failure in a **later** stage (missing audit input) leaves the call counters of geocalib / foundation / detector / segmenter unchanged, both after the failure and after the repair run.
- A completed stage is not recomputed; if its inputs changed (digest) the stage **refuses** (`StageInputsChanged`) unless `--force`; failed views are retried only with `--retry-failed`.
- Resumes record the source-snapshot identity again and whether the source changed since the run started (`resumes.jsonl`).
- Limitations: a download interrupted mid-file is discarded and fully accounted, not range-resumed; `--force` recomputes a stage but does not delete downstream outputs (downstream stages then refuse until forced).

## 5. Download accounting (`launch/accounting.py`, `launch/fetch_asset.py`)

cumulative = shared ledger total (read) + unmerged pilot-side bytes = successful downloads not yet merged + **bytes received by failed attempts** (network error, byte-cap abort, size or SHA-256
mismatch, abandoned partial) + **retries** (each its own record) + orphaned `*.part` files. A proposal counts as merged when the shared ledger has an entry with the same destination and byte
count (no double counting). The remaining budget is re-checked **before every attempt**, so retries cannot overrun it; preflight uses the same number. Existing complete files are reused
(no re-download, no new bytes). The shared ledger is never written (byte-identical before/after in tests); proposals go to `runs/ledger_proposals.jsonl`, attempts to `runs/download_attempts.jsonl`.
Tested: flaky transfer (3000 wasted bytes + retry), cap abort (not retried), checksum failures ×3, budget exhaustion mid-retry (third attempt refused, preflight agrees), orphan partial, merge detection.
Planned real downloads remain 1,949,420,364 B (GeoCalib 116 MB + kornia wheels + GroundingDINO-base 934 MB + SAM 2.1-large 898 MB) against 14.68 GB at the ledger's last write.

## 6. Source snapshot identification (`common/snapshot.py`)

Every stage's `config.json` embeds `source_snapshot`: git commit, a **tree digest** (SHA-256 over path + content hash of every `.py` under `depthModelMax/v5` and `v6`, working-tree bytes),
files modified vs HEAD, untracked files, `dirty`, and the pilots' own code digest; `source_snapshot.tar.gz` stores those working-tree files so the exact source can be reproduced later. Only
`git rev-parse` and `git ls-tree` (object reads) are used — never `git status`/`diff`/checkout/stash — and tests assert the working tree and `.git/index` bytes are identical before and after, including
on the real repository. The primary session's uncommitted `robust.py`, `s2cohort.py`, `cache.py`, `pipeline.py` would therefore appear as `modified`/`untracked` in every run record; a result should not be
quoted until that source is committed or snapshotted by its owner.

## 7. Leak review: static scan is not treated as proof

Runtime tests (`tests/test_runtime_leak.py`) build two worlds that differ **only** in evaluation-only data (every ground-truth depth file, the cache's GT pixel locations, GT values and logD arrays):
GeoCalib records, detections and masks, **every deployment depth map of every arm** (solver, known, finite-difference arms) and the fused per-view result (fixed baseline) are **bitwise identical**,
while the evaluation scores demonstrably differ (so the test is not vacuous). Further runtime checks: `process_view` deployment arms ignore GT, GT locations and the true intrinsics (only the
evaluation-regime known-camera arm reads K); a held-out family cannot influence its own baseline, prior variants or consensus focals (corrupting its truth changes only other folds); `P-phys` never
reads audit records. The AST scan (12 deployment modules) remains as an additional tripwire.

## 8. Final static review of the mathematics (`tests/test_math_review.py` makes each item executable)

| Item | Conclusion |
|---|---|
| Focal convention | `f_norm = f_px / (0.5·diag)`, `uv = (pixel − size/2)/(0.5·diag)` at pixel centres: proven by projecting a pixel pinhole camera (`u = f_norm·X/Z` exactly); resolution-independent; fx only (as V6); principal point assumed centred (MoGe) — ARKit's off-centre principal point is **not modelled** (documented limitation) |
| Gravity direction | calibrators' `g_cam` is treated as the **down** vector in a y-down camera; `up = −g`; plane normals oriented to negative y; pitch/roll defined from `g` by our own formulas. **The sign of real GeoCalib output is unverified** (A3 decides; any change must be a reviewed code edit) |
| Planar depth vs Euclidean distance | all depths are planar z (V6 GT and foundation convention); back-projection `X = (u/f)·z`; test shows the Euclidean misreading biases off-axis extents |
| Extent sensitivity to focal | `a_j = −d log(extent)/d log f` measured by finite difference of **re-solved** depth around the assumed focal; identity `a_j = 1 − ε_obj` verified; near objects have ε_obj > 1 (a_j < 0) |
| Correlated errors | covariance `diag(s²) + τ_cat²·B + τ_g²·11ᵀ`; per-category n_eff cap; common error floors σ; **bug found and fixed**: `n_eff` was inflated by the cap (now relative to the original instance variance) |
| Posterior covariance | equals the inverse information matrix of prior + GLS cues + focal evidence (checked against an independent construction); with no cues the t-posterior is exactly the baseline prior |
| AbsRel decision | tilted median `a* = t̂ − κ(var_t + s²)` verified by Monte-Carlo (`μ − v`); `s²` (`tilt_pix_var`) is 0 until fitted on training families, so the decision is **under-tilted** by the pixel residual variance; final value is a convex combination of baseline and `a*` |
| Failure/fallback | refusal rules return the exact baseline; weights clamped to [0,1]; 300 random inputs produce finite outputs inside the convex hull of baseline and decision |
| Found by the end-to-end test | extents measured on an **eroded** mask were biased short (≈ 7 % on small objects) → erosion margin restored (also in the GT audit); invalid depth values were blended into bilinear samples → masked before sampling; dense depth grid ≠ fed image grid → masks are resized to the depth grid (`hw_grid`); missing predicted focals now fall back to the solver focal, flagged |

## 9. Remaining real-model validation (nothing below has been observed)

1. GeoCalib: weights-only loadability of the tar, kornia 0.8.2 + kornia_rs 0.2.0 import under Python 3.9.6 from a `--target` directory, CPU/MPS execution, gravity sign convention, covariance layout.
2. GroundingDINO: loading/execution on CPU/MPS, `post_process_grounded_object_detection` keywords in transformers 4.57.6; SAM 2.1: `Sam2Model` loading of the `sam2_video`-typed checkpoint, mask post-processing.
3. V6 foundations: parity of the NumPy reference re-solve with the V6/MoGe solver, parity of bilinear sampling of the depth grid with the cache's GT-grid sampling, the relation of `raw['hw']` to the fed image (masks are resized to the depth grid, assuming equal aspect), meaning of `valid_raw`.
4. CPU↔MPS numerical agreement for every model; timings and memory.
5. Real detection recall, mask quality, extent accuracy (quantile coverage 0.96 is a default for uniformly distributed points), availability, measured size variability (HB1), and whether three physical entries leave enough anchors.
6. Mock-world statistics (signal sizes, availability, gate verdicts) say nothing about real effect sizes.
7. `instance_meas_sd = 0.05` is a preset constant (recorded as such), not a fitted quantity; `tilt_pix_var`, `τ_g`, `τ_cat` are defaults until fitted on training families.

## 10. Authorisations and decisions still required

`AUTHORIZATION.json` (from the template) with `primary_session_idle_confirmed: true` and the actions: `download_geocalib`, `download_kornia_target`, `download_groundingdino_sam2`, `inference_cpu`, `inference_mps`,
`foundation_weights_read`, `foundation_dense_pass`, `cpu_analysis`. Merge `runs/ledger_proposals.jsonl` into the shared ledger (owner/primary). Commit or snapshot the V6 working tree. Decide what to do if
GeoCalib's checkpoint is not weights-only loadable (the pilot stops; it never falls back to unsafe loading) or if `Sam2Model` cannot load the checkpoint.

## 11. How to run the launcher (real) and the mock rehearsal

```sh
source /Users/Shared/Code/Globals/globalEnv/bin/activate && cd DepthModelMax_Research/campaigns/v6_development_20261216/metric_evidence_review && export OMP_NUM_THREADS=1
python -B -m pilots.launch.sequence                                    # plan only (33 steps)
python -B -m pilots.launch.sequence --execute-all --skip T0            # REAL run: refuses without authorisation / while other V6 compute runs; resumes; stops at the first failure
# rehearsal with no network and no models (about a minute of single-core time):
python -B -m pilots.launch.mock_assets /tmp/mockroot && PILOTS_MOCK_ROOT=/tmp/mockroot python -B -m pilots.launch.sequence --execute-all --skip T0
python -B -m pytest -p no:cacheprovider -q pilots/tests                # the full synthetic suite
```
Mock mode is available only when `PILOTS_MOCK_ROOT` lies outside the research tree; it redirects every path and replaces every model, so it cannot reach the real campaign.

## 12. File index

`common/` numerics, conventions, reference re-solve, deployment/evaluation geometry, gate, exposure, units, records, **runtime, backends, stage, snapshot** · `pa/` consensus, focal pipeline, GeoCalib wrapper, drivers, evaluation ·
`pb/` size table + builder, priors, **folds**, audit, geometry/objects/fusion, detector/segmenter wrappers, glue, **stages**, driver · `pc/` cached Depth Pro 2 analysis, checkpoint selector ·
`launch/` preflight, **accounting**, fetch, downloads, sequence, dependency tools, **mock models/assets** · `smoke/` four prepared smoke tests (backend-agnostic) · `tests/` synthetic suite ·
`thresholds.json`, `DEPENDENCY_MANIFEST.json`, `AUTHORIZATION.template.json`, `runs/` (empty; real runs only).
