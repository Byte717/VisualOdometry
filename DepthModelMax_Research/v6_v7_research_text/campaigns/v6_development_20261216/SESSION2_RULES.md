# SESSION 2 RULES — v6_development_20261216 (started 2026-12-17)

Repository rules `/AGENTS.md` and session-1 `RULES.md` remain in force. Experiment id prefix: **V6S2-xx** (session 1 used V601–V616; never overwritten).
Session-2 artefacts live under `session2/` (experiments, manifests, logs, figures, tables, checkpoints) plus the shared campaign files
(CURRENT_STATE.md, NEXT_EXPERIMENTS.md, RESEARCH_JOURNAL.md, results.csv, events.jsonl, download_ledger.json). Report: `V6_GENERALIZATION_REPORT.md`.

## User prompt (full, as given)

# DepthModelMax V6 — Session 2: Universal Generalization and Final Architecture Validation

Continue the existing DepthModelMax V6 research campaign inside VisualOdometry. The objective is to transform the successful in-domain V6 calibration
system into a robust, cross-domain metric depth estimator capable of competing with frontier models. Do not redesign V6 from scratch. Preserve and build
upon the demonstrated mechanism. This is an autonomous implementation, data acquisition, training and experimental evaluation task. Produce actual
numerical results.

## 1. Read existing campaign state
Read AGENTS.md; campaign RULES.md; V6_DEVELOPMENT_REPORT.md; CURRENT_STATE.md; NEXT_EXPERIMENTS.md; RESEARCH_JOURNAL.md; results.csv and relevant tables.
Reuse the existing V6 implementation, retained foundation weights, head checkpoints, dataset manifests and caches. Existing source commit: f78008a.
Preserve all previous results and checkpoints.

## 2. Established findings
Unknown-camera development results: MoGe-2 ViT-B 0.1337 → 0.1017; ViT-L 0.1027 → 0.0827; FoundationGeo-1.1 0.1004 → 0.0893; ViT-L with additional camera
estimation 0.0804; untrained ViT-L + FoundationGeo ensemble 0.0909; V6-calibrated ensemble 0.0815. Independent confirmation reproduced the scale-head
improvements. However leave-one-domain-out performance is mixed or negative. ViT-L improves only one of six reported held-out units. Holding out Kinect v2
increases error by 35.4 % with estimated intrinsics and 20.8 % even with true intrinsics. Therefore camera estimation error alone cannot explain the
generalization failure. Data diversity is a strongly supported research direction, but the causal effect of camera diversity has not been isolated from
dataset identity, scene content, supervision quality or image count. Increasing head capacity from ~16k to 1.3M parameters produces little benefit. Five
training epochs already recover most of the in-domain gain. Regional attention, distributional estimation, uncertainty gating, crop-zoom augmentation and
foundation-scale-head fine-tuning have not demonstrated sufficient benefit. Do not repeat these experiments without a new, explicitly justified hypothesis.

## 3. Machine and storage constraints
Apple M5 MacBook, 32 GiB. Every independent Python invocation must activate `source /Users/Shared/Code/Globals/globalEnv/bin/activate`. Do not upgrade
Python, PyTorch or existing major shared dependencies. Campaign-local dependency directories allowed if compatible with AGENTS.md. One compute-intensive
workload at a time. MPS for foundation inference, CPU for cached-head training where advantageous. Local training explicitly authorized. No paid cloud /
remote GPU. No Git push. Do not modify historical V2–V5 implementations or archived evidence. Cumulative download ledger currently 6,270,793,862 bytes;
remaining 23,729,206,138 bytes — verify from the ledger first. Cumulative downloads and peak additional temporary storage must both stay < 30,000,000,000
bytes (prefer 25 GB working ceiling). Retain compact reusable caches/checkpoints; delete disposable campaign-owned data only after results and provenance
are verified.

## 4. Persistent research records
Continue using the existing V6 campaign directory. Create a separate session-2 instruction and report file. Unique experiment ids (V617… or V6S2).
Do not overwrite V601–V616. Maintain CURRENT_STATE.md, NEXT_EXPERIMENTS.md, RESEARCH_JOURNAL.md, results.csv, events.jsonl, download_ledger.json, source and
dataset manifests, training and evaluation logs, per-image and per-domain results, checkpoint hashes. Record progress incrementally, support resumption
after context compaction. Keep LLM context use efficient; aggregate with local scripts.

## 5. Reconcile the previous report before further training
Audit the exact meaning of the reported seed-mean results. Some reported individual-seed improvements do not arithmetically match the aggregate labeled
seedmean. Determine whether it represents prediction ensembling, averaging log-scale corrections, or averaging metrics. Report these separately. Reconcile
the total training bucket size, actual fitting subset and validation subset for each experiment. Audit all feature inputs for ground-truth dependence; in
particular distinguish statistics computed from predicted validity masks from statistics computed using ground-truth masks. Verify deployment never requires
ground-truth depth, dataset identity, privileged scene labels or ground-truth intrinsics in unknown-camera mode. Check normalization, PCA, clipping ranges,
preprocessing and feature standardization for split leakage. Verify deployable-wrapper parity. Correct reporting errors transparently without altering
historical results.

## 6. Expand the training population
Acquire substantially more diverse real metric-depth training data. Candidates: ARKitScenes (official selective download of raw intrinsics assets),
DIML/CVL RGB-D, TUM RGB-D, ScanNet++ (authorised access only — do not bypass; document for the owner), other legitimate public datasets with calibrated
cameras and reliable metric depth. Check licences and actual accessibility before downloading. Do not acquire datasets solely to increase nominal camera
count. Prioritise independent variation in physical camera family, lens/FOV, indoor/outdoor, scene depth range, object scale, resolution, lighting, depth
sensor/supervision modality, viewpoint, geographic/architectural setting. Target ≥10 additional genuinely distinct camera families where feasible, ≥30
independent scene groups per family; 3,000–8,000 additional carefully selected views if budgets permit (targets, not permission to fabricate diversity).
Do not count near-identical Argoverse camera slots, repeated recalibrations or digital crops as independent families. Aim for ≥4 additional datasets or
substantially different capture populations. Prefer data where different cameras observe similar environments or similar cameras observe different
environments. Before acquisition construct a cost-benefit table (bytes, scenes, camera families, depth quality, licensing, expected value).

## 7. Data correctness and evaluation partitions
For every new source verify depth units; planar z vs Euclidean range; RGB-depth registration; projection model; intrinsic scaling/cropping; lens distortion;
sparse/invalid masks; temporal synchronisation; scene grouping; GT noise/confidence. Verify representative examples independently (a reasonable model
prediction does not prove GT decoding). Partition by dataset, physical camera family, scene and sequence before fitting. Audit exact/near duplicates,
repeated locations, known benchmark clones. Previously exposed V5 benchmark images remain diagnostic only. Keep previous confirmation results as historical
evidence; do not reuse that confirmation partition for ranking new variants. Establish new independent confirmation and locked final partitions before
evaluating new candidates. Do not access the locked final partition during this session.

## 8. Measure the current head on new domains before retraining (mandatory)
Evaluate unchanged session-1 checkpoints on newly acquired development domains before training on any images from them. Compare unmodified foundation,
existing V6 head, existing constant calibration, untrained ViT-L + FoundationGeo ensemble. Record per-camera and per-dataset AbsRel; predicted vs oracle
correction; sign agreement; residual scale bias; fraction improved; worst cases; correlation between features and correction error. Known and unknown
camera separately. Do not confuse with performance after adding the new domains to training.

## 9. Determine why generalization fails
Controlled feature and data ablations: A geometry statistics only; B pooled visual features only; C geometry + pooled; D camera statistics only; E geometry +
visual excluding explicit focal information; F geometry normalised by physically meaningful camera quantities; G alternative feature normalisation. Matched
training data, seeds, capacities. Measure how easily camera family and dataset identity can be predicted from each feature representation (diagnostic only).
Within-domain vs between-domain relationships between features and oracle scale targets. Where possible separate: same environment/different camera; same
camera/different environment; different camera/different environment; similar FOV/different sensor; different FOV/similar scene type. Compare known-K and
unknown-K transfer. Investigate why the known-camera Kinect-v2 regression remains large (label quality, depth range, sparse masks, geometry statistics).
Do not assume all errors are caused by focal length.

## 10. Train domain-robust scale estimators
Preserve D6(u) = D0(u) exp(y_hat). Baseline: existing pixel AbsRel objective + oracle-scale auxiliary supervision. Compare R0 ordinary ERM; R1 scene-balanced
sampling/loss weighting; R2 dataset-balanced; R3 camera-family-balanced; R4 worst-group / group-DRO-style, L = mean_j(L_j) + lambda max_j(L_j), also with
normalisation by each group's original foundation error (train-only statistics; must not reward damaging easy domains); R5 simulated domain-holdout /
episodic training with internal held-out groups inside the training partition. Compare all against the unchanged session-1 MLP. Capacity ≈ 235k–302k
initially. ViT-B first; transfer informative recipes to ViT-L and FoundationGeo. ≥3 seeds for important comparisons, 5 for the final prototype recipe where
feasible. Report negatives honestly.

## 11. Controlled diversity scaling
Separate sample count, scene diversity, camera-family diversity, dataset diversity. Fixed image count with few/many scenes, few/many camera families,
few/many datasets, repeated sampling and matched budgets; then fixed diversity with increasing sample count. Measure in-domain and unseen-domain
performance. Scaling curves vs images, scenes, camera families, datasets; raw AbsRel; worst-family regression; fraction of oracle headroom; cross-domain
transfer. Do not extrapolate in-domain curves to universal generalization.

## 12. Complementary foundations
Evaluate ViT-L alone, FoundationGeo alone, untrained geometric-mean ensemble, V6 correction applied independently to each, V6 applied after ensemble fusion,
a simple fixed shrinkage toward the ensemble. Identical new-domain and held-out-family splits; compare error complementarity across unseen environments.
Do not discard a two-model system for cost. Do not assume the ensemble improves generalisation until measured.

## 13. Full-map metrics and geometry preservation
Evaluate strongest candidates on actual full valid depth maps: AbsRel, SqRel, RMSE, MAE, δ1/2/3, median- and optimal-scalar-aligned AbsRel, depth bias,
boundary accuracy, normal error where reliable, invalid prediction rate, catastrophic failure statistics, runtime and memory. Verify numerically that
positive global scale preserves pairwise depth ratios. For camera-adjusted/spatially adjusted outputs measure geometric change explicitly. Compare sampled-pixel
and full-map rankings; investigate discrepancies. Run native recommended inference configurations for strongest feasible foundations on a representative new
development subset; separate matched-resolution and native-resolution comparisons.

## 14. Pre-register the generalisation gate
Before training the expanded candidate set, persist protocol and acceptance criteria. Evaluate leave-one-dataset-out and leave-one-physical-camera-family-out.
Do not count overlapping aggregate units (e.g. all SUN RGB-D and its sensors) as independent camera-family observations. Report uncertainty. Proposed minimum
development gate: ≥70 % of adequately sampled held-out families improve; no adequately sampled family with point regression > 5 %; ≥10 % aggregate raw AbsRel
improvement on the predeclared unseen-domain evaluation; paired scene-cluster CIs support aggregate improvement; full-map geometry preserved or improved; no
material increase in invalid predictions/catastrophic failures; reproduce across seeds; improvement exceeds simple constant calibration; strong results on
ViT-L and FoundationGeo, not only ViT-B. Report uncertainty around non-regression requirements; a point regression < 5 % is not statistical non-inferiority —
distinguish. Underpowered families → "unresolved", not omitted. Choose candidates with development results only. Use a fresh confirmation set once, after
freezing. Do not access the locked final set. Do not repeatedly adjust the gate after observing failures.

## 15. Optional additional work
Only if the robust scale mechanism passes: investigate remaining oracle headroom (scale+shift or low-complexity spatial field), only if scale is stable,
oracle ladder shows headroom, spatial variant improves full-map geometry, and transfers. Do not simply repeat regional offsets. Distributional estimation and
uncertainty gating remain optional extensions.

## 16. Final architecture decision
Rank surviving candidates by: 1 unseen-domain metric accuracy; 2 worst-domain performance; 3 full-map geometric accuracy; 4 failure robustness; 5 confirmation
results; 6 frontier competitiveness; 7 computational cost. Keep ViT-L and FoundationGeo as candidates until evidence establishes a preference. Do not select
FoundationGeo solely for its better unmodified baseline or permissive licence. Report licensing separately. A large final training campaign should only be
recommended if the gate passes and scaling curves show more diverse data likely improves the selected model.

## 17. Required report
`DepthModelMax_Research/campaigns/v6_development_20261216/V6_GENERALIZATION_REPORT.md` with sections A–R: A executive summary with measurements; B previous-report
reconciliation and leakage audit; C new dataset/camera/scene diversity; D zero-shot transfer of the original checkpoints to new domains; E root-cause analysis;
F feature ablations; G domain-robust training comparisons; H diversity and sample-count scaling curves; I leave-one-camera-family-out; J leave-one-dataset-out;
K complementary foundations/ensembles; L full-map, geometry, native-resolution; M selected architecture and checkpoint identities; N gate pass/fail; O whether
a major final campaign is justified; P remaining frontier benchmarks, data requirements, blockers; Q download and storage accounting; R recommended exact next
steps. Preserve per-family and per-image results. Figures with underlying numerical data. Do not invent measurements, licences, datasets or successes.

## 18. Completion policy
Work autonomously through acquisition, implementation, training and numerical evaluation. Do not stop after a plan. If datasets are inaccessible continue
with the best legitimate alternatives. Do not repeat unsuccessful experiments without a new hypothesis. If the gate fails, report it and identify whether the
next intervention should involve data, supervision, features or architecture. No paid GPU. The objective: decide whether V6 is ready for its final major
training campaign using evidence that genuinely measures generalisation. Begin immediately.
