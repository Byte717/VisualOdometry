# RULES — campaign v6_development_20261216

Repository rules: `/AGENTS.md` (read first, remains in force). This file stores the user's full campaign prompt (verbatim in substance;
headings and numbered sections preserved) plus campaign-specific operating rules at the end.

---
# DepthModelMax V6 — Implementation, Frontier Benchmarking and Experimental Validation

You are the lead machine learning researcher and engineer responsible for the final major version of DepthModelMax.
Work inside the VisualOdometry repository. Objective: a scientifically defensible V6 architecture capable of matching or exceeding frontier
single-image monocular metric depth models. Accuracy, robustness and generalization are primary; efficiency is secondary.
This is an implementation and experimental execution task, not another static investigation.

## 1. Read existing research
AGENTS.md; V5_RECONNAISSANCE.md; DepthModelMax_Research/campaigns/v5_macos_20261216/INVESTIGATION_REPORT.md; that campaign's CURRENT_STATE.md and
NEXT_EXPERIMENTS.md; relevant scripts/tests/results. Do not repeat the previous investigation. It established: working CPU/MPS inference for five
checkpoints; 63 passing tests; five-domain 200-image diagnostic evaluation; reproduction of archived KITTI measurements; a constrained geometric
solver; closed-form optimal scalar calculations; a selection module separating development and confirmation. Preserve and reuse this infrastructure.

## 2. Established scientific findings (starting evidence)
MoGe-2 ViT-L five-domain composite: raw unknown-camera AbsRel 0.1186; raw known-camera 0.1000; median-aligned unknown 0.0454; AbsRel-optimal scalar
oracle 0.0417 (~65% of composite error removable by an ideal global scale; oracle headroom, not deployable accuracy). V5 adaptations gave practically no
relative geometry improvement; V5 decoder raised unknown-camera composite AbsRel to 0.1263. Global heads correlate ~-0.06 / -0.10 with the required
correction (uninformative, small, often wrong-signed). The KITTI decoder head worsened all 40 images. Estimated focal is a major source of scale error
(esp. DIODE); focal-to-depth elasticity 0.74-0.87. True intrinsics remove most DIODE scale bias but not KITTI's. Pooled feature probes failed to show
useful cross-domain scale prediction. Only 200 images / five dataset-camera settings (important limitation). Relative-error SmoothL1 is not the
principal cause of V5's failure; do not replace the loss indiscriminately. More tokens is not a demonstrated solution. Distributional prediction is
theoretically useful but not shown to improve image-conditioned accuracy. The earlier uncertainty gate did not beat always-correct. No archived
local-correction weights exist. All previous benchmark cohorts are exposed: diagnostic only.

## 3. Runtime and research constraints
Apple M5 MacBook, 32 GiB. Every Python invocation: `source /Users/Shared/Code/Globals/globalEnv/bin/activate`. No new venv; no upgrading Python/PyTorch/
major deps. Reuse the backend and pinned-source import mechanism. MPS where supported, CPU where appropriate. Start FP32, batch 1. One intensive
workload at a time. No paid cloud / remote GPU. No credentials or unrelated personal files. No remote git push. Do not modify V2-V4 or archived Lambda
evidence. Additive V6 modules and tested wrappers. Prior investigation downloaded 2,437,784,663 bytes; cumulative new-download limit 30,000,000,000
bytes across the local campaign (~27.56 GB remaining, subject to ledger verification). Peak temporary storage < 30 GB, preferably < 25 GB; count
weights, archives, extracted files, caches. Delete disposable data after verifying experimental records unless a documented later experiment needs it.
Do not delete pre-existing user data.

## 4. Persistent V6 structure
depthModelMax/v6/ ; DepthModelMax_Research/campaigns/v6_development_20261216/ with RULES.md, CURRENT_STATE.md, RESEARCH_JOURNAL.md, NEXT_EXPERIMENTS.md,
results.csv, events.jsonl, download_ledger.json, experiments/, manifests/, figures/, logs/, checkpoints/, session_reports/. Experiment ids V601, V602, ...
Record exact commands, source identities, dataset identities, configuration, model hashes, seeds, numerical results, failures, runtime. Persist
incrementally. Do not dump large files into context. Session must be resumable after context compaction.

## 5. Select the strongest feasible foundation
Do not assume MoGe-2 remains the foundation. Investigate the frontier of single-image metric depth as of Dec 2026; verify official repositories, paper
identities, releases, weights, licences, requirements. Candidates: MoGe-2 ViT-L, newer verified MoGe releases, Depth Anything 3 metric, UniDepth
successors, Depth Pro successors, FoundationGeo if verified, others. Do not assume a named successor exists. Check feasibility before downloading; reuse
cached weights; prioritise strong metric accuracy, relative geometry and accessible internal spatial features. Selectively benchmark the most promising
additional models within budget. For Python 3.9/MPS-incompatible models investigate source-only compatibility, otherwise document the blocker. Do not
disrupt the shared environment. Compare on identical images, masks, depth conventions, camera protocols. Maintain (1) matched-resolution comparison and
(2) native recommended inference configuration when feasible; separate results. The 200-image cohort is historical diagnostics only; do not choose the
final candidate from it.

## 6. Oracle ladder
For each executable foundation: (1) unmodified raw depth; (2) true-camera reconstruction where supported; (3) optimal positive global scalar; (4) optimal
positive scale plus depth shift subject to positive depth; (5) inverse-depth affine alignment when meaningful; (6) low-resolution spatial correction
oracle with strong regularisation and fixed complexity. Diagnostic upper bounds only. Account for increasing flexibility; use separate support and
evaluation pixels where appropriate. Measure raw AbsRel, aligned AbsRel, boundary quality, failure rates, depth-dependent residuals. Identify the
strongest geometry and which correction family has enough headroom to compete with the best raw metric model. R = (E0 - Ef)/(E0 - Eo): fraction of
available aggregate oracle improvement required to match competitor f (E0 baseline, Ef competitor, Eo oracle). R > 1: global scale alone insufficient.
Same aggregation for all terms. Oracle != learnable performance.

## 7. New training evidence
Before training any V6 model construct a new dataset manifest. Investigate selective access to datasets with real indoor and outdoor metric depth,
calibrated intrinsics, diverse focal lengths/camera models, multiple independent scenes, different scale distributions. Candidates: Argoverse 2, TUM
RGB-D, ARKitScenes, others. Verify licences, sizes, permitted usage; do not bypass registration/authorisation. Prefer small subsets from many scenes over
thousands of consecutive frames. Targets: >= 20 distinct camera/intrinsic settings if feasible; >= 100 independent training scenes indoor+outdoor;
initial training cohort ~1,000-3,000 images; more diversity if cheap. Research targets, not permission to fabricate. Record achieved diversity.
Distinguish physical camera identity, lens settings, effective intrinsics, synthetic camera transformations. Split by scene/sequence/location/known
duplication before fitting parameters. Separate training, development/ranking, independent confirmation, locked final. Where possible include held-out
camera families and leave-one-domain-out. Do not use the locked final cohort in this campaign. Confirmation never ranks. Audit synthetic clones, frame
adjacency, scene overlap. Distinguish new-to-project from known-unseen-by-pretraining (pretraining exposure may be unknown). If a sufficiently diverse
new cohort cannot be obtained, continue with synthetic correctness tests and explicitly exploratory experiments; do not claim generalization.

## 8. Camera-aware geometry module
V6 geometry adapter. For MoGe, integrate the feasibility-constrained solver as an explicitly configurable alternative; do not assume it improves
accuracy. Verify healthy-case parity, difficult synthetic cases, degenerate geometry, positive depths, numerical stability. Camera recovery module: use
supplied intrinsics; otherwise estimate normalised focal, HFOV/VFOV, focal uncertainty, principal point where justified. Log-focal parameterisation
with finite bounds. Compare A original geometric focal estimator; B simple learned FOV head on frozen pooled features; C spatial-feature camera
estimator; D independent pretrained camera estimator if accessible; E combinations of geometric and learned focal evidence; F true-camera oracle. No
dataset label as a deployable estimator. Train with explicit camera supervision; evaluate on held-out cameras and scenes; measure the effect on actual
depth accuracy. Camera-consistency supervision with mathematically correct crops/resizing: transform intrinsics accordingly (scene depth unchanged
under crop/resize; focal in normalised coordinates changes under crop). Every transformation of a scene stays in its partition. Synthetic camera
transformations supplement but do not substitute for real camera diversity.

## 9. Residual metric scale recovery
D0 baseline metric depth, g ground truth, s positive global scale, D6 = s D0. s* = weighted median of g/D0 with weights D0/g (valid positive depth, actual GT
mask). Also median log correction, log-L2 optimum, others. No GT-derived quantity at inference. Hierarchy: V6-S0 controls (identity; training-only
constant; simple geometry-statistics regression; V5 scale head as historical control; domain-informed prior as privileged diagnostic only). V6-S1
camera-aware deterministic predictor (intrinsics, availability/uncertainty, base metric scale, focal estimate, geometric shift, depth statistics,
geometric validity statistics, frozen visual features); metric-consistent loss + auxiliary; compare against linear and ridge before claiming a neural net
is needed. V6-S2 regional metric evidence: compact grid of spatial features; compare global mean pooling, learned attention pooling, regional
deterministic evidence, reliability-weighted aggregation, optional independent semantic features, optional complementary metric predictions from another
foundation. No hard-coded universal object sizes. Use independent models only where complementary evidence is demonstrated; do not build an expensive
ensemble without testing complementarity. Cache compact spatial features; avoid enormous activation caches. Determine whether regional evidence beats the
global pooled baseline on scene-disjoint and held-out-domain scale prediction.

## 10. Distributional metric recovery
After informative deterministic baselines (or as a small matched comparison). y = log(s) as a predictive distribution: deterministic scalar; Gaussian
location+uncertainty; discrete distribution over log-scale bins; regional distributions with learned aggregation. Bin support from training data only (the
previous diagnostic had ~11.5% of targets outside +-0.25 and 0.5% outside +-0.7: motivation only). Readouts: mode, median, expected log scale, expected
multiplicative scale, metric-optimal decision. Scale-only AbsRel optimum: median of the distribution reweighted by exp(-y_j); equivalently minimise
sum_j P_j |s exp(-y_j) - 1|. Not necessarily optimal for pixel-level AbsRel; where feasible approximate expected full-image pixel risk and compare. Proper
scoring (NLL / cross-entropy). Evaluate calibration, coverage, uncertainty quality, actual metric accuracy. Do not claim conditional multimodality from
pooled-dataset multimodality. Regional evidence is correlated; do not multiply probabilities under unjustified independence; compare learned aggregation
with reliability-weighted mixture. Determine whether distributions add information or reproduce the training prior.

## 11. Risk-aware correction
D6 = D0 exp(alpha delta), alpha in [0,1]; alpha = 0 reproduces the baseline. Compare always correcting, fixed shrinkage, learned shrinkage, calibrated
confidence-based correction, predicted expected improvement, identity fallback. |mean|/std thresholding not assumed optimal (previously did not help).
Prefer predicting expected benefit/risk when data suffice. Risk-vs-coverage and actual errors on every image including fallbacks. No non-degradation
guarantees claimed.

## 12. Optional spatial geometry correction
Only if the oracle ladder and aligned-error measurements show global scaling insufficient. D6 = D0 exp(delta + C(u)); separate global/local supervision;
low-frequency and edge-aware residual fields before unconstrained decoding; explicit centering convention (identifiability); account for sparse GT masks;
no GT mask at deployment. Evaluate raw metric, aligned geometry, relative depth ratios, boundary accuracy, normals where reliable, residual magnitude,
invalid predictions. Identity-initialised residuals. No expensive decoder/backbone fine-tuning unless a controlled development experiment shows a
meaningful improvement over the frozen alternative; if adapting a decoder, include geometry-preservation constraints.

## 13. Methodology
Every candidate vs its unmodified foundation, simpler deterministic calibration, relevant V5 models, strongest executable competing models. Matched data and
protocols. Record raw AbsRel, SqRel, RMSE, MAE, delta accuracies, aligned AbsRel, scale bias, boundary metrics, invalid-prediction rate, per-image results,
runtime. For scale predictors: correlation with oracle, residual log-scale RMSE, sign agreement, correction amplitude, fraction of images improved,
worst-domain behaviour, fraction of available oracle improvement recovered. Known-camera and unknown-camera. Held-out cameras/scenes/domains where data
permits. Scene-clustered paired confidence intervals. No ranking on confirmation or final. Use the existing selection module. >= 3 seeds when feasible.
Prefer the most informative comparisons over a massive hyperparameter search.

## 14. Execution sequence and gates
Gate A runtime and foundations (verify infra, integrate constrained solver, benchmark stronger foundations, extend oracle ladder). Gate B new evidence
(acquire diverse train/dev data, audit overlap and camera diversity, extract/cache features). Gate C camera recovery. Gate D deterministic scale
recovery (global vs regional; generalisation across scenes/domains). Gate E distributional and risk-aware (if informative evidence; compare to matched
deterministic). Gate F spatial correction (only if needed and justified by the ladder). Gate G prototype selection by development results only; preserve
negative results; no large-scale final training. If deterministic scale prediction stays ineffective, investigate stronger features, complementary model
evidence and data diversity before expanding the head. Do not declare scale recovery impossible after one failed small head; do not train hundreds of
variants of an uninformative architecture.

## 15. Success criteria
Match/beat the best comparable frontier models; improving MoGe-2 alone is insufficient. Local prototype targets: measurable improvement over the
unmodified foundation on new development scenes; >= 10% relative composite raw AbsRel improvement (initial ambitious target); no substantial individual-
domain regression; relative geometry preserved/improved; no increased invalid rate; better image-level scale predictability; transfer across camera
settings; improvement beyond constant/prior calibration. Proposed development gates, not guaranteed. Quantify the remaining improvement to match the
strongest competitor. Distinguish statistical non-inferiority from failure to detect a difference. No SOTA claims from small exposed cohorts.

## 16. Final report
`V6_DEVELOPMENT_REPORT.md` with sections A-P: A executive summary + actual new numbers; B frontier availability + matched benchmarks; C foundation
selection + complete oracle ladder; D data acquisition, camera/scene diversity, split integrity; E constrained solver + regression results; F camera
estimation; G deterministic scale recovery; H regional + independent evidence; I distributional + uncertainty (if justified); J spatial correction (if
justified); K complete comparison of prototypes with foundations and competitors; L hypotheses succeeded/failed/unresolved; M recommended final V6
architecture with equations and source files; N proposed future GPU training configuration (estimates vs measurements); O remaining gap to frontier;
P limitations, blockers, source changes, storage accounting. Concise machine-readable results and plots; checkpoint hashes, configs, per-image records,
source identities. Update CURRENT_STATE.md and NEXT_EXPERIMENTS.md. Do not invent measurements; do not present an oracle as achieved performance.

## 17. Completion
Sustained autonomous execution. Do not stop after a plan or empty modules. Implement, test, acquire appropriate data, train bounded prototypes, produce
actual numbers. If a blocker stops one branch, continue with feasible experiments and document it. Explicit runtime and workload limits.

## 18. Progressive model training and scaling authorization
Explicitly authorised: acquire appropriate training data and train smaller V6 variants locally (not restricted to inference/analysis/frozen linear
regression). Goal: establish whether the complete V6 learning mechanism works before a large final campaign.
A. Data: real and synthetic metric depth where justified; cumulative 30 GB download and 30 GB peak temporary limits incl. the previous campaign; diverse
scenes/cameras over redundant frames; initial 1,000-3,000 training images, expand if selective acquisition permits; maintain train/dev/confirmation/
locked-final partitions; no training on previously exposed evaluation images or their known clones; preserve manifests, sample ids, licences, results
before deleting temporary data.
B. V6-Small: MoGe-2 ViT-B foundation initially (or a stronger compact foundation if justified); tests the proposed mechanisms: explicit camera
estimation; feasibility-constrained reconstruction; camera-aware scale recovery; regional visual evidence; reliability-weighted aggregation;
distributional scale; risk-aware correction; spatial residual correction if supported. Introduce incrementally and measure independent contributions.
Frozen foundations + trainable auxiliary modules first; lightweight spatial encoders, attention, calibration heads, camera heads, residual decoders;
bounded selective fine-tuning only with a scientific reason, compared with frozen, with explicit geometry preservation.
C. Progression: Stage 1 sanity training on ~100-300 images (learns intended quantities, gradients behave, numerically stable). Stage 2 ~1,000-3,000
images, measure on independent dev scenes and cameras. Stage 3 expanded diversity only if earlier stages show meaningful improvements; do not scale
merely because the architecture fails — investigate. Strongest candidates: multiple seeds. Record training/validation curves, gradient statistics, memory,
runtime, checkpoint identities, numbers.
D. Transfer: if V6-Small helps, instantiate the same core on MoGe-2 ViT-L or a stronger compatible foundation (frozen first). Same mathematical mechanism.
Evaluate scale prediction on both sizes, camera estimation transfer, regional evidence, distributional benefits, persistence when geometry is stronger,
whether fraction of oracle improvement recovered rises/falls with foundation quality. Report relative improvement over each model's own foundation and
absolute accuracy. A method improving ViT-B but harming ViT-L is not ready for frontier-scale training.
E. Accuracy-first: no artificial parameter cap; smaller models validate hypotheses; every component must demonstrate value in controlled comparison.
F. Learning/scaling diagnostics: relate training set size, #scenes, #cameras, trainable params, foundation size, steps to dev accuracy, held-out-camera and
held-out-domain accuracy, fraction of oracle recovered. Learning curves and scaling plots; distinguish insufficient data / capacity / optimisation
failure / overfitting / uninformative features. No extrapolation to guaranteed large-model performance.
G. Gates before recommending a major GPU campaign: (1) learns meaningful camera or metric information; (2) beats constant and deterministic calibration
controls; (3) persists across independent dev scenes; (4) transfers between small and larger foundations; (5) relative geometry preserved/improved;
(6) no concealed domain regressions; (7) stable across seeds; (8) sufficient measured and theoretical headroom. Target >= 10% relative raw AbsRel
improvement over the corresponding foundation without substantial domain regressions (initial research gate).
H. Final training proposal: foundation, architecture, trainable/frozen parts, parameter counts, datasets and diversity, objectives and loss weights,
batch/accumulation, LR/schedules, GPU memory, duration and cost with assumptions, checkpointing/recovery, evaluation schedule, early termination, risks;
based on actual small-model and larger-prototype measurements. Preserve the strongest unmodified foundation as a reproducible fallback.
Authorisation supersedes earlier interpretations prohibiting local training; all other safety, storage, reproducibility and integrity constraints remain.
At completion report the V6_DEVELOPMENT_REPORT.md path, strongest actual prototype results, remaining accuracy gap, unresolved blockers.

---
# Campaign-specific operating rules (added by the agent)
- Scratch root: DepthModelMax_Research/.scratch/v6_development_20261216/. All new downloads/caches/features go there; HF/TORCH/XDG caches redirected there.
- Download accounting: this campaign's `download_ledger.json` starts with the V5 campaign's 2,437,784,663 bytes as `carried_over` (not re-downloaded).
- Exposed (diagnostic-only): KITTI, GSO, HAMMER, DDAD, iBims-1, ETH3D, NYU (train+test), DIODE, Hypersim, Virtual KITTI 2, TartanAir.
- V5 campaign directory is read-only except documented accounting; V5 `src/` helpers may be imported (read-only).
