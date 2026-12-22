# S9 protocol (before new scores)

**Decision question:** Can a predictor change relative shape while preserving the original scene-scale readout, and transfer beyond historical residual headroom? This is a small-data mechanism screen, never a foundation-model training result.

## S9-01: archive audit and decomposition

- V5 diagnostic index, verified exclusion of the nine V6-locked ETH3D IDs before any sample access. Only exposed public diagnostic inputs are used. Historical results and new re-scoring stay separate.
- Raw metric AbsRel, RMSE, δ1 (`max(p/g,g/p)<1.25`), median-log alignment, optimal scale oracle, native coverage and boundary F1 (dense maps with trustworthy labeled support only). Depth convention: planar metres. Report U and K separately. Scene/group averages within each domain; descriptive paired bootstrap, equal-domain aggregate across five domains. Scene proxies identified. No GT-derived input to RGB inference.
- Use equal support for model comparisons. On published S7 results reuse their declared mask and report; on V5 archived samples intersect finite positive predictions. Isolate long-range log-depth ratio error and ordering from the scene scale, compare monotone depth-only/local held-block oracle and explore resolution-dependent complementarity. No FT checkpoints recovered.

## S9-02: learnability

- Fixed 8×12 grid; sample-level archived MoGe-2 ViT-L/B from D001, complete map estimates from their 192-wide archives. Original ViT-L encoder at 1,800 tokens, seeded projections to 48 channels plus coarser context; RGB colour/texture; baseline geometry/coordinates, and independent model disagreement as readout signals. No label-dependent feature selection or inference support. Fit only labels in eligible cells, preserve the original map's within-cell fine structure for residual readouts. Zero-spatial-mean log correction; original metric predictor unchanged.
- Train/evaluate scene-disjoint threefold stratified by domain and leave-one-family-out; DIODE indoor/outdoor held out together. V5 domains are exposed diagnostics; the latter estimates transfer of the *supervised probe*, not invisible pretraining.
- Keep baseline, depth/geometry controls, RGB, frozen features, and disagreement ablations; groups and images balanced, first bootstrap over paired groups. Constants/numerical controls have no learnable metric scale. No confirmation or final set from prior campaigns enters selection.
- A signal merits a new architecture screen if it reduces aligned error and wide pair-ratio error on the held-family aggregate, with a 95% paired interval excluding zero for at least one and no >3% raw AbsRel worsening. Report small effects even if they fail. A conditional graph-vs-direct screening experiment may be run on exposed diagnostics to distinguish representation/optimisation failure from linear-probe capacity.

## Resource limits

Current Mac only; one intensive process at a time, no new weight downloads, no paid compute. Initial features and intermediate arrays go under `DepthModelMax_Research/.scratch/research_reset_s9/`; stop near 9 GB process RSS or 18 GB sampled MPS driver allocation, no disabled memory guards. Small public-source access or a bounded public sample is permitted under the session brief; no new data source is eligible without provenance/terms and a frozen selection. Use the shared environment and leave it untouched.

## S9-03: fixed external diagnostic

Middlebury 2021 mobile stereo structured-light GT, [publisher use/publish permission with attribution](https://vision.middlebury.edu/stereo/data/): left view per scene, first numbered view of artroom, bandsaw, chess, ladder, pendulum, skates and traproom. Read only RGB, calibration and left disparity members through HTTP ranges. Use camera-axis depth `f·baseline/(d+doffs)` in metres. Boreas-RT [CC BY 4.0 public bucket](https://registry.opendata.aws/boreas/): one midpoint camera image and nearest Velodyne sweep for each of five official route classes (suburbs, industrial, skyway, tunnel east and farm), before inference. Use lidar poses for time compensation and a nearest-depth z-buffer. Dynamic objects can remain misregistered. Combined acquisition ceiling 125 MB. No known training exposure in MoGe-2 Table A.1; upstream and other model exposure unverified. This is an untouched small diagnostic, not a confirmation suite or test used to tune anything. One physical scene/route is one group. No earlier locked data used.

## S9-04 and S9-05: mechanisms screened after the linear results

Linear ridge failed even scene-disjoint. One nonlinear capacity check separates the predictor, the supervision and the representation. Match direct and edge decoders by using 48 direct or 24 edge hidden units, same projected ViT-L input with depth/position features, zero initial corrections, same batches, 64 AdamW updates per arm on CPU and seeds 251–253. A fixed graph of local and distant image-region pairs predicts antisymmetric residual log-depth ratios, then a differentiable least-squares projection reconciles cycles in a zero-mean gauge. Ablate pair supervision (`direct_pairs`, `graph_pairs`) and remove tokens (`graph_geometry`); no held cohort drives hyperparameter choice. Closed-form graph correctness is checked before every fit.

Separate hypothesis: add only the high spatial frequencies of the difference between two resolutions, excluding the donor's low-frequency shape and scale. The same-image resolution oracle and S7 boundary benefit justify the test. Use the 47 authorized paired frames, matched grid, Gaussian σ=3 mapped pixels as the primary readout and σ=1/6 sensitivity, both directions and both originals. No fitting; score both raw and aligned accuracy and edge F1. The held-family learned screen is a mechanism check; an implementation must improve raw as well as geometry, beyond equal-support native high-res and ordinary fine-tuning, before an architecture can advance.

## S9-06: original-decoder capacity check

After the graph and frequency screens failed the gate, reinitialize the original ViT-L point decoder twice per fold: ordinary scale-invariant dense Huber fine-tuning and the same with half the loss weight on distant log-depth ratios. This changes training, not inference; keep the encoder, original CLS scale head and mask fixed in both arms. 24 updates per arm, 600 tokens, seed 941, batch 1, identical group-balanced order and sample positions. Hold out all of DIODE in one fold, NYU in another; evaluate one frame per recorded group at the same 600-token budget with a common mask. Diagnostic and single-seed only. This is a controlled ordinary adaptation counterpart for the geometry objective, not a reproduction of S7's multicomponent FT.
