# V6S2 PRE-REGISTRATION (written 2026-12-17 before any new-domain feature extraction, before any training on new domains, before any robust-training run)

## Units
* dataset: av2, sunrgbd, arkitscenes, tum (new). 
* **physical camera family** (the independent unit for held-out-family claims): `av2_ring` (all Argoverse ring cameras count ONCE), `sun_kv1`, `sun_kv2`, `sun_realsense`, `sun_xtion`, `arkit_ipad`, and TUM units `tum_fr1`, `tum_fr2` (Kinect v1 units), `tum_fr3` (Xtion). SUN RGB-D as a whole is NOT a family; it is only used as a dataset unit in leave-one-dataset-out.
* scene group = Argoverse log; SUN capture-session proxy; ARKitScenes `visit_id`; TUM sequence. Group is the bootstrap cluster.
* **adequately sampled** held-out family: >= 20 independent scene groups with >= 1 view each in the evaluation set. Fewer -> reported, labelled **unresolved**, excluded from the pass fractions but listed.

## Partitions (hash rule `v6split1`, unchanged; sha256(dataset:group) mod 100: <60 train, <80 dev, <90 confirm, >=90 final)
* `final` is never fetched, cached or evaluated in this session.
* The session-1 AV2/SUN `confirm` buckets are historical evidence and are NOT used for ranking.
* New `confirm` = confirm-hash groups of the NEW datasets (ARKitScenes, TUM) ONLY, fetched once, evaluated once for the frozen candidate; never used to rank.
* Candidate ranking uses only the development evaluations below.
* Leave-one-family-out (LOFO) / leave-one-dataset-out (LODO) evaluation set for a held-out unit = all train+dev bucket views of that unit (none is used for fitting that fold; scene groups disjoint by construction). Training for the fold uses only train-bucket views of the remaining units; early-stopping groups are drawn from the training units' groups.

## Metrics / aggregation
* View-level AbsRel at the 2048 cached sampled GT pixels (sampled-pixel protocol; full-map metrics on a dev subset later). Protocol: **unknown intrinsics (U)** is the primary regime; known intrinsics (K) reported separately. Raw (no alignment).
* Per-family relative change r_f = AbsRel_model / AbsRel_foundation - 1. Primary aggregate = exp(mean_f log(1 + r_f)) - 1 over adequately sampled held-out families (geometric-mean ratio; each family weight 1).
* Uncertainty: scene-group cluster bootstrap (2000 resamples, within-family clusters, paired model/baseline), 95 % percentile intervals. Aggregate CI resamples clusters within every family.
* Constant-calibration comparator: the training-fold constant log-scale minimising pixel AbsRel (same fold, same data).

## Development gate G (asked for by the owner; frozen now, not to be adjusted after seeing failures)
1. >= 70 % of adequately sampled held-out families improve (r_f < 0).  
2. No adequately sampled held-out family with a point-estimated regression > +5 %.  (Separately reported: families whose 95 % CI upper bound is < +5 % are "statistically non-inferior"; others "point-estimate pass only".)
3. Aggregate improvement >= 10 % (aggregate r <= -0.10) with the cluster-bootstrap 95 % interval excluding 0.
4. Improvement exceeds the constant calibration (paired aggregate vs constant, CI excludes 0 in favour of the model).
5. Full-map geometry metrics preserved or improved; invalid-prediction rate and catastrophic-failure rate (AbsRel > 1 images) not materially increased (> +1 pp absolute counts as material).
6. Reproduces across >= 3 seeds (the sign and gate verdict of every seed; 5 seeds for the final prototype recipe).
7. The result holds for ViT-L AND FoundationGeo, not only ViT-B.
Everything not measured is reported as not measured. A gate with any criterion failed is FAIL; underpowered families are listed as unresolved.

## Experiments executed under this protocol (ids V6S2-xx)
02 data acquisition + decoding verification; 03 zero-shot transfer of the unchanged session-1 checkpoints to new-domain DEV data (before any training on them); 04 root-cause (feature ablations A-G, identity decodability, within/between-domain relations, Kinect-v2 investigation); 05 robust training R0-R5 (ViT-B first, 3 seeds); 06 diversity/sample-count scaling; 07 LOFO + LODO of the selected recipes; 08 complementary foundations; 09 full-map metrics / geometry / native resolution; 10 one-shot confirmation for the frozen candidate.
Ranking among candidates: (1) LOFO aggregate r (primary), (2) worst adequately sampled family r, tie-break by seeds' dispersion. Selected on ViT-B first, transferred to ViT-L and FoundationGeo unchanged (no per-foundation retuning beyond what is stated).
