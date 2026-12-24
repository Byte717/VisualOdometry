## 4. Results

All changes are relative to T0 (ViT-B foundation, raw) on identical views and pixels; "U/K" as defined in §1; intervals are paired scene-group cluster bootstraps (300–1,000 resamples). Single seed unless stated. **Everything here is development evidence on repeatedly examined data.**

### 4.1 Controls on the five adequately sampled LOFO families (U; same views)
{{CONTROLS}}

### 4.2 Screening on two held-out folds (A: frozen encoder + dense decoder T2; B: + neck adapters T2b; C: LoRA T3; D: partial unfreeze T3u; offset-robust T2o/T3o; E/F: camera-aware T4, T4o, T5o)
{{T1}}
Reading: (i) every variant regresses on held-out ARKit by +18 % to +118 % (point estimate; the lower CI bound of every row is > 0), and all are worse than the constant (+6.1 %); (ii) adapting the encoder (T3, T3u) is no better than a frozen encoder with a dense decoder in-distribution (§4.5) and only moderately better held-out (ARKit +74…+78 % vs +110…+115 %); (iii) family-centred supervision is the only change that reduces the ARKit regression materially (T2 +110 → T2o +46; T3 +78 → T3o +18); (iv) camera-aware supervision makes held-out ARKit **worse** (T3o +18 → T4o +48 → T5o +35) and degrades aligned (geometry) error (+10 → +20 %); (v) on AV2 only T3o/T3u/T3 are statistically neutral. **Pre-registered consequence:** no arm is "promising" (needs U < 0, K ≤ +2 %, aligned ≤ +3 %, geometry ≤ +10 % on both folds), so the S3 rule (LOFO-5 for promising candidates) was not triggered; LOFO-5 was nevertheless run for T3 and T3o as an informational S3i (Addendum 3).

### 4.3 Seed reproducibility (T3o, three independent seeds, same data and subsets)
{{T2}}
Seed SD (2–3.5 pp) is small relative to the effects discussed; the ARKit regression and the small AV2 gain reproduce in every seed. (Only T3o was replicated; other arms are single-seed.)

### 4.4 Leave-one-family-out over the five adequate families (entire held-out families; 150 steps; seed 0) and gate G
Figure: `figures/fig_lofo_per_family.png` (data `fig_lofo_per_family.json`).

![LOFO](figures/fig_lofo_per_family.png)

{{T3-T3}}
{{T3-T3o}}
Gate criteria 6 (≥ 3 seeds) and 7 (ViT-L and FoundationGeo) apply only to candidates passing 1–5 and were not run. Catastrophic views (AbsRel > 1) are rare for T0 (0.06 %) and unchanged by either arm (T3 0.09 %, T3o 0.05 %); no invalid predictions or solver failures occurred (0 in all 40 runs). Worst-family regression: ARKit (+73.7 % T3, +19.1 % T3o). Against the **untrained ViT-L + FoundationGeo ensemble** (−25.7 % U, −21.4 % K vs ViT-B; composite 0.0959 / 0.0814), no adapted ViT-B model is competitive (best −3.9 % U).

### 4.5 Ordinary domain fine-tuning versus transferable metric representation
In-distribution (train bucket of all families → dev bucket, 150 steps):
{{T4}}
Direct comparison on the *same dev views* of each adequate family (in-distribution T3 vs the T3 LOFO model that never saw the family; `tables/decomposition_indist_vs_lofo.json`):
{{DECOMP}}
Interpretation: in-distribution gains are large for sensors where T0 is systematically biased and a learned positive offset is *correct* (SUN and TUM sensors: session-2 oracle log-scale +0.05…+0.12, TUM fr3 +0.45; kv2 −34 %, TUM units −37…−48 %, xtion −21 %) and nil for ARKit (+7 % even with ARKit in the fit set), where T0 is already calibrated (oracle +0.006). With the family held out, 61 % of the kv2 gain and 57 % of the realsense gain survive (consistent with a bias shared across SUN sensors — hypothesis, not separately tested), nothing survives for AV2/kv1/ARKit. The T2 (decoder on frozen features) and T3 (LoRA) in-distribution results coincide (−12.9 vs −13.2 %), so encoder adaptation adds no in-distribution or held-out *metric* capacity at this budget.

### 4.6 Controlled label consistency: within-SUN sensor holdouts and a dataset holdout
{{T5}}
With labelling style and capture pipeline held constant (fit on the other SUN RGB-D sensors only; 241–298 fit views) the held-out sensor results are not significantly better than T0 (kv2 −6.6 % T2 / +1.0 % T3; kv1 +6.9 / +8.0 %), and the known-camera regime regresses by +92 / +100 % on kv2 — the widest-field-of-view camera (69°; a focal extrapolation is a hypothesis, not tested here) — so consistent labelling alone does not make the mechanism transfer. Holding out all of SUN RGB-D (T3o, LODO) gives −1.4 % [−5.9, +3.0] over three adequate families, not better than the per-family constants (−1.8, −10, −6.8 %), with realsense +28 %. LODO for AV2/ARKit is identical to their LOFO folds (single-family datasets); TUM units are unresolved. LODO was not repeated for other arms (S5 rule not triggered).

### 4.7 What the adapted representation actually applies (diagnostic; ground truth used only to build y*, the AbsRel-optimal scalar of T0)
For each held-out view, a = median log ratio of the adapted depth to T0's (the correction actually applied) and y* the oracle. On ARKit: mean oracle y* = +0.008, mean applied +0.056 … +0.190 (T3o S4 / T2b); corr(a, y*) 0.12–0.21 (U) and −0.03…−0.08 (K) for the non-camera-aware arms, OLS slope of y* on a 0.2–0.3 (U). **The decoder is not reading metric scale from the image; it maps "close-range indoor scene" to a positive offset learned from SUN/TUM, which over-corrects ARKit** (the full table `T1` lists applied/oracle/corr per run; `results.csv` has the same columns for every run and regime). Removing the family-mean applied correction still leaves a harmful residual on ARKit (+0 … +24 %) and a helpful one on AV2 (−2 … −6 % for T3/T3o/T3u), consistent with session 2's finding that the information that does exist in the features is an intercept-contaminated, family-specific signal.

### 4.8 Geometry preservation (pretrained versus adapted representation)
{{T6}}
(Full-map metrics: all valid GT pixels, ≤ 12 dev views per family; T0 recomputed through the same code path.) In-distribution the adapted models preserve geometry (scalar-aligned AbsRel +0.1 %/+0.4 %, affine-aligned −2.1 %/−0.8 % for T3/T2) while the full-map raw AbsRel falls 16–17 % (U) and 9–12 % (K): the in-distribution gain is metric, not geometric. On held-out families, however, **metric changes are accompanied by geometry changes**: ARKit scalar-aligned +12.5–12.9 % and affine-aligned +9 %; the other families change ≤ 3.5 % (affine) except AV2 scalar-aligned +6–10 % (sparse LiDAR). Representation drift relative to the frozen foundation (monitor sets; neck relative MSE / cosine and median-removed log z-drift): T3 0.0009 / 0.0043, T3u 0.0023 / 0.0042, T2b 0.0002 / 0.0043 versus **camera-aware T4: 0.007 / 0.022** (all on monitor views of the fit families, first 12 views) — the distillation weight was constant, so the point-map loss pulled the encoder further from the pretrained features.

### 4.9 Camera-aware supervision, cross-view supervision and synthetic data
- *Explicit camera supervision (E, F):* L_pts (true-intrinsics point-map loss), L_cons (original/crop metric-depth consistency) and L_cam (auxiliary focal head). In K, L_pts+L_cons helped only on AV2 (T3 +17.8 % → T4 +3.4 %) and ARKit (+32 % → +26 %); in U they hurt both folds (T3 → T4: ARKit +78 → +118 %, AV2 +0.6 → +8.7 %; T3o → T4o +18 → +48 %, −1.5 → +9.6 %; T5o +35 %, +5.7 %). The auxiliary focal head reaches a monitor-set log-focal error of 0.054–0.064 vs the solver's 0.074–0.085 (not a held-out result, and it is not used for depth). Zoom (crop) consistency was already shown anti-equivariant for the pooled head (ITR-04a); here it was enforced as a loss and still did not improve U transfer.
- *Valid cross-view supervision with pose (G):* **not executable.** The cohort retains no extrinsics or trajectories (AV2 ego-poses/calibration, ARKit `.traj`, TUM `groundtruth.txt` were read only during acquisition); re-fetching AV2 calibration + poses is a small download but requires owner authorisation. The only physically valid paired observation available without pose is a crop (same camera centre, changed intrinsics), used in L_cons. *Do not conflate* with scale/translation-confounded pairs: a crop changes focal in normalised units while depth values are unchanged, so it is a recoverable intrinsic-only supervision; a dolly-zoom or global scene rescaling would be indistinguishable in the image and was not used.
- *Synthetic rendering with varied intrinsics/viewpoints/distances:* **not run.** There are no scene assets in the cohort and none may be downloaded; depth-image-based forward warping of the existing RGB-D would only re-use the same depth values (no new scale information) and creates disocclusion artefacts. A procedural renderer with visible metric cues would be a separate implementation and, per the owner's rule, a synthetic-only gain would not establish real-world generalisation. Judged not justified before the real-data mechanism shows any transfer.

### 4.10 Learning dynamics and scaling
Curves (data in `figures/curves_*.csv`, `monitor_*.json`): `figures/curves_S4_T3o_lofo_arkit_ipad_s0.png`, `curves_S1i_T3_indist_all_s0.png`, `curves_S1o_T3o_*`, `curves_S2_T4_*`, `curves_S1_T3u_*`, `curves_S1_*`.

![S4](figures/curves_S4_T3o_lofo_arkit_ipad_s0.png)

T3o 600 steps (4,800 images, 600 updates, effective batch 8; ARKit fold; monitor = scene groups of the fit families withheld from fitting): monitor unknown-camera AbsRel vs T0 −8 % (100), −7 % (200), −15 % (300), −16 % (400), −18 % (500), −16 % (600); known +4 … −5 %; aligned ≈ 0; relative geometry −2.6 %; **worst fit family** +9 % → +16 %; training metric loss 0.098 → 0.058; held-out ARKit (200 views): U +16.4 % [+5, +27], K +13 %, aligned +25 %, geometry +17 % — versus 150 steps (3 seeds) U +16.0 ± 3.5 %, K +6.6 ± 2.5 %, aligned +8–10 %. **Performance saturates on the fit families at ≈ 300–500 steps, the held-out family does not improve, and held-out K/geometry get worse (overfitting to the fit families/offsets).** 2,000–10,000-step runs were therefore not launched. Learning rate, gradient norms, update ratios and memory curves are in the figures and Appendix T7; the LR schedule differs from the 150-step runs (cosine over the run), so the comparison is indicative.

### 4.11 Larger-model transfer
Not run, per the owner's rule ("larger-model experiments require positive held-out evidence"): no ViT-B candidate showed positive held-out improvement beyond the constant control. A large-model smoke test would not constitute evidence and was not made.
