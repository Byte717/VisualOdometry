# Ideas from X31 (lens: benchmark truth conventions: units, axis/ray, crops, masks)
Cycle 1, 2026-12-25 01:14 EST, after X31's result (DIODE truth = axis depth, γ .0008 [.0006, .0009]). Token-lean (RULES §10): one idea filed, the rest killed in one line each. Nothing here has been computed.

### X31-I1. Framing jitter: how much of a model's DIODE size error changes when only the framing changes? (X15's pure turns, stored errors, CPU only)
- **Question:** For two photos of one scan, 20° apart with the same centre and the same truth convention (now verified), what share of each model's photo-to-photo spread of e is pure re-framing, and is it shared across unlike models?
- **Definitions:**
  - e_m(p): the stored per-photo error of model m (`results/dimed_errors/errors_44runs.npz`; camera unknown, raw, whole photo, MoGe-protocol cut; all 771 DIODE photos present, names match X15).
  - For each of X31's 551 truth-checked pairs: Δ_m = e_m(B) − e_m(A).
  - **Framing variance** F_m = ½·mean(Δ_m²).
  - **W_m** = the mean within-scan variance of e. **Framing share** φ_m = F_m / W_m.
  - **Sharing:** the median Spearman correlation of Δ across the 28 pairs of the 8 models.
- **Why new:**
  - R18 put 62–80% of the oracle log-scale variance between views of one scene (`knowledge/older_generations.md` l.64), but views there differ in position and scan. Pure turns hold position, scene and truth fixed, and X31 has now shown the truth is exact axis depth with the right lens. So Δ can only be the model's reaction to framing.
  - OBJECTIVES-3 splits the within-place spread into lens and size. VO-3 measures within-clip jitter without truth on moving video. Neither isolates framing at a fixed centre.
  - It is the per-model, exact-geometry face of the crop findings (X16/X17/X22: the cut changes conclusions).
- **Decision it would change:**
  - The c_place story on DIODE: a large shared framing share means DIODE's error is view content, not place. Then a small share of "shared place error" claims rests on DIODE.
  - The VO track: pooling n views from one spot cuts only F, so this bounds what multi-view pooling can buy on DIODE.
  - X18/X12: if Δ is shared across unlike models, then what is in the frame (sky or ground share, near content) drives size. That is a cue a test-time method could use.
- **Cheapest decisive test** (Mac CPU, minutes, [E]):
  - Marks, per model, with 95% ranges from 10,000 scene redraws:
    - "framing matters": φ ≥ .5 with lower end ≥ .25;
    - "framing small": upper end ≤ .2;
    - otherwise in between.
    - Sharing: "shared" if the median correlation is ≥ .5; "model noise" if ≤ .2 (permutation control: Δ re-paired within scans).
  - Positive controls:
    - add N(0, .05) to e of every B view; F must rise by .00125 ± 10%;
    - plant a Δ shared by all models (the same draw added to all); the sharing mark must say "shared".
  - Also printed: sideways vs tilt pairs (tilt changes the sky/ground share most).
- **Cost:** 0 GPU, 0 GB, < .1 CPU h on the Mac, about 1.5 agent h; one reviewer. Nothing owner-only. Needs X31's `pairs.csv` (committed) and the local npz.
- **Odds:** framing matters 35%, framing small 35%, in between 30%; shared given matters 60%. **EV:** a clean view-versus-place number on any benchmark, for minutes of CPU, that sharpens or limits the c_place claim on DIODE.

### Killed by the filter (one line each)
- **Prediction-side axis/ray (is each model's output z or range?):** every wrapper takes z (`code/models.py:46,68`, UniK3D `points[2]`), and DIMED's MoGe-2 is reproduced to corr .9999 (X16). The odds are too low for a GPU run.
- **Makers' DIODE `*_depth.npy` vs MoGe's copy (rest of CK §4 #6):** it needs 2.77 GB and only annotates old archive rows (D139: not edited). X31's program would run on it unchanged, if the archive ever matters.
- **Depth-vs-photo shift on DIODE:** X31 already bounds it. A 6 px shift gives γ −.025 (REVIEW.md), but the measured γ is .0008 with residual .0002. Other sets belong to CK #11 (scout).
- **DIODE global scale or units (X31's blind spot):** FARO laser; a ruler could only confirm it, so no decision value. Rulers for NYUv2 and HAMMER are already ML-2 and X28-I1.
- **Scored-mask ablation (MoGe's border removal, drop_max_depth, sky):** it needs per-pixel maps (GPU). The whole-photo median e barely moves under small mask changes, and crops are covered by X16/X17/X23.

---
**Team lead triage (2026-12-25 01:14 EST):** X31-I1 is PARKED with OBJECTIVES-3 and VO-3, the within-place family; rerank the three together if the VO track opens. X31b goes first. Kill list: accepted.
