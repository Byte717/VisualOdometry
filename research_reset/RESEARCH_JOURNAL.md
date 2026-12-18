# Research journal — research_reset_20261218

## 2026-12-18 — session 1 (MacBook, Apple M5, 32 GB, torch 2.8.0, MPS)

### Context recovery
- Repository at `3f57a57`; one pre-existing uncommitted V6 test edit (not ours) left untouched. `DepthModelMax_Research/` untracked.
- V6/V7 reports exist only inside the closeout archive; extracted read-only to `.scratch/research_reset_20261218/v6v7_archive/` (253 MB). Read: V6 CURRENT_STATE, RESEARCH_JOURNAL, strategic review (§1–2, §4.7–5.3), generalisation report (§A), V7 proposal (§1), paper FINDINGS, V5 reconnaissance tables. Summary in PREVIOUS_RESEARCH_REVIEW.md; all prompt claims verified.
- Weights available locally: MoGe-2 ViT-L and ViT-B only (FoundationGeo, DP2 deleted at V6 closeout). Data: 200-image exposed cohort only. Decision: **no downloads** this session (prompt §10).
- Subagents not used (AGENTS.md: no additional paid agents without authorisation).

### Literature
- Fetched primary HTML sections for FoundationGeo, MoGe-2, MetricAnything, DA3 and abstracts for 14 papers; read MoGe-2 pinned source. Key facts: MoGe-2 scale = MLP(CLS) supervised by the detached alignment scale; FoundationGeo = DINOv3 + pixel scale field + ray correction, ablations at 5 % stratified subsets on 8×H20; DA3-Metric trained on DDAD (not zero-shot there); FoundationGeo lists "stronger coupling between global camera cues and local geometric refinement" as future work.

### H001 — historical cross-model error structure (CPU re-analysis of Lambda per-image records)
- HAMMER: log-scale errors correlate at median 0.84–0.85 across MoGe-2/3, UniDepthV2, DA3, Metric3D; median scaling removes 73–92 % of raw error. DDAD-K: correlation 0.36, scaling removes 11–16 %.
- All-member committee worse than best single model under K (+35 % |log-scale|), shape specialisation exists (UniDepthV2) but shape error is small.
- **Decision:** multi-teacher distillation (candidate C) not primary.

### E001 — MacBook diagnostics of MoGe-2 ViT-B/L on the 200-image cohort
- Reproduced V5 D001: ViT-L composite U 0.1184 (V5 0.1186), K 0.0997 (0.1000); per-image median |Δ| < 0.001. Adapter parity with MoGe-2 `forward`: exact (0.0).
- Scale share 38–75 %; far-range compression outdoors; focal underestimation correlates −0.37…−0.78 with y\*.
- **Hypothesis rejected:** relative-magnitude coupling (corr(y\*, log median z_rel) ≈ 0).
- **New finding:** 1.5× zoom changes metric depth on identical pixels by |Δ| 0.10 (ViT-L U) / 0.12 (ViT-B U); 0.06–0.07 with the true focal. Scale MLP responds −0.121, relative/shift pathway +0.069 (U) / +0.136 (K); anti-correlated but imperfect cancellation. Zoomed views have 50 % larger scale error.
- **Decision:** add candidate E (label-free zoom-consistency objective) to the screened set; keep A (GLX) and B (regional field) as architecture candidates; controls B1 (plain fine-tune) and B2 (parameter-matched local convs).

### Implementation
- `models/moge_adapter.py` (exact parity), `models/modules.py` (GLX, LocalControl, RegionalField, ModifiedMoGe), `data/interface.py`, `evaluation/metrics.py`, `experiments/screen.py`.
- MPS issues found and fixed: non-divisible adaptive pooling and antialiased-interpolation backward are unimplemented on MPS → integer avg-pool + bilinear.
- Tests: 28 pass (interface 7, modules 7, integration with real ViT-B weights 14).

### E010 — frozen-encoder screen, ViT-B, scene-held-out 5-fold (running)
- Arms B0, B1, B2, C1, C2, C2b, C3, C4; seed 0; 80 steps × 4 views; lr 1e-5 (pretrained decoder) / 1e-4 (new modules); cosine; clip 1.0.
- Pre-declared reading: this screen tests feasibility and mechanisms; differences < ~5 % on 40 test images per fold are not interpretable as accuracy evidence.

### E010 outcome (superseded) and two integrity findings
- E010 crashed with an MPS OOM in the C4 arm after 36 runs in one process ("other allocations" 35.5 GiB: allocator/graph-cache growth). 7 arms completed. Preliminary seed-0 reading: every added-module arm (B2, C1, C2, C2b) was *worse* than plain fine-tuning B1 in U (+2.3 … +4.3 %); C3 neutral raw, worse shape; partial C4 (1 fold, 52 images) −2.2 % U, zoom |Δ| −24 %.
- **Finding 1 (locked data):** 9 ETH3D cohort images belong to V6-locked scenes (delivery_area, terrace → confirm; pipes → final). They were used in E001 and E010. Disclosed in `manifests/LOCKED_PARTITION_DISCLOSURE.md`; loader now excludes them (191 images); E001 decision numbers recomputed (ViT-L composite U 0.1216, K 0.1012; zoom |Δ| 0.103 — conclusions unchanged); E010 superseded by E012.
- **Finding 2 (grouping):** the cohort is not one image per scene: DIODE-in and DIODE-out have 3 scenes each, ETH3D 10 (non-locked), KITTI 28, NYU 40. Folds are scene-disjoint by construction; the bootstrap was changed to resample scenes within domain. Effective sample size for DIODE is 3 clusters.
- E012 launched: one process per (arm, seed, fold); scene5: B0; B1 & C4 × 3 seeds; B1L (equal-compute control, 2× steps), B2, C1 × seed 0; LODO: B1, C4 seed 0.

### Pre-registered reading of E012 (written 14:10, before any E012 training result was seen)
- C4 (zoom-consistency objective) counts as **locally supported** only if all hold: (i) held-out zoom |Δ| reduced by ≥ 20 % vs B1 in each of the 3 seeds; (ii) scene5 composite raw AbsRel (U) mean over seeds ≤ B1 and the seed-pooled upper 95 % bound ≤ +1 %; (iii) not worse than the equal-compute control B1L; (iv) LODO composite (U) not worse than B1 by more than 2 %; (v) median-aligned/oracle-shape AbsRel not worse than B1 by more than 2 %.
- An architecture arm (B2, C1) counts as locally supported only if it beats B1 (U, CI excluding 0) **and** C1 beats B2.
- Whatever the outcome, these are 191 exposed images with 3-cluster DIODE domains: support means "worth a GPU pilot", not "improves metric depth".

### Upstream MoGe-2 training config retrieved
- `configs/upstream_moge2_train_v2.json` (microsoft/MoGe @ 74fbce05, sha256 e913609f…): 24 datasets (weights match Table A.1), label types A/B/C with different loss sets, metric_scale_loss weight 0.1, AdamW lr 1e-4 (head) / 1e-5 (backbone), warm-up 1k–2k, StepLR 25k ×0.5, 50k low-resolution steps, area 0.25–1 MP, aspect 0.5–2, **FOV-crop augmentation (relative FOV 0.5–1.0 for most datasets)**. MoGe-2 is therefore zoom-inconsistent *despite* independent zoom augmentation: a paired consistency signal is not implied by augmentation.

### E012 results (60 runs, 0 failures; 191 images)
- B1 composite U 0.1315/0.1326/0.1311 (3 seeds). C4 −0.5/−0.6/+0.2 % vs B1 (CIs include 0); paired zoom |Δ| −1.2…−1.7 %. B1L (2× steps) +3.6 %; B2 +1.9 %; C1 GLX +5.7 % [+2.4, +10.3]. LODO: C4 −0.2 % [−0.9, +0.5].
- Pre-registered reading: **C4 not supported** (fails the ≥ 20 % zoom criterion); **architecture arms not supported**.
- Correction: the E010 "−24 % zoom |Δ|" for C4 was an unpaired comparison of one partial fold with B1's all-fold mean (paired: 0.102 vs 0.104). The analysis script now reports paired zoom deltas.

### E013 / E014 (investigating the null result)
- Frozen encoder, weights 0/0.5/5/50: held-out |Δ| 0.114/0.113/0.108/0.104; train-pair |Δ| 0.166/0.160/0.142/0.128; held-out AbsRel 0.166/0.166/0.170/0.187 → objective only partly optimisable, mostly removes the mean bias, costs accuracy.
- Last 4 ViT-B blocks trained (encoder 1e-6 + warm-up; an encoder lr of 1e-5 without warm-up broke the model in 3 steps, 0.173 → 0.271): weights 0/0.5/5 → train-pair |Δ| 0.162/0.148/0.115 (−29 %), held-out |Δ| 0.114/0.110/0.102, held-out AbsRel 0.175/0.182/0.180 (worse).
- Interpretation: the zoom inconsistency is learnable when the encoder adapts, but 140 exposed images cannot show an accuracy benefit; the direction needs a diverse-data test, preceded by a cheap check that other frontier models share the failure.

### Decision and closeout
- Conclusion **A. NOT READY**; next experiment E020 (camera-consistency audit of FoundationGeo, UniDepthV2, MetricAnything, DA3-Metric; inference only; needs download approval) with a pre-registered gate (FINAL_RECOMMENDATION.md §20).
- E011 overhead: all modules ≤ 1.9 M params (≤ 0.6 % of ViT-L), ≤ 1 % MPS latency.
- Scratch deleted (≈ 3.2 GB peak); ledger written; 32 tests pass.
