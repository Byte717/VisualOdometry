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

## 2026-12-19 — session 2

### Preregistration of E021 and E022 (written before either was run; frozen models, no training, no tuning)
- **E021 representation probe (for P1, layer-separated fusion).** Question: does MoGe-2's projection-and-sum of tapped ViT layers discard geometric information that separate layers carry? Frozen ViT-B, 191 non-locked images, 1,200 tokens, targets per 14×14 token cell from GT: relative log-depth (cell median minus image mean), GT surface normal (dense-GT domains), discontinuity indicator (cell log-depth range > 0.1). Ridge probes, scene5 folds, held-out scores. Feature sets: summed map (what the neck sees), concat of tapped layers {5, 11}, concat {2, 5, 8, 11}, and a control: random projection of concat {2, 5, 8, 11} to 768 dims (same width as the sum). **Rule:** P1 mechanistically supported if concat {2, 5, 8, 11} beats the summed map by ≥ 0.05 held-out R² on relative log-depth or ≥ 1° normal error, AND the 768-dim random projection keeps ≥ half of that gain. Linear probes bound linear information only; a negative result does not refute an end-to-end mechanism.
- **E022 geometry consistency (for P2, normal-guided refinement).** Question: do MoGe-2's normal-head predictions contain geometry its point map does not express? On dense-GT images (NYU, DIODE-in, DIODE-out, ETH3D), angular error vs GT normals of (a) the normal head and (b) normals of the predicted point map; then a training-free refinement (gate 1, image-edge-aware fixed weights, 3 iterations). **Rule:** P2 mechanistically supported if (a) is ≥ 3° better than (b) AND the training-free refinement reduces (b)'s error by ≥ 1° without raising oracle-scalar AbsRel by > 1 %.

### E020 (camera-consistency audit) — protocol and results so far
- Downloads (ledger `manifests/download_ledger_s2.json`): FoundationGeo-1.1 (verified against the V6 checksum), DA3METRIC-LARGE and MetricAnything student_pointmap (verified against Hugging Face LFS SHA-256); sources FoundationGeo @ 66cf2588 (+ archived py39 patch), Depth-Anything-3 @ 3d835ec; four small wheels into a scratch `--target` (shared environment untouched). Cumulative 3.98 GB of 7 GB.
- Protocol upgrades over session 1: exact native-pixel correspondence; zoom view = native crop → resize (K updated by the interface); interpolation control B_k (same FoV, same degradation); no-upsampling subset; U and K separate; locked scenes removed from the index before loading.
- FoundationGeo parity with V6's per-image record on this cohort: K within 0.3 %, U within ~3 % (FoundationGeo's own solver vs MoGe's).
- k = 1.5: FoundationGeo |Δ| 0.149 (U) / 0.083 (K), scale error +52 % / +24 %; MoGe-2 ViT-L 0.105 / 0.063 (+54 % / +26 %); ViT-B 0.126 / 0.070; DA3-Metric (K only) 0.070, scale error +12 %. Interpolation controls 0.004–0.015. Stop rule (FG < 0.04) not triggered; proceed rule not yet met (FG only; DA3 fails the +25 % criterion) → MetricAnything audited next, as authorised.
- Mechanisms: MoGe-2 scale MLP −0.12 vs relative +0.05…+0.14 (imperfect cancellation); FoundationGeo scale field nearly zoom-invariant (−0.017) with the relative pathway following the under-responding focal (U); DA3 scale term exactly +log k by construction, canonical depth −0.385.

### E021 / E022 (preregistered) — both NOT supported
- E021: summed MoGe-2 map is the best linear representation (R² 0.878 vs 0.864 for 4 separate layers; normals 14.6° vs 16.3°) → P1 lacks its mechanistic motivation.
- E022: normal head 3.0° better than point-map normals, but training-free propagation −0.1° and shape +2.9 % → P2 not supported in training-free form.

### Training infrastructure
- Upstream MoGe training modules import unmodified via `training/compat.py` (PEP 563 import hook; ParamSpec/Concatenate/Unpack, EllipsisType/NoneType shims; stub `pipeline`). Two bugs found in my own code during validation: infinite retry on all-invalid batches (now raises after 50) and test-level RNG sharing between trainers in one process. CPU backward is not bitwise deterministic multithreaded (grad-norm 7th digit); resume is bitwise exact single-threaded.

### E020 completed; decision
- MetricAnything (U, 1.5×): |Δ| 0.107, scale error +45 % → **proceed rule met** (FoundationGeo + MetricAnything). UniDepthV2 then audited for the architecture question: |Δ| 0.218 (U), 0.121 (K); focal follows 37 % of the zoom → camera-module transplant not supported. Downloads stopped at 5.44 GB.
- P3 coupling check (existing records): α·log(f̂/f_ref) removes ≤ 0.015 of |Δ| → not supported.
- Interpretation: all U-capable models' focal estimates under-respond (37–89 %) although MoGe-2 trains with FoV crops → part of the inconsistency is focal/scale ambiguity; K removes the systematic part.
- Decision: architecture modules A (not ready); pipeline + zoom-consistency objective B (Stages 0–3, ≤ 35 GPU-h); no large-scale training. 54 tests pass.

## 2026-12-19 - session 3: training-infrastructure validation

### Scope and boundaries (set before work, RULES.md)
Goal: a trustworthy training pipeline, not new research. No literature review, no residual analysis, no new architecture. Download rule adopted before any download: openly licensed, login-free, form-free sources only, range requests, 1 GB cap; agreement-gated datasets stop at the boundary. No GPU host reachable (no `Host` entries in the SSH config; no connection attempted); cloud not authorised.

### Environment
Isolated venv in campaign scratch (python 3.9.6) reading the shared torch read-only via `.pth`. accelerate 1.10.1, h5py 3.14.0, OpenEXR 3.5.2 wheels (4.5 MB) and the MoGe `pipeline` package from source (MIT). `compat.install()` now prefers the real `pipeline` package. Shared environment verified unmodified.

### Real data
- Licences read: Hypersim CC BY-SA 3.0 (public CDN, no click-through); TartanAir **BSD-3-Clause** per the Hugging Face card (session-2 note "CC BY 4.0" corrected); IRS OneDrive-only, data terms unstated; ARKitScenes Apple licence ("use constitutes acceptance"); Taskonomy downloader requires `--agree`; Argoverse 2 terms of use. The last four were not touched.
- Range-request reader (`data/remote_zip.py`, persistent byte budget, tested): 41.9 MB fetched in total.
- Findings that synthetic fixtures could not give: Hypersim stores RANGE (float16), NaN = no-hit; **tilt-shift scene ai_037_002 has a 61 x 73 px principal-point offset and 0.53 deg virtual rotation** (naive 886.81-pinhole treatment: 2 % median / 5 % max planar-depth error); **Hypersim GT normals are back-facing for 47 % of pixels in one frame** (upstream's depth-derived normals avoid this); TartanAir sky is a 16128 m float16 sentinel (needs a rule; ours: -> +inf); float16 depth makes far-range normals noisy; TartanAir principal point is at the image centre (319.5, 239.5).
- The first version of my 3D-consistency check gave errors up to 0.6 on flipped draws: my bug (flipped columns must be un-flipped before back-projection), not the pipeline's. Upstream's target intrinsics always have cx = cy = 0.5 (the augmentation moves the principal point by rotating the camera), so flips are exact. After the fix: 48/48 draws <= 9.5e-4.

### Pipeline validation
- First upstream-vs-port run: data batches identical but first-step loss differed by 0.25 % (0.19468 vs 0.19419). Cause: the upstream losses draw random local patches from torch/Python global RNGs and upstream re-seeds (`set_seed(seed + step)`) after model construction; the port seeded before it. After `Trainer.reseed()`: bitwise equality (losses, params, EMA, AdamW state, scheduler) over 2 steps with accumulation 2 and gradient checkpointing, for both the published and a unit lr schedule.
- First MPS run: `SIGSEGV` inside MPSGraph from `torch.multinomial` in the upstream local loss (crash report inspected: `encodeConstantOp`); reproduced at step 0 on one batch; model forward/backward and AdamW on MPS are fine. Decision: do not edit upstream; run the loss on CPU for MPS (`loss_device`). Consequence: MPS timings are loss-bound and are not GPU proxies.
- First MPS resume test: `TypeError: RNG state must be a torch.ByteTensor` (resume loaded the checkpoint with `map_location=<device>`). Would have broken the first GPU resume. Fixed + regression test.
- First MPS resume equivalence criterion (1e-4 absolute) failed spuriously: Adam amplifies kernel non-determinism (straight-vs-straight floor 4.6e-4). Replaced by a measured floor.
- Sanity learning on MPS first crashed again (my eval helper called the loss on MPS); fixed by using the trainer's loss device.
- A 40-step sanity run on 12 real frames reduces the training loss (engineering only).

### Costs
- Exact FLOPs by FlopCounterMode: ViT-B 0.50/0.98/1.46 TFLOP, ViT-L 1.08/2.12/3.17 TFLOP per image forward at 1,200/2,400/3,600 tokens; decoder = 47 % of ViT-B forward at 1,200 tokens.
- MacBook step profile: loss = 60-72 % of a ViT-B step (CPU loss). Zoom term costs ~1.08x on CPU, B1x 2x.
- A GPU number cannot be produced without a GPU: reported a scenario bracket (m = 1.5/3/8) and the MacBook figures as upper bounds. **The E-test as proposed (8 x 5k x 16) does not fit 30 GPU-h on RTX 3090/4080 even optimistically (39-53 h), nor on an A100 beyond the optimistic scenario (12 / 32 / 160 h).**
- Found a probable mis-transcription in V5_RECONNAISSANCE.md (line 792: "2.38 s per step at batch 8 on 3090" is the 2.38 GiB VRAM value of the table at line 500); not used.
- Lambda list price read for the cloud proposal: A100 PCIe 40 GB $1.99/h (not provisioned).

### Independence
INDEPENDENCE_AUDIT.md: four distinct levels (images / scenes / cameras / families); only the family level can be argued from published lists; the pilot's training data are inside MoGe-2's own mixture.

### Decision
Architecture A (not ready; not disproven - taxonomy in FINAL_RECOMMENDATION section 4); pipeline: correct on CPU/MPS, CUDA open; data 2/6; pilot Stages 2-3 not authorised; Stage 0-1 launcher prepared and dry-run on the Mac (detach + status verified).

## 2026-12-20 - session 4: pre-GPU preparation

### Decisions recorded first
Owner (via the question tool): accepts ARKitScenes (Apple), Argoverse 2 (CC BY-NC-SA + ToU), Taskonomy (EULA) licences; Taskonomy via direct public URLs without the name/email form; IRS will be downloaded manually (OneDrive: anonymous API returns `unauthenticated`, browser page 403 to scripts; no mirror). Allowance 2 GB (used ~0.33 GB). No Docker daemon on the Mac: no container build, no Linux execution.

### Dataset tool
- Official sources read: ARKitScenes `download_data.py` (public Apple CDN; `upsampling` zips of 12-30 MB with 1920x1440 wide RGB + highres depth; intrinsics only in the RAW `wide_intrinsics.zip`, 5 KB); Argoverse 2 (anonymous S3 over HTTPS; per-file access; images "provided in an undistorted format"); Taskonomy (`datasets.epfl.ch` tars with Range support, md5 list; omnitools' clickwrap POSTs name/email to a Google Form - not used); IRS (OneDrive only).
- Written: `prep/` (net: resumable/budgeted/checksummed range + file downloads, tar prefix indexing; per-dataset modules; CLI with plan/run/verify/manifest/status/validate, shards, watchdog). Sample run: 5 datasets, 35 frames, ~180 MB incl. directories; independent checks against MoGe-2 (FoV/scale), plane tests, upstream augmentation 3D consistency, ARKit rotation exactness.
- Bugs/findings: first ARKit augmentation check returned relative error 999 -> published `depth_unit: 0.001` applied to our metre labels (forced 1); 43 % of ARKit videos are sideways (rotated upright, exact); raw sparse/holey labels need `only_known` masks (else unknown pixels are taught as valid); Taskonomy tar member order differs per modality (prefix intersection, per-view FoV); my edge-alignment statistic is weak on sparse/real labels (reported as such); a stalled connection hung the tool twice (watchdog added; not reproducible).
- Pilot plan (listing only): ~47 GB download / ~15 GB prepared for 30k frames over five datasets.

### Training/deployment
- Verified that the vendored MoGe tree is byte-identical to microsoft/MoGe @ 74fbce05 and utils3d_moge to @ 62f09d58 (session 2 had listed the upstream status as unverified); `pipeline` @ 1c51139 is what MoGe pins. Weights: official repos moved to `microsoft/moge-2-*`; local checkpoints have the same sha256; licence CC BY-NC-SA 4.0.
- CUDA failure-point review of upstream source found three gaps in the port: process flags (cuDNN SDP off etc.), EMA/autocast ordering, and the synchronous loader. Also found: B0 evaluated in fp32 against bf16 arms; the B1x second loader was not checkpointed (misaligned views after resume). All fixed with tests; parity with upstream re-verified bitwise.
- Built: `training/{preflight,run_experiment,analysis,monitor}.py`, `evaluation/dev_eval.py`, `configs/experiment_E1.json`, `deploy/*`. CPU checks: preflight quick mode passes (B1 9.2 s, B1x 18.4 s = 2.0x, E 10.0 s per step at global batch 2), runner smoke: SIGTERM checkpoint + resume at step 2, budget stop at the cumulative cap and refusal on rerun, futility abort, gate analysis on synthetic data (real improvement detected, null rejected).
- Linux resolution: `pip install --dry-run --report --platform manylinux_2_28_x86_64 --python-version 3.10 --only-binary=:all:` resolves 51 pinned packages; torch 2.8.0 / torchvision 0.23.0 cu126 and cu128 wheels exist (HEAD). Markers are evaluated on the host, so torch's nvidia-* pins are not in the lock (they come with the wheel).

### Decision
NOT ready to rent a GPU for training yet: stage data on CPU first; then startup check (~$0.5) and E1 under an explicit cap.
