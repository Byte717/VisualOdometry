# Local experiment report (MacBook, Apple M5, 32 GB; torch 2.8.0; MPS fp32)

All numbers are **new MacBook measurements** on exposed diagnostic data unless marked otherwise. They establish implementation feasibility and probe mechanisms; **they are not evidence of improved metric depth on unseen data.** Locked-partition handling: `manifests/LOCKED_PARTITION_DISCLOSURE.md` (9 ETH3D images in V6-locked scenes excluded; 191 images used).

## 1. Experiment index
| ID | Question | Status | Records |
|---|---|---|---|
| H001 | Error structure across 7 frontier models (historical Lambda per-image records) | done | `experiments/H001_historical_crossmodel/` |
| E001 | MoGe-2 ViT-B/L diagnostics, reproduction, zoom consistency, coupling test | done | `experiments/E001_foundation_diagnostics/` |
| E000 | Harness smoke | done | `experiments/E000_smoke/` |
| E010 | First frozen-encoder screen (200 images incl. 9 locked; crashed: MPS OOM in arm C4) | **superseded** | `experiments/E010_screen_vitb/` |
| E011 | Parameter and inference overhead | done | `experiments/E011_overhead/` |
| E012 | Frozen-encoder screen, 191 images, scene-held-out 5-fold (+ LODO) | done (60 runs, 0 failures) | `experiments/E012_screen_vitb/` |
| E013 | Zoom-consistency dose-response, frozen encoder | done | `experiments/E013_zc_dose/` |
| E014 | Zoom-consistency, end-to-end (last 4 ViT-B blocks trained) | done | `experiments/E014_e2e_zc/` |

## 2. Implementation tests (feasibility) — 32 automated tests pass
`python -m pytest research_reset/tests` (interface 7, modules 7, losses 4, real-weight integration 14):
- tensor shapes, square and very non-square inputs (KITTI 192 × 636), two token budgets (600, 1,200);
- **exact** reproduction of pretrained MoGe-2 predictions at initialisation for every variant (base, local, GLX, GLX-no-scale, GLX-one-way, regional field) with the real ViT-B checkpoint;
- gradient flow: zero-initialised projections receive gradients at step 0; all module parameters after one step; decoder receives gradients;
- finite outputs and gradients; bf16 autocast forward; deterministic under fixed seeds; checkpoint save/restore (weight-only) reproduces outputs bit-exactly; train/eval mode agreement;
- valid-pixel masking (loss unchanged when invalid GT pixels are corrupted); positive depth at valid pixels;
- planar/range conversion, crop/flip/resize/zoom intrinsics bookkeeping, group k-fold integrity, locked-scene exclusion;
- zoom-consistency loss: zero for a consistent model, correct log gap for an inconsistent one, gradient isolation in asymmetric mode.
Adapter parity with MoGe-2's own `forward`: max |Δ| = 0.0. MPS limitations found: non-divisible adaptive pooling and antialiased-interpolation backward are not implemented (worked around).

## 3. Harness (E012)
Frozen MoGe-2 ViT-B encoder (features cached at 1,200 tokens for original, h-flip, 1.25× and 1.5× central zoom views); trainable neck + points head + scale MLP (+ module); loss L_shape + L_scale + 0.5 L_metric (MoGe-2-style decoupled global terms; ARCHITECTURE/`screen.py` docstring); AdamW, lr 1e-5 pretrained / 1e-4 new, cosine, clip 1.0, 80 steps × 4 views; one process per run. Folds: scene-disjoint 5-fold stratified by domain (fold sizes 49/49/49/22/22 because DIODE-in/out have only 3 scenes each); LODO = leave one domain out. Bootstrap: scenes resampled within domain (4,000 draws). Composite = geometric mean of the 5 domain means. Pre-registered reading: RESEARCH_JOURNAL.md (written before results).

## 4. Results — E012 scene-held-out (191 images; raw AbsRel; U = unknown intrinsics)
| Arm | Seeds | Composite U | Composite K | Oracle-scalar (shape) U | vs B1, U [95 % CI] | Paired zoom \|Δ\| vs B1 | Added params |
|---|---|---|---|---|---|---|---|
| B0 pretrained | — | 0.1420 | 0.1322 | 0.0488 | +8.0 % [+1.1, +17.1] | −3.3 % | 0 |
| **B1 fine-tune** | 0, 1, 2 | **0.1315 / 0.1326 / 0.1311** | 0.1285 / 0.1291 / 0.1281 | 0.0496 / 0.0497 / 0.0493 | — | — | 0 |
| B1L (2× steps, equal compute for C4) | 0 | 0.1362 | 0.1287 | 0.0492 | +3.6 % [+0.5, +6.0] | −1.4 % | 0 |
| B2 param-matched local convs | 0 | 0.1340 | 0.1307 | 0.0497 | +1.9 % [−0.2, +3.9] | +0.7 % | 1.75 M |
| C1 GLX (exchange + scale readout) | 0 | 0.1390 | 0.1290 | 0.0494 | **+5.7 % [+2.4, +10.3]** | −1.4 % | 1.71 M |
| C4 zoom-consistency (sym, w = 0.5) | 0, 1, 2 | 0.1308 / 0.1319 / 0.1314 | 0.1275 / 0.1280 / 0.1282 | 0.0492 / 0.0494 / 0.0491 | −0.5 % / −0.6 % / +0.2 % (CIs include 0) | −1.2 / −1.3 / −1.7 % | 0 |

LODO (seed 0): B1 0.1382 (U) / 0.1390 (K); C4 0.1379 / 0.1384; C4 vs B1 −0.2 % [−0.9, +0.5]; paired zoom |Δ| unchanged.

Per-domain behaviour of plain fine-tuning (B1 vs B0, seed 0): KITTI improves strongly (B0 is 54 % worse than B1) while ETH3D gets worse (B0 13.6 % better than B1) — the familiar in-distribution offset learning (compare V4-A1: KITTI −33 %, ETH3D +115 %). Figures: `figures/fig_E012_screen_vitb_scene5_comparison.png`, `..._loss_curves.png`, `fig_E012_screen_vitb_lodo_*`.

**Reading (against the pre-registered rule).**
- Architecture arms: **not supported.** GLX (C1) is worse than plain fine-tuning (+5.7 %, CI excludes 0) and worse than the parameter-matched local control B2 (+1.9 %). Extra capacity at the encoder–neck interface hurts on small data; nothing indicates benefit from global exchange.
- C4: **not supported.** Accuracy change −0.3 % (seed mean; all CIs include 0), zoom |Δ| reduction 1.2–1.7 % (criterion ≥ 20 %). It does not beat B1L by an informative margin (B1L itself is worse than B1: longer fine-tuning on 140 images overfits).
- Superseded E010 (seed 0, 200 images) had shown the same ordering (B2 +2.3 %, C1 +4.3 %, C2 +2.7 %, C2b +4.0 %, C3 regional field +0.7 % raw / +4.4 % shape). An apparent "−24 % zoom |Δ|" for C4 in E010 was a **reporting artifact** (one partial fold compared with B1's all-fold mean); paired on the same fold it was 0.102 vs 0.104. The analysis now reports paired zoom deltas only.

## 5. Mechanism checks of the zoom-consistency objective (E013, E014; scene5 fold 0, seed 0)
| Setting | Weight | Held-out AbsRel U | Held-out \|Δ\| | Train-pair \|Δ\| | Train-pair mean Δ |
|---|---|---|---|---|---|
| frozen encoder | 0 (B1) | 0.1662 | 0.114 | 0.166 | −0.129 |
| frozen encoder | 0.5 | 0.1656 | 0.113 | 0.160 | −0.123 |
| frozen encoder | 5 | 0.1701 | 0.108 | 0.142 | −0.098 |
| frozen encoder | 50 | 0.1869 | 0.104 | 0.128 | −0.074 |
| last 4 blocks trained | 0 | 0.1752 | 0.114 | 0.162 | −0.123 |
| last 4 blocks trained | 0.5 | 0.1817 | 0.110 | 0.148 | −0.106 |
| last 4 blocks trained | 5 | 0.1802 | 0.102 | 0.115 | −0.071 |

(`figures/fig_zc_dose_response.png`.) The objective is optimisable — it removes part of the systematic zoom bias, more so when encoder blocks can adapt (−29 % train-pair |Δ| at weight 5 vs −14 % frozen) — and generalises only weakly to held-out images (−5 % to −11 %). On 140 training images it **costs** held-out accuracy (+2 % to +12 %). An end-to-end attempt with encoder lr 1e-5 and no warm-up destabilised the model within 3 steps (held-out 0.173 → 0.271); published fine-tuning rates (1e-6 encoder, warm-up) were used thereafter.

## 6. Overhead (E011; MacBook MPS fp32, batch 1, 384 × 512 input, 1,800 tokens)
| Module | ViT-B added params (share) | ViT-L added params (share) | Latency overhead |
|---|---|---|---|
| GLX | 1.71 M (1.64 %) | 1.91 M (0.58 %) | ≤ 0.6 % |
| GLX no scale readout | 1.65 M | 1.84 M | ≤ 0.5 % |
| GLX one-way (scale readout only) | 1.25 M | 1.38 M | ≤ 0.3 % |
| LocalControl (hidden 128; screens used the matched width, 1.75 M) | 0.79 M | 0.85 M | ≤ 1.0 % |
| RegionalField | 0.15 M | 0.15 M | ≤ 0.6 % |
| Zoom-consistency objective | 0 | 0 | 0 at inference; +1 forward/backward per training image |
Base latency: ViT-B 0.35 s, ViT-L 0.77 s per image (MacBook only). Training overhead measured locally: C4 2.9× the B1 wall time per step in the frozen-feature harness (258 s vs 87 s; three forward passes instead of one), E014 3.0×.

## 7. What these experiments can and cannot say
- **Can:** the modules integrate with the real pretrained model, preserve it exactly at initialisation, train stably on MPS, and add < 2 % parameters and < 1 % latency; the zoom-consistency objective is implementable, optimisable and label-free; small-data fine-tuning reproduces the V4–V6 offset-learning pattern.
- **Cannot:** whether any modification improves metric accuracy when trained on the 24-dataset mixture, on unseen camera families, or at ViT-L scale. Absence of a local gain is weak evidence against GLX (which also lacks a mechanistic motivation) and inconclusive for the zoom-consistency objective, whose intended effect requires encoder training on diverse data.
