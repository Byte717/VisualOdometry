# Literature map: compressing a large depth encoder by 25 % or more, no quantization

25 December 2026. One reader per question; tables marked † were opened a second time as page pictures. "Not found" means our searches did not show it. Compare numbers only inside one row: papers count compression differently.

## Summary
1. **No work found removes 25 % or more of a ViT-L-class monocular depth model's parameters without quantization.** The nearest prunes a bare DINOv2-L encoder with a depth head, or the multi-view layers of VGGT.
2. **The best sign that it can work:** DINOv2-L lost 35 % of its parameters by width pruning, with no retraining, and depth error on NYUv2 stayed level (RMSE .349→.345 m, δ1 .947→.941). Smaller DINOv2 encoders lost clearly more. *Corrected later on 25 December:* the public code rescales every prediction to the true median depth before scoring, so this shows depth **shape** was kept, not metric scale (see CORP_METHOD).
3. **"Where fine-tuning changed the weights" points the wrong way in language models:** layers that change most are the *cheaper* ones to remove (rank correlation −.21 to −.76). Loss gradient (Fisher) has the right sign, but its strength varies. No such test on a vision transformer was found.
4. **Fisher-weighted SVD needs a good form and uneven ranks.** The simple diagonal form is beaten on vision transformers by activation whitening (SVD-LLM); a newer Fisher form (FACTS) plus a rank search does best.
5. **Looping blocks needs long distillation; it can keep depth but loses segmentation.** DINOv2-B squeezed into 3–4 looped blocks matches the original on NYUv2 depth in one paper and falls behind even DINOv2-S in another. Segmentation drops 3–5 mIoU in both.

## 1. Which signal predicts the cost of removing a layer or block?
1. **No study found ranks all the asked signals on one model.** For language models, Fisher (squared gradient) correlates with true removal cost at +.74 (Llama-3.2-3B) but only +.25 (Qwen3-0.6B); the fine-tuning change is negative on all 8 transformers tested.
2. **Input/output similarity (block influence) depends on the model.** It is weak in language models (R −.15 to −.46) but strong in the VGGT geometry models (above .90), where CKA gives the closest size of the loss. Longer removed runs may help that number (our inference).
3. **Measuring the loss after removing each layer beat the cheap scores in one direct test**, and no K-FAC or OBS test against true block removal was found. For single units, Taylor scores (gradient × weight) beat weight size clearly, but that test used CNN filters.

| Source | Test | Result |
|---|---|---|
| Abbes et al., Findings of EMNLP 2026 ([1459](https://aclanthology.org/2026.findings-emnlp.1459)) † | Bypass one layer, measure loss | Fisher: Fig. 7 p. 9. Full fine-tuning change −.21 to −.76: Table 14 p. 26. Part of the effect is depth: early layers matter most, late layers change most; dropping layer 0 weakens it but keeps the sign |
| VGGT family layer study, [2609.36842](https://arxiv.org/abs/2609.36842) † | 3,018 pruned set-ups, removed runs of layers | Cosine and CCA correlate above .90; CKA about .90 with the smallest error (.12). §4.2 p. 6 |
| Layer relevance beyond cosine, [2605.14075](https://arxiv.org/abs/2605.14075) | LLaMA3-8B, 25 % of layers, no retraining | Mean accuracy 70.0 → direct ablation 67.5, cosine 59.5, perplexity 54.9, Taylor 52.4. Table 1 p. 8 |
| Reassessing layer pruning, [2411.15558](https://arxiv.org/abs/2411.15558), [code](https://github.com/yaolu-zjut/Navigation-LLM-layer-pruning) | 25 % of layers, then LoRA | Llama-3.1-8B: simply dropping the last layers .527, Taylor .480, block influence .408, random .311. Table 1 p. 5 |
| Depth pruning of ViTs, [2610.15005](https://arxiv.org/abs/2610.15005), [code](https://github.com/zincalex/ViT-Drop) † | Cosine against random choice | DINOv2-g: gain +1.9 points at 8 of 40 blocks, −2.5 at 16; no difference significant. Table 4 p. 13 |
| Molchanov et al., CVPR 2019, [1906.10771](https://arxiv.org/abs/1906.10771) | CNN filters against an oracle | ResNet-101 rank correlation: Taylor .965, weight size .587. Table 2 p. 7 |
| Jung and Keuper, [NeurIPS 2026](https://neurips.cc/virtual/2026/170038) (abstract only, via search) | All 4,095 block subsets of DINOv3 ViT-S, 3 epochs of fine-tuning | Up to 34.8 points between subsets of the same size. Whether it tests cheap signals is unknown |

## 2. Fisher-weighted SVD and rank allocation
1. **At 20 % removed without retraining, good data-aware SVD raises LLaMA-7B perplexity from 5.7 to 7.1–7.9;** at 25–30 % reports range from about 8 to 19. Plain SVD and diagonal FWSVD collapse there.
2. **On vision transformers the loss is milder, and uneven ranks help a lot.** DeiT-B with 40 % of linear-layer FLOPs removed: 83.3 → FWSVD 78.0, SVD-LLM 78.8, FACTS 80.2, FACTS with rank search 82.4. A closer Fisher estimate did not guarantee a better result.
3. **Counting trap:** a d×d matrix at rank r stores 2dr numbers, so nothing is saved until r < d/2, and −25 % needs r = .375d [calc]. No result found for ViT-L, DINOv2, SAM or a monocular depth model.

| Source | Set-up, no retraining | Result |
|---|---|---|
| FACTS + CoRS, [2609.07155](https://arxiv.org/abs/2609.07155), [code](https://github.com/MoritzTho/FACTS) † | DeiT-B, Swin-B, linear-layer FLOPs −40/−50/−60 % | Tables 9, 1, 8 (pp. 20, 7, 19). **Segmentation** (ADE20K mIoU), whole model −29 % parameters: DeiT-B 44.9→43.5 (44.0 after fine-tuning; SVD-LLM 38.1), Swin-B 49.4→46.2 (48.1). Table 7 p. 19 |
| FWSVD, ICLR 2022, [2207.00112](https://arxiv.org/abs/2207.00112) | Small BERT models, −18 to −30 % | Plain / Fisher: TinyBERT 87.5→73.8 / 84.9; DistilBERT 88.7→0.0 / 67.9. Table 2 p. 7 |
| SVD-LLM, ICLR 2025, [2403.07378](https://arxiv.org/abs/2403.07378); V2 [2503.12340](https://arxiv.org/abs/2503.12340) | LLaMA-7B at 20 %, perplexity | 5.68 → SVD 20061, FWSVD 1727, ASVD 11.14, SVD-LLM 7.94, V2 7.12. In V2, allocation alone gave only 7.94→7.91 |
| ASVD, [2312.05821](https://arxiv.org/abs/2312.05821) | LLaMA-7B, 80 / 75 % kept | 5.68 → 8.89 / 14.51. Table 1 p. 8 |
| MoDeGPT, ICLR 2025, [2408.09632](https://arxiv.org/abs/2408.09632) | LLaMA-2-7B at 20 / 30 % | 5.12 → 6.16 / 7.51; at 30 %, even ranks give 9.06. Tables 3 and 27 |
| SVD³, [2612.00946](https://arxiv.org/abs/2612.00946) † | VGGT multi-view layers only, GFLOPs −32 %; image encoder untouched | Single-image depth Rel: KITTI .083→.099 (plain SVD .123), Bonn .051→.054, Sintel .333→.334. Table III p. 5 |

## 3. Looped transformers with small per-loop differences
1. **From a pretrained language model, much of the loss comes back, but only with long training.** Gemma-2B tied to 2 loops with per-loop LoRA: 58.6 → 55.5 (−20 % parameters) or 54.2 (−35 %) after 15B tokens, then 58.4 or 57.0 after 60B tokens with distillation.
2. **Vision has been done, dense tasks included, always with long distillation.** DINOv2-B in 3 looped blocks (Raptor): ADE20K 47.5→43.0, below DINOv2-S (44.6). On NYUv2 depth the papers disagree: RMSE .578→.618 in Raptor's own test (DINOv2-S .600), but .567→.567 when reViT's authors re-measured it (DINOv2-S .590).
3. **Not found:** looping a pretrained ViT with no or short training, or looping an existing monocular depth model.

| Source | Set-up | Where |
|---|---|---|
| Relaxed Recursive Transformers, [2410.20672](https://arxiv.org/abs/2410.20672) † | Average the tied layers, start the LoRA from an SVD of the difference; best with LoRA | Table I.2 p. 39. The 60B gain mixes longer training and distillation |
| Raptor, [2512.19941](https://arxiv.org/abs/2512.19941), [project](https://kempnerinstitute.github.io/raptor) † | 2, 3 or 4 looped blocks for 12; frozen linear probes | Table 1 p. 9 |
| reViT, [2610.12448](https://arxiv.org/abs/2610.12448) † | One looped block with E swappable MLPs, distilled from DINOv2-B; 8 H100, 1–2 days | NYUv2 linear probe .567→.552 (E=4), .554 (E=8), so no loss; ADE20K 47.5→44.6, 45.8. From scratch, E=4 stores 23.6 M against 86.6 M. Tables 1–2 pp. 5–6 |
| MiniViT, CVPR 2022, [2204.07154](https://arxiv.org/abs/2204.07154), [code](https://github.com/microsoft/Cream) | DeiT-B 86→44 M gains accuracy, 81.8→83.2, with 300 epochs and a strong teacher. Swin-T 28→12 M on COCO: AP 48.1→46.5 with sharing only, 47.8 with transforms and distillation | Tables 1 and 6 |
| Basis Sharing, [2410.03765](https://arxiv.org/abs/2410.03765) | Shared SVD basis over 2 layers, **no training** | LLaMA-7B mean accuracy .52→.48 (20 %), .45 (30 %). Table 1 p. 7 |
| Déjà View, [2605.30215](https://arxiv.org/abs/2605.30215) | One looped block for multi-view geometry, trained on the task | 117 M against VGGT's 1,257 M; not a conversion |

## 4. Structured width pruning of ViTs, dense tasks
1. **Before retraining at about −25 % parameters, bigger models lose less:** ImageNet top-1 falls 4.8 points for DeiT-B, 1.0 for DeiT-L and .3 for DeiT-H.
2. **Dense tasks at −34 to −35 % without retraining (DINOv2; depth probably scored after median scaling, see CORP_METHOD):** depth RMSE B .373→.420, **L .349→.345**; segmentation mIoU B .437→.353, **L .431→.401**. After distillation, classification losses at −20 to −25 % are about 0 to .5 points; no dense before/after pair was found.
3. **MLP units or heads: not settled.** ViT-L at 50 % sparsity loses 2.4 points for attention alone and 2.6 for MLP alone, and MLP holds more parameters. No dense-task comparison was found.

| Source | Set-up | Where |
|---|---|---|
| CORP, NeurIPS 2026 per the paper, [2602.05243](https://arxiv.org/abs/2602.05243), [code](https://github.com/BOX-LEO/CORP) † | MLP units and query/key widths, closed-form repair, no labels. The DINOv2 runs calibrate on 3,000 images each from NYUv2 and ADE20K; the paper does not name the split, the public code uses the training folders | Table 8 p. 10 (†); Table 13 p. 27; Table 4a p. 8 |
| Cut-ViT, [2608.28205](https://arxiv.org/abs/2608.28205), [code](https://github.com/NUST-Machine-Intelligence-Laboratory/Cut-ViT) † | DINOv3 ViT-B, NYUv2, one-shot, "sparsity" 10/20/30 % | AbsRel 3.0 → 3.3/3.8/4.6 %; Hessian criterion (NViT) 14.4 at 30 %. Table 5 p. 12. The 3.0 % baseline is unusually low for NYUv2, so use only the ratios |
| Variance-based pruning, [2507.12988](https://arxiv.org/abs/2507.12988), [code](https://github.com/boschresearch/variance-based-pruning) | DeiT-B, MLP units only, −22.9 / −26.2 % parameters | 81.7 → 77.7 / 75.8 one-shot; 81.7 / 81.6 after 10 epochs with distillation. Supplement Table 10 |
| MLP reduction, [2506.08591](https://arxiv.org/abs/2506.08591) | OpenCLIP-g −52 %, MLP only | 73.0 → 0.4 before distillation → 73.0 after. Tables 4–6 pp. 8–9 |
| SlimSAM, [2312.05284](https://arxiv.org/abs/2312.05284) | SAM-B, 93→26 M, distilled | mIoU 73.4→72.3. Tables 1–2 p. 7 |

## 5. Compressed monocular metric depth models
1. **None found that removes 25 % or more of MoGe, Depth Anything B/L, UniDepth, Metric3D or Depth Pro without quantization.** The nearest is Depth Anything's *small* model, 12→8 blocks (−28.6 %), fine-tuned on NYUv2: aligned AbsRel .109→.135.
2. **Nearest geometry model:** 37.5 % of VGGT-Ω's multi-view parameters removed with only a closed-form repair: point error 1.11→1.11 m, trajectory error .31→.33 m. The older VGGT at −20.8 %: 1.12→1.13 m and .90→1.12 m. The image encoder was not touched.
3. **Yardstick, one size down:** MoGe-2 ViT-B has 68 % fewer parameters than ViT-L, and metric depth error rises from 15.7 to 16.5 % (δ1 76.8→72.8). Depth Anything V2 L→B (−71 %) costs .002–.008 aligned AbsRel. A −25 % model has to lose much less than this to be useful (our view).

| Source | What | Where |
|---|---|---|
| Huang and Chen, Sensors 26(22):7121, 2026, [doi](https://doi.org/10.3390/s26227121) | Depth Anything ViT-S, 24.79→17.68 M; at 10 blocks (−14 %) AbsRel improved to .103 | Tables 3 and 6 |
| VGGT layer study, [2609.36842](https://arxiv.org/abs/2609.36842) † | Repair fitted on 100 scenes; 7 pose and point metrics | Table 1 p. 9 |
| MoGe-2, [2507.02546](https://arxiv.org/abs/2507.02546) † | Indirect: L from Table 2 p. 7, B from the ablation in Table 4 p. 9 (†), whose caption says 10 datasets. Sizes from Table B.3 and the README (326 and 104 M) | also scale-invariant depth 7.35→8.23 % |
| Depth Anything V2, [2406.09414](https://arxiv.org/abs/2406.09414) | 335.3 and 97.5 M; KITTI .074→.078, NYU .045→.049, ETH3D .131→.137 | Table 2 p. 8 |
| FastDepth, ICRA 2019, [1903.03273](https://arxiv.org/abs/1903.03273) | Small CNN, −66 %, retrained; NYUv2 metric δ1 .775→.771 | Table VII p. 6 |

**Removing whole blocks of plain DINOv2 without retraining** ([2610.15005](https://arxiv.org/abs/2610.15005), Table 9 p. 18 †): the 40-block giant keeps 85.7 of 86.5 % ImageNet accuracy at −20 % and 81.1 at −30 %; ViT-B falls from 80.3 to 36.9 at −25 %. No ViT-L or depth result is given there.

## CORP_METHOD: how CORP prunes and repairs

Paper: [2602.05243v3](https://arxiv.org/abs/2602.05243). Code: [BOX-LEO/CORP](https://github.com/BOX-LEO/CORP) at commit `c3f2a57`, read but not run. "p." is a paper page; `file:line` is that commit. S = kept units, P = removed units.

**Read first**
- **The published depth numbers are probably not metric.** The code multiplies each prediction by median(true / predicted depth) before scoring (`evaluation/depth_estimation.py:56,75-81`; the caller keeps that default, `evaluation/__init__.py:47`). The paper does not mention any alignment. It is not proven that Table 8 came from this exact code.
- **The DINOv2 "50 %" is almost all MLP.** Table 8's sizes (S 14.6, B 56.9, L 198.9 M) fit 50 % of MLP units plus only 10 % of query/key dimensions. No other pair on a 5-point grid fits all three [calc]; 50 % of both would leave L at 178.5 M, as in Table 2.
- **Paper and code differ** in the score, ridge, schedule and attention repair (table below). Which version made the published numbers is not stated.

**1. What it cuts.** MLP hidden units, and query/key dimensions inside every head, the same number per head. Values, output projection, whole heads, embedding width and blocks stay (§3.2 p. 4). Removing whole heads exists in the code for OPT only (README).

**2. Unit score, lowest removed first**
- MLP unit i, after the activation function: E_i = E[x_i²]. The paper's default is E_i · |W_:,i|₂, with W the second MLP matrix (§3.3 p. 5; default stated on pp. 7 and 24). Algorithm 2 (p. 22) lists E_i alone.
- Query/key dimension j of a head: s_j = E[‖q_j‖² ‖k_j‖²] (§3.3 p. 5). The code averages q_j² k_j² of the **same token** (`pruning/collect.py:321`).
- With repair, the MLP score matters less: DeiT-B at 50 % of both, accuracy 64.7–70.0 % across seven scores, against 6.5–49.2 % without repair (Fig. 5 p. 24).

**3. Budget split.** Uniform: the same fraction in every block. The MLP and attention fractions are two hand-set inputs (Algorithm 1 p. 6). There is no search and no trade between them; the paper leaves allocation across layers to future work (pp. 9–10).
- For ViT-L, −25 % needs about 38 % of MLP units alone, or 31 % of MLP units plus 30 % of query/key dimensions; 30 % of both gives 24.8 % [calc; Table 13 p. 27 agrees].

**4. Closed-form repair**
- **MLP** (Eqs. 7–10 p. 5, Algorithm 3 p. 23): predict removed activations from kept ones, x_P ≈ B x_S + c, by ridge regression on calibration tokens.
  - B = Σ_PS (Σ_SS + λI)⁻¹ and c = μ_P − B μ_S, with **centred** covariances.
  - Fold in: W_S ← W_S + W_P B, and **bias** b ← b + W_P c. The first MLP layer only loses rows.
  - Code: float64 Cholesky solve, `pruning/compensate.py:143-175`; folding `:364-374`.
- **Attention** (Eqs. 14–16 pp. 5–6, Algorithm 5 p. 23): per head, find M so that Q_P K_Pᵀ ≈ Q_S M K_Sᵀ.
  - Solve [Σ_b (K_Sᵀ K_S) ⊗ (Q_Sᵀ Q_S) + λI] vec(M) = Σ_b vec(Q_Sᵀ Q_P K_Pᵀ K_S), summed over images b, **not centred**.
  - SVD of I + M = U Σ Vᵀ, then W_Q,S ← W_Q,S U Σ^½ and W_K,S ← W_K,S V Σ^½. The query and key biases get the same transform (`compensate.py:764-778`).
- **λ** = 10⁻³ everywhere in the paper; DeiT-L moves by under .06 points for 10⁻⁵ to 10⁻³ (p. 7, Table 12 p. 26).

**5. Calibration**
- **Images:** 4,000 ImageNet training images by default (pp. 7, 14); 3,000 NYUv2 + 3,000 ADE20K for DINOv2 (p. 9). No labels. DeiT-L at 50 % of both: 78.9 % with 100 images, 80.3 % with 4,000 (Table 3 p. 7).
- **Split:** the code draws from the training folders and scores on the test folders (`dataset/dinov2_utils.py:84-104`). Its example file stops after 1,024 of the 6,000 images (`configs/dinov2_base.yaml:44`, `pruning/runner.py:386-399`).
- **Resolution:** 224 for DeiT; 518 × 518 for DINOv2 in the code, squashed without keeping the aspect ratio (`dinov2_utils.py:40`). The paper gives no DINOv2 resolution.
- **Activations:** every block, all tokens: the output of the MLP activation function, and the q and k parts of the `qkv` output (`pruning/collect.py:737-762`). Only means and covariances are kept.

**6. Licence.** File `LICENSE` in the repository root: Apache License 2.0, unmodified text. No NOTICE file, no click-through, no login for the clone. The copyright line is still the blank template. Not checked: the licences of the datasets and of the DINOv2 task heads, which are separate downloads.

| Paper against public code | Paper | Code default |
|---|---|---|
| MLP score | E_i · \|W_:,i\|₂ | `active_energy` = E_i × share of tokens with \|x\| > .01 RMS (`config/schemas.py:61`, `collect.py:406-409`), in every example file. It scored 67.3 against 70.0 in Fig. 5. The nearest option, `energy_weightmagnitude`, multiplies by the norms of **both** MLP matrices (`pruning/ranking.py:47-50,384`) |
| Ridge | Fixed 10⁻³ | The larger of 10⁻³ and an automatic shrinkage value (`compensate.py:304-336`); `auto_shrinkage: false` gives the paper's rule. With many tokens the two should nearly agree (our inference) |
| Passes | One pass of the unpruned model | Example ViT files use `layerwise`: activations are collected again before each further MLP block (`runner.py:218-232`). `global` is the paper's single pass |
| Attention system | Sum over images of the Kronecker product | Product of the two sums pooled over all images (`compensate.py:616-636`), which is not the same system. It also makes I + M symmetric first (`:661`) |
| Attention scale after cutting | Not discussed | Divides by √(kept dimensions), so at 50 % the repaired logits grow 1.41 times [calc]. `qk_keep_original_scale: true` keeps the old divisor (`pruning/apply_masks.py:66-70`, added May 2026) and fits the repair's goal of keeping QKᵀ |
| Attention fraction for ViTs | s_attn | Only `qk_sparsity` counts, default .30. `attn_sparsity` is accepted but does not set the amount (`runner.py:603`, `model_prune/runner.py:189-195`) |

## Limits
- At most 8 web searches per question. Seen only by title or snippet: D-Rank, UniRank, ARA (rank allocation), TOAST (blocks replaced by a linear map). Not opened: EigenDamage (K-FAC), Movement Pruning, SAViT, WDPruning.
- Many 2026 sources are preprints. The MoGe-2 size gap comes from two tables, so read it as approximate.
