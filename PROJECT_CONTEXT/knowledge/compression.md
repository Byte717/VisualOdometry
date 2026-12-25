# Compression of frozen MoGe-2 ViT-L (owner's deep dive, reopened 2026-12-25)

Goal (owner): ≥ 25% fewer encoder parameters, no quantization, little loss, using "where learning happened" to decide what to keep, compress or thread back.
Shared ground:
- the KITTI split in X32's `sample.json` (sha 47679ab0…): calibration from 7 drives not recorded on 09-26, held-out from 21 drives recorded on 09-26;
- metrics: AbsRel and mean |ln scale|, true camera given or not;
- distillation recipe: `X35_loops_lowrank/DISTILL_RECIPE.md` @6117629.

| ID | What | Status / result |
|---|---|---|
| X32 | Fisher low rank (A), the owner's loop-back (B), uniform, inverse, random; no training | UNINFORMATIVE (db6c70f): every arm ≥ 3.1× full error. Fisher tracks depth (ρ .89 with index); the lowest-Fisher blocks are the earliest and the costliest. |
| X32b | The rank family with equal distillation | approved 12-25; waiting on its freeze |
| X33 | Which signal predicts removal or SVD cost; KITTI vs indoor | removal NEITHER, SVD KILL (8b2d211). Block influence .61, the best; Fisher .42; OBD .45; fine-tune delta .16; block index −.34. Domain ρ .75. |
| X34 | Width pruning (W-F, W-U, W-D, W-R, the CORP-like W-C), distilled; ViT-B/S rows | Distilled read KILL (a427779). **No training: W-F 0.98× full [0.87, 1.10] at −24.8%, beating ViT-B** (description, KITTI only). The recipe hurt good arms. **X34b (013103c): KILL off KITTI**: 1.22× full over six sets; doesn't beat ViT-B. |
| X35 | Loops plus low-rank deltas (L-F, L-U, L-R, skip control S-F, L-C), distilled | **KILL** (33a83ad). The owner's Fisher loop is worst (.311; it loops block 0 eight times). Scattered loops reach about 1.15× full; the loop beats skip slightly. The K-only loss distorts U. |
| Literature | COMPRESSION_LIT.md (b84a6b2, 1f7bd68) | ViT-B yardstick: −68% params for +0.8 pt. CORP: 35% width cut, depth kept only after median scaling. The fine-tune delta has the wrong sign in LLMs. |

Reading after X32–X35 and X34b: with no training, no −25% cut keeps MoGe-2's error in general. X34's KITTI-only 0.98× did not transfer (1.22× over six sets), and the makers' ViT-B remains the better trade. Open: whether a safe recipe (v3, tested in X32b) recovers the loss. Block removal or looping needs training and reaches at best about 1.15×. Gradient signals mislead about which blocks to drop.
Earlier reading: a no-training cut of whole blocks or ranks fails. Gradient signals do not find the cheap blocks, and activation influence does better. The decisive reads are the distilled ones (X34, X35, X32b), compared with the official ViT-B.

- **X34c** (a5d7286): KILL. W-F + recipe v4 gives 1.17× full off KITTI and does not beat ViT-B. The width line is closed. **X32c** (rank + v4) is running.

## Final reading of the deep dive (2026-12-25 evening; X32–X35, X32b/c, X34b/c)
- **No training:**
  - Cutting 25% by whole blocks or by rank wrecks MoGe-2 (≥ 3.1× full, X32).
  - Width pruning with Fisher allocation, per-unit saliency and mean compensation is 0.98× on KITTI but 1.22× on six other sets (X34, X34b).
  - CORP's own code breaks metric scale (2.77×).
- **Signals:** gradient signals (Fisher .42, the fine-tune delta .16) do not predict block-removal cost; activation influence does best (.61) (X33). In the rank family, Fisher allocation beats uniform by 31% and inverse is worse, but it does not beat every random allocation (X32c). The owner's loop-back chosen by Fisher is the worst arm (X35).
- **Training:** AdamW at batch 1 on full pretrained matrices damages even the uncompressed model. Recipe v4 (norms, biases and LayerScales only) is safe, but recovers little: width 1.22 → 1.17× off KITTI (X34c), rank 5.3 → 1.36× on KITTI (X32c).
- **Bottom line:** no −25% cut of MoGe-2 ViT-L tested here beats the makers' own ViT-B (−68% params, about 1.15× full off KITTI). Topic C ends as a negative, informative result. GPU in all: about 6.5 h.
