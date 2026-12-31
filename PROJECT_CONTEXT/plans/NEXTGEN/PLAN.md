# NEXTGEN plan v1: a small model that beats the major metric-depth models (2026-12-28, team lead)

Owner's words: `research_autonomy/context/driver/OWNER_2026-12-28.md`. Inputs: `CAPABILITIES.md`, `DATA_SUPPLY.md` (this folder), `research_autonomy/context/online/SOTA_SCAN_2026-12-28.md`, `research_autonomy/experiments/X37_teacher_ceiling/RESULT.md`. Experiment ids: **X38** (distillation programme), **X39** (focal from EXIF). Code: `research_autonomy/code/nextgen/`.

## 1. Win condition (fixed before any run)
- **Student size:** all weights used at inference ≤ 0.40× MoGe-2 ViT-L (330.9 M) ⇒ ≤ 132 M. Planned: MoGe-2 ViT-B start (≈104 M) + optional focal head ≤ 25 M. A ViT-S variant (≈35 M) is reported as a scaling point.
- **Primary claim:** on raw metric size error and AbsRel, camera unknown (U), whole photos, the student beats every single public model we can run (MoGe-2 L, MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L, Depth Pro 2 H if allowed, DA3METRIC-L / MoGe-3 if loadable) on (a) the seven-benchmark report suite (sets equal, places equal), and (b) the fresh final test, scored once.
- **Also reported, no claim weakened:** K track, cut feeding, aligned AbsRel, boundary F1, the tuned trivial baseline (MoGe-2 L + .0407 ln), per-set and sets-as-sample verdicts, and the teacher ensemble itself as an upper reference.
- **Reference numbers** (X37, [E], W, U, size error): all-teacher ensemble .083; best single ≈ .105 (MetricAnything, Depth Pro 2 H); MoGe-2 L ≈ .124. The student must reach ≲ .100 to win on the suite: it has to keep roughly 80% of the ensemble's lead over MoGe-2 while being one third of its size.

## 2. Why this route (evidence, not taste)
1. The error is per-photo scale (79% of failures; oracle scale −65%) and the focal guess carries ~58% of MoGe-2's squared size error. Shape is near-saturated already at ViT-S (aligned δ1 ≥ .92); small models lose mainly scale (SOTA scan §2).
2. The equal-log ensemble is 29% better than the best single model chosen fairly (X37, U, whole photos): the scale knowledge exists, spread across models.
3. The only public model that fixed scale did it with **data, not architecture**: MetricAnything = MoGe-2 L trained on metric pseudo-labels at scale (+.088 δ1 U, nothing with K).
4. Every small-data correction memorised places (C1: slope .48 home / .11 away; V4–V6; reset S6–S12). The fix must come from many diverse photos, which only pseudo-labels supply (≈1,060 real places with measured depth exist on iLab).
5. Cutting ViT-L never beat the makers' ViT-B (X32–X35): start from the small model, do not shrink the large one.

## 3. Method under test: privileged-camera ensemble distillation (PCED)
- **Corpus:** RGB photos with no depth: 31k already on iLab, Open Images V7 subset (CC BY, no login), YFCC100M subset with EXIF focal (public AWS, no login). Deduplicated against every evaluation photo and place (perceptual hash + GPS where present).
- **Teachers:** the runnable models above, each in U mode; on photos with trustworthy EXIF focal also in K mode (the EXIF focal is privileged information the student never receives).
- **Targets (factorised):** per photo, an affine-invariant shape (log depth up to scale), one metric log-scale, one focal. How these are formed from the teachers is a tested choice (arms below), not assumed.
- **Student:** MoGe-2 ViT-B initialisation, all weights trained with a sound recipe (batch ≥ 32, warm-up, layer-wise LR decay, EMA), crops/zooms/aspect changes with geometrically consistent targets; a focal output supervised by EXIF where present and by teacher consensus elsewhere. RGB only at inference.

**Hypotheses** (each with its own arm and mark in the X38 rules):
- H1 transfer: distillation on broad photos moves the student's scale toward the ensemble on places none of them trained on.
- H2 privilege: K-mode teacher targets on EXIF photos beat U-mode targets (R3 distillation-2 survived as a ceiling of 10.3% [6.8, 13.7] and was dropped only for novelty).
- H3 target: consensus scale beats one random teacher per step for metric scale (Distill Any Depth found the reverse for relative depth with two teachers).
- H4 focal: EXIF focal supervision beats teacher-only focal supervision (Depth Pro 2's 23.5 M focal net, trained on ~92 M Flickr photos, is within 25% on 88.6% of photos vs 45–54% for GeoCalib/AnyCalib).
- H5 scale: the gain grows from 25k → 100k → 400k photos.

## 4. Phases, budgets, gates
| Phase | What | GPU-h cap | Gate to go on |
|---|---|---:|---|
| P0 | Owner login; read-only cluster check (GPUs/VRAM, disks, weights, envs, data still present); timings and memory of every teacher and of the student forward/backward | 1 | facts recorded |
| P1 | Build, no GPU: labeler (`label.py`), student trainer (`train_student.py`, DDP), evaluation extension (student checkpoints, AbsRel/δ1/aligned/F1, whole-photo dev panels), acquisition scripts (Open Images, YFCC EXIF, dedupe). Unit tests on the Mac | 0 | tests pass, one fresh reviewer per component |
| P2 | Positive controls: (a) self-distillation of MoGe-2 B on its own labels does no harm (dev size error within ±2%); (b) MoGe-2 L → B on ~25k photos closes ≥ 50% of the B→L gap on dev | 10 | both pass, else fix the recipe before anything else |
| P3 | Pilot: ~100k photos labelled by all teachers (U; K where EXIF); arms: single best teacher, consensus, random teacher, factorised, U vs K targets, EXIF focal on/off, GT-only control; 25k/50k/100k learning curve | 120 | **G1:** best arm beats MoGe-2 L + constant on dev by ≥ 10% (CI > 0) and is ahead of MetricAnything on dev; 100k better than 25k by ≥ 3%. **Kill:** no arm beats MoGe-2 B + constant by ≥ 5% on dev → stop scale-up and report |
| P4 | Scale-up: 400k–1M photos with the winning target; final student 3 seeds; ViT-S point | 800 | dev win holds; report suite and final test only after the freeze |
| P5 | Report suite (7 benchmarks, both feedings, U and K), then the fresh final test once | 20 | — |

Campaign hard cap: 1,000 GPU-h; `/freespace` ≤ 1.5 TB; every job resumable; one Slurm lane may be lent to other work.

## 5. Evaluation tiers (no tier ranks what it confirms)
- **Dev (ranks arms and settings):** held-out sites of the training families not used in training, plus the three Gate-1 sets rebuilt as whole-photo panels (exposed, spent), plus at most one fresh-on-disk set designated dev in writing before use.
- **Report suite:** the seven benchmarks [E], both feedings, U and K. Never used to choose anything; read only after a freeze.
- **Final:** SYNS + New England TLS (≈ 85–117 outdoor places; owner unlocks SYNS), plus an indoor set if the owner unlocks one; fit measured on 3–5 sacrificed scenes first; one scored run.

## 6. Owner decisions needed
1. `ilab login` (now, for P0).
2. Depth Pro 2 H as a teacher (research-only licence; X37: it adds the most to the ensemble, U +7.3, K +10.2). Default if unanswered: excluded.
3. Later, before P5: SYNS account and its exposure ruling; optional Realsee3D agreement / ZOD e-mail for indoor and driving finals.
4. DINOv3/EUPE starts stay excluded (acceptance by use).

## 7. Main risks
- Shared errors: on ~8% of photos ≥ 6 models fail the same way; no ensemble fixes those, so the student cannot either.
- The recipe: full fine-tuning harmed MoGe-2 within 50 steps in X32b (batch 1). P2 exists to catch this.
- Leakage: web photos may show evaluation places; dedupe and report the residual risk.
- Teacher overlap: all teachers trained on ARKitScenes and Argoverse 2; report those families apart.
- Licence: research only; any release is the owner's call (CC BY-NC-SA at most).
- Novelty: distillation from pseudo-labels is known; the claims would be the privileged-camera targets, the factorised scale/shape/focal targets, and a small model beating every single large one, all measured. To be re-checked by an independent literature pass before any write-up.
