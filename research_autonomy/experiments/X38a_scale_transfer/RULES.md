# X38a rules: does a scale path trained on teacher-consensus scale over diverse web photos transfer metric scale to places it never saw?

**Status:** draft for pre-registration (Y5, 2026-12-28), with the lead's decisions of 2026-12-28 and reviews A (statistics) and B (engineering) folded in (§12). Not frozen: a commit or a sha256 sent to the lead comes before any GPU job. Nothing here has run on a GPU.
**Sources:** `PROJECT_CONTEXT/plans/NEXTGEN/PLAN.md`, `REVIEW_PLAN_v1.md` §3–5 (this is its §4 "cheapest decisive first experiment"), `IDEAS_R1.md` ideas 2a and 4 (lead additions), `SHARD_FORMAT.md` v1.2, `code/nextgen/DEV_TIER.md` (Y3), `experiments/X38_nextgen/SMOKE_RESULT.md` (Y1's labeler smoke on ilab3), C1 (`experiments/R4_final/C1/RESULT.md`).
**Code:** `research_autonomy/code/nextgen/x38a/`. **Run order and cost table:** `RUN_ORDER.md` (this folder).
**Protocol of every number:** size error |e| (e = median ln(pred/truth)), raw (no alignment), camera unknown (U), whole photo (W), dev tier of `DEV_TIER.md`. All seven benchmark sets stay unread. The dev tier is SPENT or exposed in part, so no number here is final evidence.
**Dev tier = the frozen manifest:** `/common/users/$USER/vo/ng_dev/manifest.json`, sha256 `0c64d07b9aaae55a197d1da6afb9d0b8e7d2eb706c6b2bc4fd8863798c4c2174` (Y3, `code/nextgen/DEV_MANIFEST.md`, commit 3cb2c3c1). The sha256 is in `code/nextgen/x38a/frozen.json`; every step that reads a manifest refuses any other file (exit 2).

## 1. Question
- **Q.** If a scale path learns per-photo metric scale from teacher consensus on about 58k diverse web photos (one per photographer), does it follow the needed correction on whole data families that it, and every teacher, never saw?
- **Reference failure (C1).** A ViT-L encoder copy trained on ground truth from 2,295 sites followed the needed correction with slope .48 on held-out sites of its own families, and .11 on other data. It learned places.
- **Why this is decisive and cheap.** The target is one number per photo, and the readout does not need the full-map student. If diverse consensus scale does not transfer through a tower with a GPU-proven recipe, then training more weights on the same per-photo target cannot add information (REVIEW §4). The teacher labels are reused by P3.

## 2. Model
- **B (frozen):** MoGe-2 ViT-B normal (`moge2_vitb`, sha256 16b8110e…, about 104 M weights).
  - Run through `models.py`: camera U, top token level, fp32, `apply_mask=False` (as `label.py` and `evaluate.py` run it).
  - Its geometry is never changed. Its own scale head supplies ln s_B.
  - The base is B, not MoGe-2 L: L is 331 M, over the 132 M cap.
- **Scale tower:** C1's branch computation (`train_scale.Branch`: DINOv2 encoder → class token → MoGe scale MLP), built from MoGe-2 ViT-S (`moge2_vits`, sha256 79a16621…).
  - Weights used: backbone plus scale head, about 22 M (measured and written by the trainer).
  - Total B + tower ≈ 126 M ≤ 132 M. The readout checks the cap with the measured counts.
- **Output.**
  - The tower predicts ln S, the log scale for B's affine depth.
  - Student depth = exp(c)·D_B, with c = ln S − ln s_B.
  - ViT-S's own head scales ViT-S's geometry, not B's. So before step 1 the last bias is moved by δ = median(t − ln S₀) over 2,048 training photos.
- **Choice among the three options (from C1's code and results):**
  - **(ii) = (iii).** "C1's branch scaled down" and "a ViT-S tower" are the same network here. `Branch`, fp16 autocast with GradScaler, gradient checkpointing, aspect buckets at 1,200 tokens, micro-batching and the Gaussian-weighted loss all ran on GPU in C1 (13.6 img/s, 7.1 GB at ViT-L) and in Block D. Only the weights change.
  - **(i) retraining B's own class-token MLP** cannot learn new features. C1's failure was memorising places, not lacking capacity, so (i) would test less. It costs nothing, though, because the base run caches B's class token. It is kept as a reported-only probe: ridge on the cached token, fitted on arms a and c.
  - A B-size copy, which is C1's exact design at B size, would be about 190 M, over the cap.

## 3. Data and splits (by place)
- **C1 photos.** C1's own frame list from its view directories (views kept by C1's rule al < .25 and |e| < 1; the full view v0) of five families:
  - ARKitScenes, Argoverse 2, Hypersim, TartanAir V2, and MetricScenes (photo and video parts).
  - Site roles are C1's own (`train_c1.roles`): sha256 order, 10% gate, 6% stop, rest train.
  - **Training uses train sites only.** Gate and stop sites are the report tier (`prep_dev.py heldout`; identical sites, from C1's b0 records). Stop photos are also used for a logged training monitor, never for any choice except the §6 home validity check.
  - Expected about 10.4k train-site photos [EST]; the exact count is printed by `ingest_c1.py`. The gate and stop part is known from C1's records: 1,962 photos on 305 sites.
  - `ingest_c1.py` writes them in SHARD_FORMAT on ilab1, where C1 lives (train sites from shard 900000, gate and stop from 950000). The lead copies the shards to ilab3, and the same five teachers label the train-site shards there with `label.sbatch`, at the web labels' precisions (§4).
- **Web photos.** Open Images V7 (CC BY 2.0) from `acquire.py` (Y4).
  - 59,000 photos in 59 shards on ilab3 (`$NG/images`), one per photographer. Deduplicated against moge_eval, Gate 1, ZEDD, RELLIS-3D and FIORD (0 matches beyond the log).
  - **Also pHash-deduplicated against every photo of the frozen dev manifest** (all 4,991, both tiers; `build_targets.py dedupe`, CPU; acquire.py's hash and its ≤ 10-bit rule, mirrored too). Matches are dropped (`drop.cons`) and counted in `summary.json` before any target is used.
  - **N_web = all of them except Y4's `dev_holdout` split** (about 2%), so about 57.8k (lead decision). The exact count is in `targets/summary.json`.
  - Y1's labelling job labels them now with the five teachers and `moge2_vitb`. X38a pays no web labelling cost.
  - Place = photographer (`group`).
  - YFCC is out (no-login EXIF unavailable). Depth Pro 2 H is excluded as a teacher (owner default).
- **Host.** All X38a data lives on ilab3. The C1 ingest and the report-tier panel list run on ilab1, and the lead copies their output (`RUN_ORDER.md` §1).
- **Dev tier (frozen manifest, `DEV_MANIFEST.md`):**
  - **ranked** (role `rank`): 446 places, 3,029 photos: ZEDD 46, RELLIS-3D 200 (5 drives), FIORD 92 (4 scenes) on `/common`; InSpaceType 1,260 (74 type runs), CARLA 480 (8 towns), Infinigen 591 (150 PanoInfinigen + 150 Infinigen2 places), ORAD-3D 360 (9 days) on ilab3. Nothing to copy.
  - **report** (home): the C1 gate and stop sites of the five families, 305 places, 1,962 photos, on ilab1 only (1,968 files, 6.72 GB): copied to ilab3 at the same paths.
  - InSpaceType, ORAD-3D and Infinigen2 rows name their own files (pfm or 16-bit PNG): `dev_score.py` reads them with `evaluate.read_raw` (the row's units and depth range, as `evaluate.py` scores them).
  - **InSpaceType has no intrinsics.** X38a reads camera U only, so nothing is skipped here; any K-mode reading (e.g. a `judge.py --cams=K` recount) leaves InSpaceType out and says so.
  - **No family, place or photo is added, removed or resampled after any X38a model output exists.** A family missing at that time is absent from the tier, and the power is computed without it.
- **Excluded from all training and labelling:** every ranking family of `DEV_TIER.md`: ZEDD, RELLIS-3D, FIORD, PanoInfinigen + Infinigen2, CARLA, ORAD-3D, InSpaceType (and the other names the manifest lists for them).
  - So C1's CARLA and PanoInfinigen photos are dropped.
  - `train_tower.py --exclude <frozen manifest>` is required. It stops (exit 2) if any training photo is in an excluded family or C1 site, or if the manifest's C1 sites do not use `c1_photos.jsonl`'s (part, place) keys (every C1 gate and stop site must be listed; otherwise the check would pass trivially).
- **Leakage.**
  - Y4 dedupes against exposed evaluation photos by pHash and filters names and keywords.
  - Fresh sets are protected by name only. pHash misses other views of the same place, so this residual risk is reported, not removed.
  - All teachers trained on ARKitScenes and Argoverse 2, so the home tier rewards memory: report only.

## 4. Targets (per photo; only scalars kept)
Notation and a worked example are in `x38a_common.py`.

Per photo, at the label size (long side 512):

    c* = median over (V_T ∩ V_B) of (L_T − L_B)
    t  = ln s_B + c*

- L_B, V_B: B's log depth and validity (finite, > 0, inside B's mask > .5).
- L_T, V_T: the truth (arm a), or the consensus map of `targets.build_target(..., 'consensus', k=2, min_common=64)` (Y2: per-teacher log scales on the common valid set, averaged equally in log; a pixel counts only where at least one teacher with its own mask accepts it, so sky that UniDepthV2 and UniK3D report is not geometry).
- c*_t (one teacher, reported only): the same median on teacher t's own valid set within V_B.
- **Teachers (U):** MoGe-2 L, MetricAnything PointMap, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L.
  - **Precision (lead decision, SMOKE_RESULT.md):** the three MoGe-like teachers in bf16 (median |Δ log-scale| against fp32 .003–.004, at the float16 storage step; max .025); UniK3D and UniDepthV2 in fp32 (bf16 does not change them).
  - Every label is checked against this before targets are built (`x38a_common.TEACHER_DTYPE`).
  - The fp32 audit of §12.3 measures what bf16 does to the size error against the truth.
- **Worked example.**
  - L_B = [0, .5, 1, 2], with V_B excluding pixel 4.
  - L_T = [.2, .6, 1.3, 2.5].
  - Then c* = median(.2, .1, .3) = .2.
  - With ln s_B = −.1, t = .1 and al = .0668.
- **Crops (lead addition, IDEAS_R1 2a; every arm, the truth cropped the same way in arm a).**
  - Each training photo gets 2 crop views. Zoom is log-uniform in [1.2, 2], aspect jitter is exp(U(−.2, .2)), and the centre moves by up to half the free margin. Boxes are deterministic per key.
  - B runs on each crop. The crop's c* compares B's crop map with the **full-photo** truth or consensus map cut to the same box. The teachers never see the crop.
  - Draws take the whole photo with p = .5, else a crop.
- **Drops (counted, reported):**
  - both targets: al ≥ .25 or |c*| ≥ 1 (C1's rules);
  - consensus also: < 1000 shared pixels, coverage < 5%, < 3 teachers;
  - truth also: < 100 shared pixels. There is no coverage rule for the truth, because Argoverse 2's lidar covers about 1% of pixels; a coverage rule would remove the family.

  C1 photos and their crops need **both** truth and consensus usable. So arms a, b and the C1 part of d use identical photos and views and differ only in the label.
- **Also stored per photo:** per-teacher c*_t (whole photo), their mean and SD, B's class token, ln s_B and B's FOV. Other fusions need no GPU.
- **B check:** where Y1's `moge2_vitb` label exists (the web photos), the median |ln D_B| difference between the base run and that label. Every group median must be ≤ .01; otherwise B is not run as `label.py` and `evaluate.py` run it. This is an automatic gate: the merge exits 2 and writes `complete: false`, and `train_tower.py` refuses targets without `complete: true` and the file's own sha256.
- **Completeness:** the targets step exits 6 while any shard of its range still waits for B or a teacher label. The merge needs every expected part (web 0–58, C1 train and holdout from `c1_shards.json`) and teachers on every training row; else exit 2.

## 5. Arms and controls

| Arm | Photos | Target | Seeds | Role |
|---|---|---|---|---|
| a | C1 train sites | truth | 0, 1, 2 | label reference; validity check at home |
| b | the same photos and views | consensus | 0, 1, 2 | label effect = b vs a |
| c | ≈ 57.8k Open Images | consensus | 0, 1, 2 | **the verdict arm**; diversity effect = c vs b |
| d | b ∪ c, 50/50 by source | consensus | 0, 1, 2 (seeds 2, then 1, are the first cuts if over budget) | union |
| c48 | as c | consensus, head = 48-bin categorical over c | 0 | sensitivity only, never in the verdict |

- **c48 (lead addition, IDEAS_R1 4).**
  - The last head layer is replaced by 48 zero-initialised logits over c ∈ [−1, 1] (bin width .042).
  - Trained by cross-entropy against the two-hot label of c* (its mean equals c*). The readout is the softmax mean; the mode is stored too.
  - This is a **probability distribution** over c, not a compatibility score. The compatibility head of idea 4 (unnormalised, query-conditioned, read by a curve fit) is not built in X38a.
- **Controls on the same dev photos** (from `evaluate.py` records, W, U, top level; the readout uses the intersection and reports counts):
  - B; B + its own constant k_own(arm): the sampler-weighted median of the whole-photo c\* (no crops) over that arm's training photos only. B + k_own(a) (truth constant) and B + the dev-oracle constant (the constant that minimises B's |e| on the dev photos themselves; diagnostic only, labelled so) are printed next to B + k_own(c);
  - MoGe-2 L; MoGe-2 L + .0407;
  - MetricAnything;
  - the five-teacher consensus as upper reference (mean of the teachers' per-photo e, X37's approximation; AbsRel not measured);
  - the untrained ViT-S tower with its arm's head shift: c₀ = ln S₀ + δ(arm, seed) − ln s_B (reported as `S0_<arm>`);
  - the CLS probe (reported).

## 6. Training (fixed before any run; no tuning on dev)
- **Settings** (`train_tower.py` defaults):
  - 2,000 optimiser steps, batch 32 × 3 = 96 views, so 192k draws per run, equal for every arm (matched steps).
  - AdamW: backbone lr 1e-5, head lr 1e-4 (Block D's GPU-run values), weight decay .01.
  - C1's warm/hold/cosine schedule: 110 / 650 / tail 90, to 2%.
  - Clip 1. fp16 autocast with GradScaler on CUDA, fp32 master weights.
  - C1's photometric augmentation, which does not change metric scale. 1,200 tokens, 12 aspect buckets.
  - Regression loss: C1's Gaussian-weighted square.
- **Sampling.** Source → family uniform → part by weight (MetricScenes photo 2 : video 1) → place uniform → photo uniform → view.
- **Checkpoint rule:** EMA (decay .999, warm-up (1+k)/(10+k)) at the fixed last step 2,000. There is no best-step selection. The stop-site monitor is logged only.
- **Seed rule:**
  - 3 seeds per arm (lead decision, `DEV_TIER.md`'s recommendation). Per-photo |e| is averaged over seeds 0, 1 and 2 (C1's rule).
  - The transfer slope uses the seed-mean applied correction (C1's exact definition). Per-seed slopes are reported.
  - Never the best seed. No seed ensemble in any size-error mark.
  - Intervals redraw seeds with places (`DEV_TIER.md` rule 4; arms with the same seed count are paired seed by seed). A bootstrap over 3 seeds understates seed noise by √(2/3), so every mark interval is **seed-widened**: both half-widths × √(3/2) (√(k/(k−1)) for k seeds; 1 seed: unchanged).
- **Diversity effect.** Under matched steps, c sees more distinct photos and places than b. The "diversity effect" is that whole contrast (photos + places + source), as the review defined it.
- **Crops:** p_full = .5, 2 crops per training photo, zoom 1.2–2 (decided, frozen).
- **Order.** a0, a1 and a2 train first. Arm a's home slope (the validity check of §7) is read at once (`readout.py validity`, home sets only, no ranked row) before any other arm trains. It reads exactly the runs the current decision file names (`$X/decision.json`: D1's cuts and the run tag) and refuses (exit 2) a home coverage below 99% or runs that differ (§7).
- **Learning rates are fixed** (lead decision): no tuning, no pilot.
- **One allowed recipe fix,** only if that validity check fails:
  - lr ×3 for the backbone, judged on arm a's home slope only (never on ranked dev);
  - a0–a2 are rerun and checked once more, and every other arm uses the fixed recipe (run tag `_lr3`, set in the decision file; dev outputs carry the run tag and a hash of the run list, so the old a0–a2 outputs are never re-read); a second failure is INVALID;
  - recorded as an amendment before any ranked number is read.

## 7. Readouts and marks
- **Ranked dev:** role `rank` of the frozen manifest (whole families no teacher and no arm saw). **Home:** role `report` sets of the five C1 families. **Other report sets:** shown apart.
- **Coverage:** scored photos (no failure) ÷ the frozen manifest's photos, per family and overall. A dev part that is missing or never ran counts as missing photos.
- **Transfer slope (C1's definition, `c1_audit`'s within-family slope):**
  - slope = Σ_f Cov_f(n, a) / Σ_f Var_f(n), n = −e_B (natural log, W, U), a = c (seed mean);
  - moments place-equal within a family and photo-equal within a place; each family centred on its own means, no intercept (family fixed effects). A family therefore weighs by Var_f(n); each family's share Var_f(n)/Σ Var is printed.
  - Interval: 2,000 place redraws within families, seeds redrawn with places, then seed-widened (§6).
  - Arm a's ranked slope is printed next to every mark. Per-family slopes, the family-average part, per-seed slopes, and paired slope differences (c−a, c−b, b−a, d−b, d−c, c48−c) on the same draws.
- **Gains** (`c1_score.compare`: 10,000 place redraws, seeds redrawn, then seed-widened):
  - size error and AbsRel of every arm over B, over B + k_own, over B + the dev-oracle constant (diagnostic) and over each control;
  - label effect (b over a), diversity effect (c over b), d over b and c, c48 over c; each with its word (ahead / behind / not shown, `DEV_TIER.md` rule 5) and its MDE80 = 2.80 × the widened SE.
  - AbsRel of exp(c)·D_B is read from 1,024 stored quantiles of B's per-pixel log ratio. The readout prints the check against the exact AbsRel at c = 0.
- **Zoom follow (lead addition).**
  - Every dev photo is also run at a 1.5× centre zoom: its middle 1/1.5 of each side, not resized.
  - dz = median over the zoom box of ln D(zoom) − ln D(whole).
  - follow = 1 + dz/ln 1.5: 100% = depth on the same pixels unchanged (ideal); 0% = the zoom read as 1.5× nearer. Teachers follow 37–112%.
  - Reported for B and for every arm (student dz = dz_B + c(zoom) − c(whole)), with place-redraw intervals, plus the size error at the zoom. Reported only.
- **Marks.** Only arm c (ranked dev, its three seeds) carries PASS or KILL. b, d, c48 or the probe meeting the PASS conditions is reported, never promoted.
  - **PASS**, all of:
    1. c's slope ≥ .35 and its widened 95% lower bound > .15;
    2. **the one confirmatory contrast:** the paired ranked slope difference c − a (same place redraws, seeds paired and redrawn) has a widened interval above 0;
    3. c's size error ≥ 5% below B + k_own(c), widened interval above 0;
    4. leave-one-family-out: without any one ranked family, c's slope stays ≥ .25 and its gain over B + k_own(c) stays ahead (widened interval above 0). The InSpaceType H2 regrouping is reported beside it (not a condition).
    - A PASS is attributed to **consensus** ("consensus on diverse photos transfers better than GT-only") only if arm a's ranked slope is < .35. If a's ranked slope is also ≥ .35, the PASS is attributed to the **recipe** (ViT-S tower, crops, base B, fixed step), not to the label or to diversity.
  - **KILL:** c's slope ≤ .15 **and** its gain over B + k_own(c) is not ahead (widened interval not above 0), and only if the positive control says the kill is powered.
  - **UNCLEAR:** otherwise. This includes "kill not powered", a PASS that fails leave-one-family-out, and a slope ≤ .15 with the gain ahead (between-family transfer only: the within-family slope gives no credit for, e.g., learning indoor-versus-outdoor scale; the family-average part is printed).
- **INVALID (no verdict) if any of:**
  - ranked coverage < 99% of the frozen manifest's photos;
  - arms a, b or c lack seeds 0, 1 and 2;
  - **arm a's home slope < .20, or its widened interval is not above 0.** The tower cannot learn even where C1 did (.48), so this is a recipe failure, not evidence about transfer;
  - the runs differ in targets sha256, code digest, tower weights, last step, head, or any setting other than arm and seed (lr 3e-5 only under `_lr3`). The readout also exits 2 then;
  - `power.json` was written after the arms' dev output.
- **Positive control (planted, `readout.py power`):**
  - **Computed from B-only records on the ranked tier before any arm's dev output exists** (Y3's `moge2_vitb` `evaluate.py` records, or a B-only dev pass), never from an arm value; its sha256 is journalled first. It refuses B errors for < 99% of the ranked photos.
  - Applied a = k + β(n − k) + place noise + photo noise (k: the tier's best constant, power only). Noise SD = σ_rel × the family's within-family SD of n, split place_share : 1 − place_share.
  - **Calibration (review A F4; `readout.py calibrate`, `frozen.json`):** on C1's stored away records of ZEDD, RELLIS-3D (by drive) and FIORD (seeds 0–2 averaged, whole photos; 338 photos, 55 places), C1's within slope is .284 [.095, .404] (it reproduces `DEV_TIER.md` §5), the residual of a about that slope gives **σ_cal = .374** (pooled Σ_f Var_f(residual)/Σ_f Var_f(n); per family ZEDD .28, RELLIS-3D .80, FIORD .62) and **place_share = .619**. Context only: the seven benchmarks give σ = .43.
    - Truth noise in n (sparse lidar, FIORD's SfM scale, ZED stereo) is not separated; it lowers the slope a tower can show, which makes a false KILL more likely.
  - Grid: β ∈ {0, .15, .25, .35, .5}; σ_rel ∈ {.374, .5, 1, 2}; 200 replicates × 400 redraws. Each replicate applies every mark condition above (seed-widened for 3 seeds), with an independently planted arm a at β_a = .11 (C1's away slope) and .284 (C1 on the Gate-1 three).
  - **"Sees .35"** at σ_rel = max(1, σ_cal) = 1: |mean − .35| ≤ .05, P(slope ≤ .15) ≤ .05 and P(widened lower bound > .15) ≥ .80 at β = .35. **Kill powered:** also P(KILL | β = 0) ≥ .80.
  - P(PASS) at σ_cal is printed for β = .35 and .5. At a true β of exactly .35 it cannot exceed about .5, because the point must reach .35. `design_can_pass` is therefore P(PASS | β = .5, β_a = .11, σ_cal) ≥ .8 (review A proposed P(PASS | β = .35) ≥ .5, which no design can meet; confirmed by the lead 2026-12-28, together with: P(PASS | β = .15) ≤ .05 at σ_cal). If it is false, §9 states that this design can only KILL or leave UNCLEAR.
  - **Mac projection** (`power_projection/project.py`, `project.json`; a made-up tier with the frozen tier's places × photos, 3,036 photos, n spreads copied from C1's stored base errors of proxy sets; not the pre-registered power) [EST]:

    | σ_rel | β | mean slope (SD) | P(lower bound > .15) | P(gain cond.) | P(KILL) | P(PASS), a at .11 | P(PASS), a at .284 |
    |---|---|---|---|---|---|---|---|
    | .374 | 0 | −.002 (.020) | 0 | 0 | 1.00 | 0 | 0 |
    | .374 | .15 | .151 (.021) | .015 | 1.00 | 0 | 0 | 0 |
    | .374 | .35 | .350 (.019) | 1.00 | 1.00 | 0 | .495 | .365 |
    | .374 | .5 | .499 (.020) | 1.00 | 1.00 | 0 | 1.00 | 1.00 |
    | .5 | .35 | .348 (.029) | 1.00 | 1.00 | 0 | .465 | .19 |
    | 1 | 0 | −.002 (.054) | 0 | 0 | 1.00 | 0 | 0 |
    | 1 | .35 | .351 (.048) | .945 | .005 | 0 | 0 | 0 |
    | 1 | .5 | .498 (.050) | 1.00 | .26 | 0 | .065 | .06 |

    - So it sees .35, the kill is powered, and `design_can_pass` holds at σ_cal.
    - At σ_rel = 1 the gain condition almost never holds even at β = .5: a tower that noisy makes size error worse inside each family. RELLIS-3D's own σ (.80) is close to that.
    - A weak but useful tower (β = .15) is UNCLEAR, not KILL, because its gain is ahead.
    - The contrast c − a is resolved against a at .11 (P = 1.0 at β = .35), but only half the time against a at .284.
- **Recount:**
  - `readout.py export` writes `evaluate.py`-style records (`x38a_B`, `x38a_<run>`, `x38a_Bk_<arm>`; frames W and Z) for `judge.py` (Y3). A fresh agent recounts slope, contrast and gains with `judge.py`.
  - If judge and readout disagree on any mark condition (PASS, KILL or INVALID): point values must agree to 1e-6, and interval bounds within .005 (Monte Carlo; for gains .005 as a fraction, i.e. .5 points). A bound within that margin of its threshold (the readout lists them as `near_threshold`), or any larger disagreement, makes the mark UNCLEAR.

## 8. Budget (details: RUN_ORDER.md)
- **Cap 45 GPU-h.** Plan ≈ 35.4 GPU-h. Rates: Y1's measured ilab3 speeds × 1.2; tower speed [EST].
  - B on whole photos and crops: 11.9;
  - training (13 runs): 9.9, plus 0.4 of timing (two fresh 250-step runs);
  - C1 teacher labels: 2.1;
  - fp32 audit: 0.2;
  - dev: 2.3;
  - dev controls: 2.0 (0 if Y3 runs them anyway);
  - CPU steps and copies that hold a GPU: 3.6 (with the dev-tier dedupe);
  - reserve: 3 (it also covers a B-only dev pass for the power step, ≈ 0.35, if Y3's `moge2_vitb` records are not there).
  - Web labels: 0 (Y1's job).
- **Training ≤ 10 GPU-h.** At the assumed 70 views/s, 13 runs take 9.9, so training speed is the binding limit.
- **Decision D1** (before any fit, from the measured steady training speed and the GPU-h spent; no arm result exists yet; written to the decision file `$X/decision.json` as `{"run_tag": "", "cut": [...]}`): cut in this order until total ≤ 45 and training ≤ 10 (lead: d's seeds first):
  1. d2;
  2. d1;
  3. c48;
  4. d0;
  5. the reserve to 1.
  - If a, b and c with 3 seeds alone exceed 10 GPU-h (below 48 views/s), stop and ask the lead. The recipe never changes for speed.
  - The speed is `img_s_steady` of the timing runs: optimiser steps 50–250 of a fresh run with a hard 250-step cap, without loader start-up, monitor or saves; `wait_frac` shows a loader-bound rate, and the job header prints the CPUs.
- **Storage [EST]:**
  - ilab3 `$NG` peak ≈ 42 GB besides Y1/Y4 data (B's maps ≈ 21 GB, deleted once targets are built);
  - copied report-tier panels 6.72 GB on ilab3 (the ranked tier is read where it is);
  - `/common`: one 6.72 GB stage, then the C1 shards' stage (≈ 7 GB [EST]), one at a time, plus ≈ 3 GB of results.
  - Teacher labels and C1 shards are kept for P3.

## 9. What each outcome means
- **PASS (consensus).** Consensus scale from diverse web photos transfers through a small tower at ≥ .35 of the needed correction on unseen families, better than the same tower trained on GT-only C1 photos (c − a above 0), beats B's own constant, and does not hang on one family. It supports H1 for scale:
  - P3 can use the two-tower B + S design as the primary student;
  - map distillation becomes optional for the size-error claim.
- **PASS (recipe).** The same, but arm a's ranked slope is also ≥ .35: the transfer belongs to the recipe (ViT-S tower, crops, base B, fixed step), not to the label or to diversity. P3 may use the recipe; the consensus-label claim is not made.
- **KILL.** Per-photo consensus scale on about 58k diverse photos transfers no better than .15 on unseen families, and does not beat B's own constant (arm a's ranked slope printed alongside; C1's .11 was measured on other sets and another base and is context only). More weights on the same per-photo target cannot add information:
  - stop scale distillation from per-photo targets;
  - report a powered negative;
  - move effort to the focal route (X39, IDEAS_R1 1).
- **UNCLEAR.** A slope in (.15, .35); a slope ≥ .35 without the gain, the contrast or leave-one-family-out; a slope ≤ .15 with the gain ahead (between-family transfer only); or a kill not powered:
  - report it, with the conditions not met;
  - the lead decides whether an extension (longer training at the same photos, or more photos as H5) is worth its GPU-h. An extension scored on the same ranked tier is exploratory [P]: its mark is post hoc and cannot turn UNCLEAR into PASS. Only a new pre-registration on a tier no X38a output has touched can.
- **If `design_can_pass` is false** at the real tier (`power.json`), this design can only KILL or leave UNCLEAR, and the report says so before any arm is read.
- **Secondary readings (reported, none change the mark):**
  - b and a are called equivalent only if the widened 95% interval of the b-over-a gain lies within ±M, M = that comparison's printed MDE80 (about 12–15% on this tier, `DEV_TIER.md` §4): then consensus labels are as good as truth for learning scale at this resolution. b behind a: label noise costs.
  - c over b is 'ahead', 'behind' or 'not shown' (`DEV_TIER.md` rule 5). 'Not shown' is never read as "diversity does not help".
  - c48 vs c: probability head vs regression (AGENTS §5). The contrast also changes the target parameterisation (cat48 predicts c directly; reg predicts ln S) and the start (cat48 starts at exactly c = 0, reg at ln S₀ + δ), so it does not isolate the head. A tie still discharges the duty for the distribution form, not for the compatibility form.
  - Zoom follow: does crop transport move the student toward 100% where B under-follows?
  - Home slope vs ranked slope: the C1-style memorisation gap.

## 10. Failure handling
- Every job prints HOST/JOB/GPU and `EXIT <code>`. Success is the exit code plus `done.jsonl` or `DONE.json`, never file existence.
- **Labels:**
  - `label.py` rules; a photo with fewer than 3 usable teachers is dropped and counted (§4);
  - a teacher failing > 5% of a shard stops that shard (Y1);
  - a label directory whose precision differs from §4 stops the target build (exit 2);
  - an fp32 audit FLAG (§12.3) stops X38a before targets.
- **Copies:** a stage that fails its checksums is not used; the copy is redone.
- **B check:** a median above .01 (§4) stops X38a before training.
- **Base run:** a shard with > 5% failed views is not marked done; the job exits 3.
- **Training:**
  - resumable from `state.pt` (same settings only);
  - more than 50 non-finite gradient steps in a row stops the run, which is rerun once with the same seed after a recorded fix;
  - a run that fails twice: the arm is reported "not run". No verdict without a, b and c.
- **Targets:** exit 6 while shards wait for labels (rerun later); the merge exits 2 on a missing part, a training row without teachers or a failed B check.
- **Dev:**
  - photo failures are counted per set;
  - outputs are named by the run tag and a hash of the run list, so a rerun or an amendment never meets "exists: nothing to do" for other runs;
  - ranked coverage < 99% of the frozen manifest makes the verdict INVALID (missing parts count as missing);
  - a missing control is reported missing, never imputed.
- **Partial results** are kept. "Stopped, not finished" is not a kill (D92).

## 11. Not claimed
- No final-test claim.
- No benchmark number.
- No claim that the student beats any public model.
- Teacher-overlap families (home) never support a transfer claim.
- Latency is not measured.

## 12. Lead decisions (2026-12-28) and what stays open
1. **Hosts: decided.** All X38a data lives on ilab3; ingest and the report-tier panel list run on ilab1 (`RUN_ORDER.md` §1).
2. **Copies: decided.** The lead copies C1's shards (≈ 7 GB [EST]) and the report tier's panels (the C1 gate and stop frames: 1,968 files, 6.72 GB, measured by Y3) to ilab3, node to node or through `/common` (≈ 29 GB free).
   - The ranked tier needs no copy: ZEDD, RELLIS-3D and FIORD are on `/common`; InSpaceType, CARLA, Infinigen and ORAD-3D are on ilab3 (`DEV_MANIFEST.md`).
   - Each copy keeps its absolute path, so the dev manifest works unchanged.
   - Commands and checksums: `RUN_ORDER.md` 1.4–1.5.
3. **bf16 for the three MoGe-like teachers: accepted** on the smoke evidence. **Pre-registered fp32 audit** (`x38a.sbatch audit`, `build_targets.py audit`):
   - **Photos (review B F1, lead decision):** 500 C1 train-site photos, stratified: 100 per family for each of the five families, seeded (seed 0); each family's sites are shuffled and taken round-robin, so the photos spread over as many sites as possible (`build_targets.py audit-list`). They are copied into their own image shard (990000, in `$NG/x38a/audit_fp32`) and labelled again in fp32 by the three teachers; the ids are listed in `audit_keys.json` and `audit.json`. (Shard 900000 alone would have been mostly ARKitScenes: keys sort by family.)
   - **Errors:** for teacher t and photo p, e = median(ln d_t − ln d_true) on pixels valid in both (≥ 100). The same is done for the five-teacher consensus as X38a builds it (bf16 mix) against an all-fp32 consensus. Δ per family is reported too.
   - **Statistics:** Δ = site mean of (|e_bf16| − |e_fp32|) (photos equal within a site, sites equal), with a 95% interval from 2,000 site redraws; flip = |e_bf16 − e_fp32| per photo.
   - **Mark:** **ACCEPT** if, for each of the three teachers and the consensus:
     - |Δ| ≤ .005;
     - the Δ interval lies inside [−.01, .01];
     - the median flip ≤ .005;
     - the 95th percentile flip ≤ .02.
   - **Else FLAG:** X38a stops before targets, and the lead chooses between fp32 relabelling of the three teachers (≈ 15 GPU-h for X38a's photos [EST], over budget) and going on with bf16 reported as a deviation.
4. **Seeds: decided.** 3 per arm (c48: 1). d's seeds are the first cut (§8).
5. **Recipe: decided.** Fixed learning rates (Block D values), with the one pre-registered home-only ×3 fix (§6).
6. **N_web: decided.** All 59,000 Open Images photos except `dev_holdout` (§3).
7. **Crop share: decided.** p_full = .5, 2 crops, zoom 1.2–2 (frozen).
8. **Open: CPU steps** run in the GPU template and hold a GPU (≈ 3.6 GPU-h counted, including the copies). A GPU-free partition, if allowed, saves it.
9. **Dev manifest: frozen** (Y3, sha256 `0c64d07b…c2174`, in `frozen.json`). Ranked tier 446 places / 3,029 photos, nothing copied; report tier copied from ilab1 (6.72 GB).
10. **Review A (statistics), lead decisions:** the c − a contrast is the one confirmatory secondary contrast and part of PASS; PASS 'recipe' vs 'consensus'; KILL needs the gain not ahead; lower bound > .15 and leave-one-family-out; seed-widened intervals; σ calibrated on C1's records (§7); crop share fixed; extensions exploratory; the manifest pinned. F6–F10 applied (equivalence by MDE80, recount margins, dedupe against the dev tier, k_own wording, the stop-photo exception).
11. **Review B (engineering), lead decisions:** stratified fp32 audit (above); dev outputs named by run tag and run-list hash, the readouts read only the decision file's runs; coverage against the frozen manifest; targets exit 6, merge gates and the automatic B check; steady timing with a hard cap; `DEV_MANIFEST` required; every run checked for the same targets, code, weights and settings. F8 (c₀ reported), F9 (a finished run is a no-op; the bias fields survive a resume), F11 (acquire.py's pHash) and the F7 wording applied. F10 (a prefetch thread in `base_run.py`) is not done: it changes the GPU path untested, and the budget holds without it.
12. **Decided by the lead:** `design_can_pass` uses P(PASS | β = .5) ≥ .8 instead of review A’s P(PASS | β = .35) ≥ .5 (§7), and additionally requires P(PASS | β = .15) ≤ .05 at σ_cal.
