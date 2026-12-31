# X38 P3 pilot: pre-registration, v1 (branches conditional on P2, X38a and X39)

**Status:** v1, designer Y8, 2026-12-29: v0 plus the lead's answers of 2026-12-29 (marked "lead"). Nothing has run; not frozen; not committed. A reviewer reads it after X38a, P2 and X39 report; it is frozen only after that review and the lead's sha256; no P3 training job starts before then. [EST] = estimate.
**Sources:** NEXTGEN `PLAN`, `REVIEW_PLAN_v1`, `STATE`; nextgen `DEV_TIER`, `DEV_MANIFEST`, `TRAIN_SPEED`, `configs/`; X41, X38a (`RULES`, `DECISION_D1`), X39 `RULES`, `P2_RULES`, `UNIK3D_FAILURES`, X42, X37.
**Protocol of every mark unless stated:** size error |e| (e = median ln(pred/truth)), raw metres, camera U, whole photo, level top, ranked dev tier of the frozen manifest (sha256 `0c64d07b…c2174`; 7 families, 446 places, 3,029 photos), student EMA at the fixed last step.

## 1. Question and fixed elements
- **Question (H1).** Does a MoGe-2 ViT-B student (≤ 0.40× MoGe-2 L's weights), trained on five-teacher consensus maps over ≈ 97k unlabelled web photos, beat MoGe-2 L + .0407 ln on whole families no teacher or student saw? X41 [E]: the start is .142 vs .115, and the B–L gap is mostly the focal estimate.
- **Student and recipe:** `configs/base.json` at the frozen commit, no tuning on dev: MoGe-2 ViT-B init (104.7 M, sha256 `16b8110e…`); 4,000 steps × 32 views; layer-wise lr decay; decay toward the initial weights; bf16 encoder; batch 2/GPU, no checkpointing; 1,200–3,600 tokens; EMA .999 read at step 4,000, never a best step.
- **Teachers (U):** `moge2`, `metricanything_pointmap`, `foundationgeo`, `unik3d`, `unidepth_v2`. Depth Pro 2 H stays out (owner default); if admitted later, it is not added to P3.
- **Pool:** web shards 0–98 (Open Images 0–58, Commons 59–98), split `train` (`dev_holdout` and the dev-tier dedupe drops out), fixed hash order. **A photo needs ≥ 3 of the 5 teachers usable after the §2 rule, including MetricAnything** (lead 2026-12-29, replacing the earlier ≥ 4 ruling and base.json's "all five"; photos with exactly 3 are counted in R2), so UniK3D's urban/telephoto failures are not excluded by that alone; it also needs a usable MetricAnything label (lead, confirmed: all arms share one pool; drops counted). ≈ 97k photos [EST]; the exact count comes from the pool pass (run order R2). The 25k/50k subsets are the first N of the same order (nested). The pool is identical for every pseudo-label arm except the GO factorial (§3).
- **Tiers:** the dev tier **ranks only**; it is partly SPENT and already read by X38a and P2, so no P3 number is final evidence. The report tier (C1 home sites) is read only for the home-vs-away transfer slope. P3 reads neither the 7-benchmark report suite nor the final test (`FINAL_TEST.md`, pending, Y9).

## 2. Target sanity rule for teachers without their own mask (every arm; frozen before any P3 output)
- **Rule** (`target.far_ratio: 10`; off by default, so X38a and P2 code paths are unchanged). M = selected teachers with their own mask, G = their gate. For p in G, r(p) = median of L_t(p) (log depth) over t ∈ M valid at p. A teacher u without a mask (`unik3d`, `unidepth_v2`) is invalid at p if L_u(p) > r(p) + ln 10. If u loses > 50% of its valid pixels in G, it is dropped from that photo (survivors would be a biased subset of a whole-photo failure). One-sided (far), as the documented failure is far bias. Labels on disk are unchanged; the rule acts at target build.
- **Every arm alike:** it acts on consensus (U and K labels), the factorial cells, T100's scalars and the pool rule; on `single:metricanything_pointmap`'s target (own mask) and GT-only it is a no-op.
- **Why 10× (UNIK3D_FAILURES.md):** on passing photos the no-mask teachers sit ≈ 1.2× from the masked ones (`unidepth_v2` 5.5 m vs 4.3–4.6 m); on failing photos `unidepth_v2` gives ≈ 660 m vs the masked teachers' 33–45 m (15–20×) and UniK3D ≥ 1,017 m vs 3–45 m (≥ 22×) (medians over photos, not per-photo pairs [EST]). ln 10 = 2.30 is ≈ 8 SD of the web consensus correction (sd .289 ln, X38a merge), so honest disagreement should rarely reach it [EST: per-pixel spread not measured; the preflight prints it].
- **Known miss:** `unidepth_v2` at 205 m vs ≈ 40 m (5×) passes; this is a gross-failure filter, not a bias correction.
- **Interaction with the ≥ 3-of-5 pool rule:** UniK3D-failure photos (0.51% Open Images, 0.18% Commons) enter with at most 4 teachers. On them `unidepth_v2` (≈ 660 m) is this rule's main target; where it is dropped (> 50%), the photo keeps the 3 MoGe-family teachers and stays in the pool; R2 counts these photos. Elsewhere the rule acts on the ~2% of passing photos with `unidepth_v2` medians ≥ 300 m and on far or sky-bleed pixels.
- **Worked example:** masked teachers 45, 33, 40 m → r = ln 40 = 3.689; `unidepth_v2` 660 m → 6.492 − 3.689 = 2.80 > 2.30: invalid. 5.5 m vs r = ln 4.5 → .20: kept.
- **Reporting and checks:** counts per teacher, source and stratum. If the preflight shows > 5% of pool photos losing a teacher, ask the lead before training (no dev number involved). Before the freeze: implement in `targets.build_target` with a unit test of the worked example.

## 3. Arms and GPU-hours
- **Per run:** 128,000 views ÷ 3.28 views/s/GPU (TRAIN_SPEED bench) = 10.8 GPU-h, ÷ .93 (P2(a)'s real-run overhead) ≈ **11.7** [EST]; + dev U+K .9 [EST] = **R = 12.6**; + report tier .6 = **R+ = 13.2**. ≈ 5.9 h wall on 2 GPUs [EST; 2-GPU DDP not measured]; the 8-GPU group limit (shared with X38a, P2, labelling) allows ≤ 4 runs at once.
- **Fixed, 5.0:** comparator dev records 4.0 [EST] (`unik3d_b`, `unidepth_v2_b` U+K; `moge2` K; `metricanything_pointmap` U+K; `moge2_vitb` report tier) + preflight 1.0 (50 steps per config: pool counts, §2 counters, K labels, GT shard format).
- **Cap** 120 GPU-h (PLAN), reserve ≥ 5. U labels already made are sunk (P1/X38a), not counted; new K labels count (lead).
- **Size cap (lead):** 0.40 × MoGe-2 L counted with X41's counter (`sum(p.numel())` of the loaded network, `X41_comparators/code/params.py`): 0.40 × 326,209,221 = **130,483,688 (130.5 M)**. Every arm's checkpoint is recounted with the same counter before its dev read; an arm above the cap is reported, never a claim candidate.

| Id | Config | Photos | Seeds | Role | Counted params | GPU-h each |
|---|---|---|---|---|---|---:|
| **C100** | `p3_consensus` | pool (≈ 97k) | s0, s1 (+ s2 by branch) | **primary arm** (H1, G1) | 104,743,592 (MoGe-2 ViT-B, X41; 0.321×) | 13.2 |
| C25, C50 | `p3_consensus` + `--set data.max_photos=25000` / `50000` | nested 25k / 50k | s0 | learning curve (H5), matched steps | as C100 | 13.2 |
| MA | `p3_single_best` | pool | s0 (+ s1 by branch) | consensus vs the single best teacher; also P4's label cost (1 teacher vs 5) | as C100 | 12.6 |
| GT | `p3_gt_only` | C1 train sites (X38a arm a: 12,046 rows, 1,573 places; P3 count [EST]; CARLA and PanoInfinigen out) | s0 | diverse pseudo-labels vs truth from few places; C1-type memorisation | as C100 | 13.2 |
| T100 | X38a's recipe unchanged (frozen B + ViT-S tower, 2,000 × 96 views, crops), on the pool's consensus scalars (§2 applied) | pool | s0–s2 | only if X38a PASSes: scale-path-only student | 104,743,592 + tower ≈ 22 M (X38a [EST]; ≤ 35,103,656 = whole MoGe-2 ViT-S) ≈ 126.7 M [EST], must be counted | ≈ 9.5 in total (B base runs on Commons ≈ 7.0, scaled from X38a's 12.84; training 3 × .6; dev .5) |
| X00, X0F, XK0, XKF | `p3x_exif_consensus`, `p3x_exif_focal`, `p3x_exif_priv`, `p3x_exif_priv_focal`, each `--set steps=2000 --set optim.warmup=200` (P2(b)'s tested schedule) | the **EXIF pool**: Commons photos in X39's trusted set T − M10 only (lead; key list from X39's `photos.csv`), with ≥ 3 of 5 teachers usable after §2 in both U and K and a usable MetricAnything label (same photos in all 4 cells) | s0 | only if X39 says GO: H2 × H4 factorial, **secondary**; not comparable with C100 (other pool, half the steps), never a G1 candidate | as C100 | 6.7 each (5.8 training + .9 dev) [EST], plus K labels for ≈ 39k photos × 5 teachers ≈ 6.4 [EST] |

**Not run** (configs kept, marked NOT RUN): `p3_random` (H3 dropped for scale, REVIEW §3: under squared log loss its expected gradient is the consensus); `p3_factorised` (a shape question; shape is near-saturated); `p3_consensus_exif` and `p3_consensus_priv` (superseded by the EXIF-pool factorial, lead).

## 4. Branches (precedence P2 → X38a → X39; arm lists fixed before any P3 training)
**P2 (gate):**
- **PASS:** P3 runs as planned.
- **UNREADABLE** ((b2) passed): P3 runs with the caveat "P2 did not show that the stored-label recipe transfers per-photo information beyond a global log-scale offset"; C100's away transfer slope becomes a required line next to G1, and a per-photo transfer claim needs its lower bound > 0.
- **FAIL:** P3 does not start (P2 §6); attempt 2 changes the recipe for all P3 arms alike, by amendment. If P2 fails twice and X38a PASSes, the lead may run T100 alone (it does not use the full-student recipe).

**X38a × X39.** GPU-h include the fixed 5.0; the rest of the cap is reserve.

| X38a ↓ / X39 → | DROP or BIAS ONLY | GO |
|---|---|---|
| UNCLEAR | C100 ×3, C25, C50, MA ×2, GT = **109.4** | C100 ×3, C25, MA, factorial (4 cells) = **103.6** |
| PASS (recipe: arm a's slope also ≥ .35) | C100 ×3, C25, C50, MA, GT, T100 = **106.3** | C100 ×3, C25, MA, T100, factorial = **113.1** |
| PASS (consensus) | C100 ×3, C25, C50, MA ×2, T100 = **105.7** (no GT: X38a's c − a already answered it) | as PASS (recipe) = **113.1** |
| KILL | C100 ×2, MA, GT = **57.2** | C100 ×2, MA, GT, factorial = **90.4** |

- **KILL (lead):** run the minimal P3. P3's question (a full-map student with a focal head on diverse photos, against a single teacher and against truth) differs from X38a's (a scale tower on frozen B). With GO the factorial also runs, because X38a says nothing about H4.
- **UNCLEAR:** T100 not run; any X38a extension is the lead's separate, exploratory decision.
- **DROP (lead):** no H2 arm either. K-mode targets only matter if the teachers' focal error is large, and DROP says it is not. This supersedes X39 §9's DROP line for P3. **BIAS ONLY (lead):** no extra arm and C100 unchanged; the per-class focal biases b_c are recorded as a finding in `P3_RESULT.md`.
- **Cut order** if the preflight's measured speed projects a branch above 120: C50 → GT → MA s1 → the factorial (whole; never a partial 2×2) → C100 s2 → MA s0. C100 s0, s1 and C25 are never cut; still over → stop and ask the lead. Under KILL, C100 ×2, MA and GT are never cut.
- **Reserve:** resumption and re-evaluation; a full rerun needs a lead ruling; nothing is added after any P3 dev read.
- **Launch:** C100 s0, s1 are in every branch and may start once P2 passes; every other arm waits for its verdict.

## 5. Marks (counting: `judge.py`)
- **Counting:** photos equal in a place, places equal in a set, sets equal; 10,000 place redraws (seed 20261223), seeds redrawn with places; a set counts only with ≥ 99% valid maps for both arms; words ahead / behind / not shown. Seed widening as X38a §6 (both half-widths × √(k/(k−1))), unwidened also printed. Contrasts with a 1-seed arm are descriptive only (the judge gives them no seed noise). Every ranking call also needs no `hangs_on` set and a printed planted MDE80.
- **Example:** `judge.py <records> --cand=C100_s0+C100_s1(+C100_s2) --ref=const,metricanything_pointmap,moge2_vitb,unik3d_b,unidepth_v2_b,vitb_k --sets=<7 ranked> --cams=U,K --metrics=e,rel,al,d1,f`. `vitb_k` = `moge2_vitb` with each signed e shifted by k_own = median over C100's training photos of (consensus log-scale − B's label log-scale), from labels only (P2's `p2_offset.py` generalised).
- **Pre-designated primary arm: C100.** G1 is read on C100, not on a best arm picked afterwards. Another arm becomes P4's target only if its paired gain over C100 is ahead and it passes the guards. Under X38a PASS: fixed sequence C100 → T100 (lead).
- **Seed widening:** X38a's rule as above (lead).

**G1 (PLAN), all of:**
1. C100 over MoGe-2 L + .0407: point ≥ 10%, and the widened 95% interval above 0.
2. Ahead of the public MetricAnything model (`metricanything_pointmap`, not the MA arm).
3. C100 (seed mean) over C25_s0: point ≥ 3%.

- **Power [EST]** (DEV_TIER: place SE 2.16; C1 seed SD 4.4–5.8%): widened half-width of (1) ≈ 8.5–10.0% with 2 seeds, ≈ 7.2–8.4% with 3, so the 10% point binds and a third seed mainly steadies the point. Recomputed before the freeze from P2(b)'s two seeds (NEXTGEN's first seed spread).
- **G1-NI fallback (REVIEW §1):** (1) and (3) hold, (2) fails, and the widened lower bound over MetricAnything is > −5% → P4 may proceed with the claim "beats L + constant and every same-size model; non-inferior to MetricAnything" (the final δ is `FINAL_TEST.md`'s).
- **(1) and (2) hold, (3) fails:** P4 without photo scale-up. **Kill (PLAN):** no arm read with ≥ 2 runs beats B + k_own by ≥ 5% with widened interval above 0 → stop scale-up, report. **Otherwise UNCLEAR:** report; the lead decides; any further arm on this tier is exploratory.
- **Same-size comparators (claim targets, not gates; X41 counts):** C100 vs UniK3D-B (117,233,804), UniDepthV2-B (114,421,379), MoGe-2 ViT-B (104,743,592), U size error; "beats every same-size model" = all three ahead (intersection-union test). AbsRel, δ1 and the S models reported; Depth Pro 2 S/B not measured.
- **Harm guards** (as P2 (b2), vs the untouched B; for C100 and any proposed P4 target): camera-K size error (6 sets; InSpaceType has no K), AbsRel U, aligned AbsRel U, δ1 U. FAIL = point > 2% worse and interval excludes 0; a FAIL blocks that arm from P4. T100 has no K path (its K guard: n/a).
- **Secondary contrasts (paired, with MDE80):** C100 vs MA; C100 vs GT (+ GT's home−away slope gap); T100 vs C100, which sets P4's architecture (C100 if ahead; else the lead weighs cost: the scale path needs ≈ 1000× less storage). Under GO, the EXIF-pool factorial (secondary; its four cells only): H4 = `X0F_s0+XKF_s0` vs `X00_s0+XK0_s0`, H2 = `XK0_s0+XKF_s0` vs `X00_s0+X0F_s0` (each side averages over the other factor; widened as k = 2; interaction descriptive); H4's direct measure is the focal error `f` (U) on the six sets with K. MDE80 ≈ 14–17% between 2-run sides at full length [EST], likely wider at 2,000 steps; "not shown" never means "no effect".
- **Reported, never marks:** away (ranked) and home slopes (base `moge2_vitb`); per family, LOSO, sets as sample; real-only (Infinigen is 300 of 446 places); regroupings `h2`, `blocks`, `seq`, `room`; §2 counters; coverage and failures; zoom follow; parameter counts vs the cap.

## 6. Learning curve (H5)
- **Design:** C25, C50, C100 share the target and the 4,000 × 32 views (matched optimiser steps) on nested photos: ≈ 5 passes over 25k, ≈ 1.3 over 97k [EST].
- **Decides:** G1(3); P4's photo count (C100 − C25 point < 3% → no photo scale-up; ≥ 3% with C50 between → scale-up to 400k; otherwise the lead decides); and memorisation (a home−away slope gap wider at 25k than at 100k means repeats teach places, C1's failure).
- **Caveat:** C25 and C50 have one seed, so the 3% rule is a pre-registered point rule for an engineering choice, not a claim; 3% is below every MDE here.

## 7. Groundbreaking vs incremental
**If G1 passes, the honest claim (dev, not final):** "On seven data families that no teacher or student trained on (446 places), with no camera given, a student of 104,743,592 counted weights (0.321× MoGe-2 L; T100 ≈ 0.39× [EST], counted before any read) has ≥ 10% lower raw metric size error than MoGe-2 L with its best global constant, with a seed-widened interval above 0. It was trained only on ≈ 97k unlabelled web photos labelled by five public teachers."
It is a ranking-tier result on a partly spent tier; only `FINAL_TEST.md` can make it a claim.
- **Groundbreaking needs, in addition:** the fresh final test confirms superiority over L + constant and every same-size model, and non-inferiority or better to MetricAnything (3× the weights, ≈ 20M images vs ≈ 0.5% of that here); an away slope ≥ .35 with no home−away gap (overturning C1's .11: scale learned, not places); consensus ahead of the single best teacher (multi-teacher metric distillation, not just distilling MetricAnything); and it holds indoors.
- **Incremental if:** it beats only B or B + k_own; the gain is a constant; it hangs on a synthetic family; MA ties C100; or the win is dev-only.
- **Even then it would not establish:** beating every major model (Depth Pro 2 H excluded; with K the ensemble is not shown ahead of Depth Pro 2 H, X37; report suite unread); a new method (MetricAnything, Depth Pro 2's EXIF focal net, YOLO26-depth's factorised targets, Distill Any Depth exist); generality beyond these 7 families; a fix for shared failures (≈ 7% of photos where ≥ 4 teachers fail alike, X42 [E]); latency or phone deployment (Commons is heavy in interchangeable-lens cameras).

## 8. Failure handling and integrity
Success = exit code plus `done`, never file existence. A run failing twice is "not run"; an arm missing a pre-registered seed has no mark. Ranked coverage < 99% makes that arm INVALID; missing comparators are reported missing, never imputed. Every dev read and a GPU-h ledger go in `P3_RESULT.md`, with P2's stop rule at the 120 cap. After any P3 output, nothing changes without a written amendment before the next read. Never the best seed or a seed ensemble. No login name in any file.

## 9. Run order and checks before the freeze (no dev read in any of them)
- **R1:** §2 rule in `targets.build_target` (`target.far_ratio`), with a unit test of the worked example.
- **R2:** pool pass (CPU): eligible keys under "≥ 3 of 5 after §2, MetricAnything among them", for the main pool and for the EXIF pool (X39's T − M10 key list, U and K). Counts by source and stratum, including UniK3D-failure photos kept vs excluded. The trainer reads the key list (it replaces base.json's `pool_teachers`, all five), with a test.
- **R3 (GT label view; lead):** X38a's ingest wrote the C1 truth as `$NG/x38a/gt/shard-%06d.tar` (teacher `gt`, cam K; photo json with family, part, place, split), next to the C1 image shards 900000–900012 under `$NG`. The trainer reads GT through `p3_gt_only` (`kind: gt`, root `NG_GT`) and expects `<NG_GT>/images/shard-*.tar` plus `<NG_GT>/labels/gt_K/shard-%06d.tar` listed in `labels/gt_K/done.jsonl`. **Before any GT-only run, including its preflight:**
  - **R3a:** write a `gt_K` label view at `NG_GT`: per-shard symlinks `labels/gt_K/shard-%06d.tar` → `$NG/x38a/gt/` and `images/` → the C1 image shards, plus a `done.jsonl` naming each linked shard. No copy, unless the links fail R3b; a copy then counts against disk and is logged.
  - **R3b:** format check: a unit test on a synthetic shard in X38a's layout through the same view. Then a CPU index check on ilab3: shard sha256s equal the originals; ≈ 12k train photos [EST]; 0 photos of ranked families or C1 gate/stop sites; `gt_K` readable; family and place present.
- **R4:** K labels on the EXIF pool (GO only).
- **R5:** preflight, 50 steps per config to be run; comparator dev records.
- **R6:** parameter counts of every arm with X41's counter.
- **R7:** C100 s0 and s1 once P2 passes; every other arm after its verdict.

## 10. Remaining items for the reviewer and the lead
1. Resolved by the lead: ≥ 3 of 5 after §2 (MetricAnything required), so UniK3D-failure photos where unidepth_v2 is also dropped stay in with the three MoGe-family teachers.
