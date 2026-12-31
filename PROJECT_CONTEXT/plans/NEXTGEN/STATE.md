# NEXTGEN state (team lead, OpenCode session; updated 2026-12-28)

Goal (owner 2026-12-28): beat the major metric-depth models with a smaller model. Plan: `PLAN.md`. Owner words: `research_autonomy/context/driver/OWNER_2026-12-28.md`.

## Done
- Context read; inputs written: `CAPABILITIES.md`, `DATA_SUPPLY.md`, `research_autonomy/context/online/SOTA_SCAN_2026-12-28.md`.
- X37 (CPU, stored records, [E]): all-6-teacher equal-log ensemble, whole photos, U size error .083 = 28.7% [23.8, 33.5] better than the best single model chosen leave-one-set-out, 33.2% better than MoGe-2 L; K .074 (not ahead of Depth Pro 2 H alone). `research_autonomy/experiments/X37_teacher_ceiling/RESULT.md`.

## Running (subagents, code only, no GPU)
| Id | Task | Output |
|---|---|---|
| critic | adversarial review of PLAN v1 | `REVIEW_PLAN_v1.md` |
| Y1 | labeler, models.py wiring (moge2_vitb/vits, depthpro2_h gated) | `research_autonomy/code/nextgen/label.py`, `shards.py` |
| Y2 | student trainer (DDP, targets, augment, configs) | `research_autonomy/code/nextgen/train_student.py` … |
| Y3 | evaluation + dev tier | `research_autonomy/code/nextgen/evaluate.py`, `judge.py`, `DEV_TIER.md` |
| Y4 | photo acquisition (Open Images, YFCC EXIF), dedupe | `research_autonomy/code/nextgen/acquire.py`, `ACQUISITION.md` |

## P0 cluster facts (2026-12-28, owner logged in)
- Slurm group limit gres/gpu=8, mem=768G, node=1 (all jobs on ONE node at a time). Default partition: ilab1-2 8× A4500 20 GB; ilab3 8× RTX 4500 Ada 24 GB; ilab4 8× RTX PRO 5000 Blackwell; rlab2 4× A100; rlab3-4 A4000; rlab6 A5000; rlab7 7× A6000. The `guest` partition (RTX PRO 6000 Blackwell, H200) needs account `guest`: not ours.
- Disks: ilab1 /freespace 561 GB free (ours: train 48 GB, x1 55 GB, mirror 25 GB…); ilab3 /freespace 3.3 TB free (ours ~420 GB incl. fresh_test 185 GB, datasets 34 GB, train 41 GB); /common/users/$USER 71 GB used of 100 GB.
- Chosen home node: **ilab3** (disk + data). Occupancy at check time: rlab2's 4 A100s all taken by one user; ilab4 4/8 taken; ilab3 5/8 taken. GPU contention, not budget, will set the pace.
- Weights on iLab (`$VO/weights/hf/hub`): MoGe-2 L / L-normal / B-normal / S-normal, MoGe-3 L, MetricAnything pointmap, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L, DINOv2-B/L, plus SAM2.1, SigLIP2, Grounding-DINO, V-JEPA2; Depth Pro 2 H under `$VO/weights/apple`. (An old MIT-era `Ruicheng/moge-2-vitl` copy exists: never use it to get round the licence change.)

## Lead decisions 2026-12-28 (evening)
- Plan review adopted (REVIEW_PLAN_v1.md): X38a scale-path decisive test first; rank only on families no teacher trained on + InSpaceType indoor; fresh test = only evidence; same-size comparators; H3 dropped for scale.
- Acquisition (ACQUISITION.md §11): YFCC out (metadata under an unsigned Webscope agreement; no no-login EXIF); Commons = EXIF source for X39; licence policy `all`, recorded per photo, publish examples only from BY/CC0/PD; 16:9 photos get no fov_x_exif; Southampton 80 km; New England = drop Maine + NH until plot coordinates; dev_holdout 2% of photographers.
- Open Images 60k download STARTED on ilab3 19:18 EST (keep-job 72; `$NG/logs/STATUS`); dedupe against moge_eval, g1, zedd, rellis, fiord.
- Labeler GPU smoke: Slurm 2131231 on ilab3 (7 teachers × U, fake-K, bf16).
- IDEAS_R1.md (I1): five directions; idea 1 (focal as rescale) running as X40 (CPU); ideas 2 and 4 folded into X38a as a training rule and one sensitivity arm.

## Results / status 2026-12-28 night
- Labeler GPU smoke PASSED (X38 SMOKE_RESULT.md): 7 teachers, 40/40, bf16 for MoGe-like teachers (≈3× faster, median Δ log-scale .004). 5-teacher label ≈ .49 s/photo on RTX 4500 Ada.
- X40 (focal as rescale): UNCLEAR. K mode already acts like a partial rescale (slope ≈ .75, R² ≈ .94); no shift overshoot on six sets; HAMMER K harm not explained by it. RELLIS-3D untested (no stored fov).
- Y2 trainer and Y3 evaluation committed (71c2b1d5, 6660f73b); fresh code review R1 running.
- InSpaceType eval set downloaded to ilab3 (12.3 GB, CC BY-SA 4.0; indoor dev), unzipping.
- Open Images: 12k/60k at 19:25, ~40 photos/s.

## Status 2026-12-28 ~20:15 EST
- Open Images: 59,000 photos sharded on ilab3 (59 shards, 18 GB; 814 wait for a partial shard); dedupe vs 9,442 exposed-eval hashes done. Labelling by 6 models (Slurm 2131311–2131319, 3 GPUs free at start).
- Commons: metadata dump (18.9 GB) downloading to $NG/meta/commons, then 40k EXIF photos (3:2, 4:3).
- InSpaceType: on ilab3, ist_check passed; dev family with 74 place proxies (runs of same space type); scored U whole-photo only (no intrinsics).
- Y2 R1 fixes committed (af6d050b); round-2 decisions sent (mask-loss margin 3 logits; view aspect within ×/÷1.33, stretch ≤ 4× area, else centred view).
- Y3 R1 fixes committed (191fba2f); Y3 now builds the frozen dev manifest on iLab ($VO/ng_dev/manifest.json).
- X38a RULES + RUN_ORDER drafted (Y5): 3 seeds, ~35 of 45 GPU-h; two fresh reviewers (A stats, B engineering) running before freeze.
- Y6: extra comparators (UniK3D/UniDepthV2 S/B, DA3 metric, MoGe-3) in a separate env.

## Status 2026-12-28 late
- Dev manifest FROZEN: $VO/ng_dev/manifest.json sha256 0c64d07b9aaae55a197d1da6afb9d0b8e7d2eb706c6b2bc4fd8863798c4c2174 (DEV_MANIFEST.md, 3cb2c3c1). Ranked: ZEDD 46/46, RELLIS-3D 5/200, FIORD 4/92, InSpaceType 74/1,260, CARLA 8/480, Infinigen 300/591, ORAD-3D 9/360 = 446 places / 3,029 photos, all readable on ilab3. Report-only C1 sites on ilab1 (1,968 files, 6.72 GB) to copy.
- Note: Infinigen2 is a ranked family, so IDEAS_R1 #5 (train on Infinigen2 renders) conflicts with the tier; needs another synthetic family if pursued.
- Slurm group node=1: while label arrays hold ilab3, no Slurm job starts elsewhere; small GPU work goes to idle desktops (owner-approved).
- Y6 comparators committed (1179957f); X41 same-size comparator table running on desktops (≤ 4 GPU-h, [E]).
- X42 (IDEAS_R1 #4 CPU pre-check: mode vs mean of teacher scales; #2(b) pooling feasibility) running.
- Y5 applying reviews A+B + manifest pin + non-npz readers; Y2 trainer CUDA smoke (desktop now, ilab3 DDP queued).

- X42 DONE (2f9fc262, [E]): IDEAS_R1 #4 compatibility/mode pre-check KILL: mode of the 6 teachers' scales worse than their mean (U −8.2% [−14.2, −1.7], K −5.4%; TIE without Depth Pro 2); the §4 tent decode is β-free and lands at ≈ the mean, so it is not a mode-seeker. Mode hurts on the shared-failure subset too (7.0%, mostly HAMMER). #2(b) per-camera focal pooling KILL (4.4% < 5%). X38a keeps the 48-bin probability arm as sensitivity only; no compatibility-head arm.

- X38a FROZEN 4b671145 (RULES sha256 065997aa…; design_can_pass = P(PASS|β=.5) ≥ .8 and P(PASS|β=.15) ≤ .05 at σ_cal .374). Code deployed to $VO/code/ra/nextgen (HEAD, label.py kept as-is while labels run).
- X38a step 1.2 C1 ingest running on ilab1 outside Slurm (keep-job; node limit), 1.3 files: 1,968 files / 6.72 GB. Background chain (Mac shell): stage devpanels ilab1 → /common → ilab3, then C1 shards after ingest (VERIFIED, stage removed). /common quota 100 GB, ~25 GB free.
- Labels at 20:41: moge2 58/59 shards, metricanything 26/59; rest pending (3 GPUs for us on ilab3).

- 20:47 X38a: C1 ingest DONE (14,356 photos, 0 failed; train shards 900000–900012 so NT = 13, stop+gate 950000–950001); devpanels (1,968 files) and C1 shards copied to ilab3, VERIFIED, staging removed. Queued on ilab3: 2.1 C1 labels (2133941–45, chained), 2.2 audit 2133946, 2.3 base 2133947–49. 2.5 dedupe running outside Slurm (log $VO/x38a/logs/dedupe_ilab3.out.txt). Job ids in $VO/x38a/jobs.txt.

- Trainer CUDA smoke DONE (90b701a0, TRAIN_SMOKE.md): DDP ranks bit-identical, resume OK, bf16 OK; but 2.5 views/s/GPU (RTX 4500 Ada), batch-independent → profiling (Y2). P2(a) fixed-point problem: teacher is .044 |Δ ln| from its own 512-px labels at step 0, probe drift 6–9% → Y2 decomposing and redefining P2(a). Full-student runs (P2/P3) blocked on both; X38a (tower) unaffected.

- 21:30 X38a 2.5 dedupe DONE (after a parent-dir fix, 0322d320): 207 of 59,000 web photos within 10 bits of the 4,991 dev photos, dropped from training by rule (185 at distance 10, 20 at 8, 2 at 6; 107 vs mirrored dev photos; spread over all 12 families, most Argoverse2 51, InSpaceType 26): pattern of pHash look-alikes, not copies; conservative drop kept.
- Commons: dump fetched 21:01 (18.9 GB); 40k EXIF photo download running.

- ~22:00 iLab login EXPIRED ("NOT LOGGED IN"): asked the owner to run `ilab login`. Slurm jobs continue; checks, desktop runs and new submissions wait. Y7 designing X39 (EXIF focal stage 0) locally meanwhile.
- X41 preview (Y6, [E]): all 7 new-model runs complete, parity holds; MoGe-2 ViT-B best same-size model with K on all marks; with U best or tied (size error not separated from UniK3D-B/UniDepthV2-B; δ1 UniK3D-B point-ahead, not separated). MoGe-3 was due ~22:20.

- X41 DONE for 7/8 new models (2ef5adf5, [E], whole photo W): MoGe-2 ViT-B (104.7M) is the best same-size model; with K it TIES MoGe-2 L (e .092 each; only Depth Pro 2 H ahead), with U it is .142 and trails MoGe-2 L + .0407 by 18.9% [6.3, 30.0]. **Insight: the ViT-B vs ViT-L gap is almost entirely the camera/focal estimate**: targets for X38a's scale tower and X39's EXIF focal. MoGe-3: resumable once after login (amendment).
- Y2 (6caee02e): trainer is network-bound (~2.6 views/s on RTX 4060; ~2.5 measured on RTX 4500 Ada); P2(a) gap = token count .045 / resolution .033 / bf16 .004; P2(a) now uses an online frozen teacher on the exact view; weight decay toward the initial weights (L2-SP) for all arms; throughput options (token range, frozen bottom blocks, checkpointing) being measured before P2.

- X39 FROZEN f22b9155 (RULES v2 after review; GO needs both 35 mm conventions + de-biased per-class error ≥ .08 + survival without close-focus photos; raw-only pass = BIAS ONLY). Lead decision: run `stage0.py extract-exif` on the Commons dump already on ilab3 (no download) before stage 0; depth fallback only if it fails. Runs after Commons photos are labelled (6 models, U).
- Y2 a13119a7: L2-SP decay in all arms; P2(a) online fixed point holds (1.5e-8); throughput bench (`bench_options.sh`) to run after login.
- AFTER LOGIN (lead checklist): web-label status + failures; X38a queue (2.1–2.3) and audit; Commons acquisition status; Y6 MoGe-3 (auto via its watcher); ping Y2 to run bench_options + ilab3 confirmation; deploy Y6 models.py + label.py once web labels finish; label Commons shards (5 teachers + moge2_vitb, U); X39 extract-exif + stage 0.

## Status 2026-12-29 ~05:10 (owner logged in again ~04:55)
- Overnight: web labels 59/59 for 6 models + C1 labels 13 shards for 5 teachers DONE; failures: unik3d 319 photos (no valid pixel: all depth ≥ 1000 m or non-finite; to inspect), moge2_vitb 1. Consensus uses the remaining teachers (MIN_TEACHERS rule).
- X38a: 2.2 fp32 audit ACCEPT (500 photos, 100 per family; |Δ size error| CIs within ±.001). 2.3 base: web 0–44, C1 train, stop/gate done; web 45–58 failed (squeue array-id parse; fixed 275b0661) → rerun 2134465 (2 GPUs). 2.4 targets C1 + stop/gate started outside Slurm.
- Commons: 40,000 stored (39,992 with fov), deduped, sharded (image shards 59–98, shard 59 mixed with 448 Open Images leftovers). Labelling 6 models U in two lanes (2134466–72). X39 extract-exif running on the dump.
- X41 + MoGe-3 committed (7c334d38): MoGe-3 (370M) U .132 / K .094, not separated from MoGe-2 L; behind MoGe-2 L + .0407 by 14.4% on U.
- Deployed HEAD models.py (Y6 names; backup models.py.bak_y6deploy) and nextgen to $VO/code/ra.

- UniK3D failures = model behaviour (UNIK3D_FAILURES.md): 1–16 km on ~0.5% of web photos (urban, telephoto), MoGe family says 33–45 m. **Known limitation of the frozen X38a targets:** unidepth_v2 gives ~660 m on the same photos (< 1000 m rule), so it enters the consensus there (≈ +.6–.7 ln on ~0.5% of photos). X38a stays as frozen; the merge summary's per-teacher spread (sd_c_t) will show the share. For P3 targets: add a pre-registered sanity rule for no-own-mask teachers (e.g. invalid where depth > 10× the own-mask teachers' median), decided before P3.

- 06:45 X38a 2.4–2.6 DONE: merge complete, targets.jsonl sha256 4d63ac4d…; arm rows a/b 12,046 (1,573 places), c 53,011 web, d 65,057; b_check median 0 (B maps = Y1 moge2_vitb labels). k_own: a .041, c .090. Web consensus correction c vs B: mean .123, sd .289 (drops: al 5.3%, |c| ≥ 1 2.6%, dev 206). GT-vs-consensus c* correlation on C1 train: ARKit .57, AV2 .82, Hypersim .50, MetricScenes .63, TartanAir .56. 2.7 (free B maps) skipped: 3.1 TB free.
- Queued: 2.8 timing a 2134563 → c 2134564; 2.9 B-only dev 2134565 → power 2134566. Then D1 decision, then fits a0–a2 → validity.

- 07:41 X38a D1 (75e0c0fa): no cuts; 89.4 views/s; 15.75 GPU-h spent; power passes. Launched: fits a0–a2 (2134786–88) → home dev 2134789 → validity 2134790 → (afterok) 10 fits in 4 lanes (2134791–800) → 4.1 dev 2134801. If validity exits 4: cancel 2134791–801, apply the one _lr3 amendment (RUN_ORDER §3).
- P2 (trainer safety checks) RULES v2 under fresh review; cap 18 GPU-h; launches after review, behind X38a.

## Status 2026-12-30 16:40 (login was down ~1.5 days; owner re-logged)
- X38a: fits a0–a2 DONE; home dev failed at weights-only load (TorchVersion in final.pt) → fixed via PYTHONPATH sitecustomize, no code/digest change (3074d1fd); chain resubmitted: dev_validity 2152585 → validity 2152586 → fits 2152587–97 → dev 2152598.
- Commons labels DONE (all 6 models; 112 label shards per teacher incl. C1). X39 stage 0 running on ilab3 (CPU).
- P2: p2a and p2b seed 0 DONE; p2b1 + evaluations held → Y2 restarting its waiter (exit cleanly after 3 NOT LOGGED IN polls).
- Lesson: iLab logins last < 1 day; long gaps stall Mac-side waiters. Prefer Slurm dependencies over Mac waiters for gates.

- **X39 DECIDED: GO** (879fa6b1): de-biased focal error .099 [.089, .109], share .537; signal from interchangeable-lens cameras (.236; phones .061); MoGe-2 ViT-B focal error .145, biased +.113. ⇒ P3 runs the H2×H4 factorial on the EXIF pool; report H4 by camera class.

- 17:10 X38a validity PASSES: arm a home slope .381 [.315, .459] (seed-widened, 3 seeds). 10 fits proceeding (2152587–97) → dev 2152598 → controls 2152987–93 (2 lanes) → verdict 2152995 → export 2152996, all Slurm-chained (no Mac waiter needed except the reporting watcher). Next: a fresh agent recounts with judge.py (4.4).

## Execution plan and token discipline (2026-12-29, owner: "solid plan, no wastage")
**Critical path (each step gated; nothing new starts without its gate):**
1. Running, unattended: X38a (validity → 10 fits → dev), P2 chain (identity → p2b ×2 → readout), Commons labels → X39 stage 0 (CPU, minutes).
2. Decisions, in arrival order: X38a verdict (PASS/KILL/UNCLEAR, recount by one fresh agent); P2 (trainer fit for P3 or not); X39 (H4 GO / BIAS ONLY / DROP).
3. Y8 P3 draft + Y9 final-test draft → one reviewer each → freeze P3 only after the three decisions → P3 pilot (≤ 120 GPU-h) → G1 gate → P4 scale-up or stop and write up.
4. Final test: one shot, after the model is frozen.
**Kill rules:** X38a KILL ⇒ no scale-tower arm in P3. X39 DROP or BIAS ONLY ⇒ no EXIF arm. P2(a) identity fails ⇒ fix the trainer before any P3 GPU time. P3 G1 fails at 100k ⇒ no P4; write up the negative result.
**Agent policy:** ≤ 4 working agents at once; each tied to one deliverable with a short return cap; reuse sessions that hold context (Y2 trainer, Y3 eval, Y5 X38a, Y7 X39) instead of new ones; fresh reviewers only at freeze points; no new ideation round before the X38a and P3 results.
**Lead habits:** waiters, not polling; interim agent pings get no tool calls unless they need a decision; owner messages only at decisions or results.

## Waiting on the owner
1. ~~`ilab login`~~ done 2026-12-28.
2. Depth Pro 2 H as a teacher (default: excluded).
3. Confirm "less" = ≤ 0.40× MoGe-2 L parameters (default).

## Next
P0 cluster check (GPUs/VRAM, disks, weights, data) → review the four components → P2 positive controls → P3 pilot.
