# HANDOFF_STATUS (shared by the lead and the OpenCode agent; newest entries at the bottom)

Runbook: HANDOFF_OPENCODE.md. Each item is TODO / RUNNING (pid, log) / DONE (evidence) / BLOCKED (reason).

| Item | Status | Evidence / notes |
|---|---|---|
| §2 E028 F1 (fits) | DONE | `experiments/VOD-E028_logs/fits.log`: `rc=0`; resource samples in `experiments/VOD-E028_logs/monitor.log` |
| §2 E028 F2a HYB221 admission | DONE | `experiments/VOD-E028_logs/hyb_admission_fits.txt`: admitted; backbone and recorded identities match |
| §2 E028 F2b tuning gates and forecast | DONE | `experiments/VOD-E028_logs/gates.txt`: P1 `at_risk=False`; W-ridge alone passed the student tuning gate. HYB221 did not pass; H28e `not_run` |
| §2 E028 R1 reads | DONE | `experiments/VOD-E028_logs/reads.log`: `rc=0`; `experiments/VOD-E028_spr/summary.json`: complete, reads phase |
| §2 E028 R2a pipeline and read checks | DONE | `experiments/VOD-E028_spr/summary.json`: `pipeline.void=false`, no deviations; `experiments/VOD-E028_logs/hyb_admission_reads.txt`: HYB221 frozen equals E024, `SPR=not_read`, `SPRb=read` |
| §2 E028 R2b frozen vs E024 identity | DONE | `experiments/VOD-E028_logs/hyb_frozen_vs_e024.json`: `all_identical=true` |
| §2 E028 A1 registered analysis | DONE | `experiments/VOD-E028_spr/analysis_h28/summary.json`: exit 0, registered, not void; `experiments/VOD-E028_logs/h28_verdicts.txt` |
| §2 E028 A2 teacher distances | DONE | `experiments/VOD-E028_teacherdist/summary.json`: complete, exit 0 |
| §2 E028 records | DONE | `results.csv` has all H28 outcomes and the arm-level U/K/Kc and U-oracle ledger; `events.jsonl` has the completion and supplement; `CURRENT_STATE.md` links evidence and clarifies the HYB221 gate interpretation |
| §3 E031 preconditions and start event | DONE | Start event in `events.jsonl`, frozen identity in `experiments/VOD-E031_b1_heal_tied_heads_lr4e6/environment.json`; lead launched after R1 exited |
| §3 E031 heal and G31a/G31b | DONE | `experiments/VOD-E031_logs/heal.log` and `driver.out`: `rc=0`; `g31a.json` pass, `g31b.json` all identical; resource samples in `monitor.log` |
| §3 E031 G31c and guard records | DONE | `experiments/VOD-E031_logs/g31c_ctrl_eq.json`: both controls identical; G31a–c passes recorded in `events.jsonl` before analysis |
| §3 E031 A1 | DONE | `experiments/VOD-E031_analysis/summary.json` and `comparisons.csv`; OpenCode analysis exited 0. A later lead invocation found the existing output and replaced `analysis.log` with its `FileExistsError`; the completed analysis files remain |
| §3 E031 TD1 | DONE | `experiments/VOD-E031_logs/teacherdist.log`: `complete (exit 0)`; `experiments/VOD-E031_teacherdist/comparisons.csv` |
| §3 E031 H31c displacement and loss bins | DONE | `experiments/VOD-E031_logs/dwc.txt` and `h31c.json`; both train-side conditions passed |
| §3 E031 verdicts and records | DONE | `experiments/VOD-E031_logs/h31_verdicts.json`, `results.csv`, `events.jsonl`, `CURRENT_STATE.md`: H31a inconclusive; H31b and H31c supported; Amendment 30 “Otherwise” applies |
| §3 E031 cleanup | DONE | `events.jsonl` cleanup event at `19:05:16 -0500`: removed only E031 `input_stats.pt` and `latest.pt` after the runbook checks; retained u0000/u0100/u0250 |
| §4 E029 preconditions and start event | DONE | `experiments/VOD-E029_logs/preflight.json`: `2.665404252` GB headroom and no active job at preflight; E029 start in `events.jsonl` |
| §4 E029 compose | DONE | `experiments/VOD-E029_logs/compose.log`: `scalefit compose complete (exit 0)`; worker PID 7698 exited; resource samples in `monitor.log` |
| §4 E029 H29 descriptive analysis | DONE | `experiments/VOD-E029_compose/analysis_h29/summary.json` and `experiments/VOD-E029_logs/analysis_h29.log`; pipeline exited 0 |
| §4 E029 teacher distances | DONE | `experiments/VOD-E029_logs/teacherdist.log`: complete, exit 0; `experiments/VOD-E029_teacherdist/comparisons.csv` |
| §4 E029 records | DONE | `results.csv`, `events.jsonl`, `CURRENT_STATE.md`; all R1 identity and re-read checks passed, no stops or deviations; H29 and teacher distances are descriptive |
| §5 owner report and state pointer | DONE | `session_reports/OPENCODE_REPORT_20261225.md`; linked in `CURRENT_STATE.md` |
| §6 S1 descriptive train-only CV | DONE | `experiments/VOD-E028_post/nested_logo.log`: `rc=0`; `summary.json` and `held_out.csv` verified against train membership and recomputed RMS. The dual solver matched direct primal fits |
| §6 S2 step-matched LR design | DONE | `experiments/VOD-E027_step_geometry/stepmatch_lr_design/DESIGN_stepmatch_lr.md`; placed in a new subfolder beside the source evidence per the new-folders constraint |
| Final state and checklist verification | DONE | `CURRENT_STATE.md` “OpenCode handoff complete”; `events.jsonl` `handoff_closeout`. Reopened the runbook and checked all items and terminal receipts. No handoff processes remain active |

## Log
- 2026-12-25 17:20 lead: created. E028 F1 running under the lead's session. If the lead's session ends while F1 runs, the process may stop: follow runbook §1.
- OpenCode: confirmed the inherited F1 process and expanded the queue with individual gates, analyses, and recordkeeping steps.
- 2026-12-25 17:20:53 -0500: frozen code identity matched. First F1 monitoring sample: `vm.swapusage` used `2970.69M`; system-wide memory free `84%`; filesystem available `588Gi`.
- OpenCode: recorded the owner prompt verbatim in `RULES.md`; the lead's E028 start event and both registered drivers are present.
- 2026-12-25 17:22:13 -0500: resumed after server restart. F1 PID 51347 survived and logged the TB0 build; frozen code identity still matched. Swap used `2946.69M`; system-wide memory free `81%`.
- 2026-12-25 17:29 lead: F1 rc 0; F2 recorded (event gate_result VOD-E028 F1/F2); R1 launched with nohup (survives the lead's session).
- 2026-12-25 17:31 -0500: verified the lead's F1/F2 evidence and inherited R1; no duplicate launch.
- R1 logged a resume-configuration warning. Compared `experiments/VOD-E028_spr/config.json` with `config.resume1798237745.json`; only `fits_only` and `resume` changed, as prescribed. F2 gate event is present in `events.jsonl`.
- 2026-12-25 18:04 lead: E028 complete and recorded. E031 launched via nohup (driver.out, heal.log); G31b is checked by the driver after the u0 read. Wait for rc= in experiments/VOD-E031_logs/heal.log.
- OpenCode verified E028 terminal statuses and the independent HYB221 identity check, and took over monitoring the inherited E031 process.
- E031 first OpenCode resource sample after launch: `23022850566` scratch bytes, `1.977149434` GB remaining under the working cap after E031 had written its input statistics; swap used `2938.69M`, system-wide memory free `87%`. The lead's pre-launch footprint number is not in the start event.
- E031 G31b passed at `18:11:26` per `experiments/VOD-E031_logs/driver.out`; `g31b.txt` reports `ALL IDENTICAL` at u0.
- E031's u0100 harness read completed (`104` dev_select frames) per `experiments/VOD-E031_b1_heal_tied_heads_lr4e6/stdout.txt`; training continued. Memory samples are in `experiments/VOD-E031_logs/monitor.log`.
- E029 `compose.log` recorded PyTorch disabling unsupported MPS autocast during the run; reads continued on MPS and the tied subject's registered arms completed.
- 2026-12-25 19:04 lead: OpenCode is active, so the lead STEPS BACK. OpenCode owns everything from here: E031 recording, cleanup, E029, owner report, stretch items.
  - The lead overlapped with OpenCode at 19:03–19:05. Note for de-duplication:
    - The lead appended a gate_result event "VOD-E031" at 19:03:29. It duplicates OpenCode's G31c event; count it once.
    - The lead's own harness analyze hit FileExistsError and wrote nothing. VOD-E031_analysis is OpenCode's.
    - The lead created experiments/VOD-E031_teacherdist (teacherdist analyze, rc 0) and wrote VOD-E031_logs/dwc.txt (ALL 0.9117). Reuse both; do not rerun.
  - The lead added NO results.csv rows and NO experiment_complete event for E031. OpenCode records them.
  - The lead's reading, for cross-check only; OpenCode's own verdicts are the record:
    - H31a: u250 − u0, U −0.64 [−3.24, +1.71] → inconclusive.
    - H31b: vs b1@u250, U −4.26 [−7.19, −0.73] → supported.
    - H31c: D 0.912 ∈ [0.4, 1.6], and the loss mean over 201–250 (0.0453) is below that over 1–25 (0.0487) → supported.
    - Amendment 30 Use: "Otherwise" (E030 uses 4e-6 for the tie factors; disclosed as unconfirmed).
- 2026-12-25 19:04 lead: paused its own E030 build workflow to save usage. It was in the review stage; staging is in /private/tmp/claude-502/…/scratchpad/vodstage6, run wf_36e96ee3-353, resumable tomorrow. OpenCode must not touch it, and E030 is not in OpenCode's queue.

## Owner-authorized continuation: frozen HYB221 export check

One local build and reload from existing assets. This is a diagnostic teacher-harness package, not an E030 heal or a VO-Depth deployment export.

| Step | Status | Evidence |
|---|---|---|
| Synthetic save/reload and guard verification | DONE | `session_reports/hyb221_export_check/verify_hyb221_export.py`: tensor-only reload, MPS sharing and equal synthetic output verified; bounded writer rejected an oversized write |
| Build and save factorized HYB221 | DONE | `session_reports/hyb221_export_check/build.log`: `rc=0`; `build.json` records matching E028 backbone/build identity and original probes; package saved in campaign scratch |
| Fresh-process reload and output identity | DONE | `session_reports/hyb221_export_check/reload.log`: `rc=0`; `reload.json` records preserved sharing, matching backbone digest and bit-identical probes |

## Lead update 2026-12-26 09:43 -0500

- **E030 RUNNING** (MPS, Amendment 31). The chain script experiments/VOD-E030_logs/post_e030.sh waits for it, then runs four steps in order:
  1. the E030 analyses and teacherdist;
  2. the u250 export count, then deletes latest.pt and the export;
  3. the --tie-lr merge (VOD-A30merge_logs/merge_tielr.sh), which runs tests, takes a snapshot and repeats the C2 bit-identity check;
  4. E030b (run_e030.sh e030b).
- **Do NOT start another MPS job** until E030b has finished: "rc=" appears in experiments/VOD-E030_logs/e030b/heal.log.
- **To check where it is:** read the tails of experiments/VOD-E030_logs/e030/*.log, experiments/VOD-A32merge_logs/merge.log, and the last events.jsonl lines.
- **If the merge stops** (merge.log says why), E030b is not run. Leave the code as is and report.
- **New descriptive result:** experiments/VOD-DESC_hyb221_scale_gap/report.md. The ARKitScenes +13.5 gap comes from about 4 tail frames under the frame-mean ratio statistic.

## Lead update 2026-12-26 11:51 -0500: E030 and E032 complete. MPS idle.

- **Code:** live identity is 56fb92d8 (--tie-lr merged). Snapshot: vodepth_20261226T1040.tgz. Merge record: experiments/VOD-A32merge_logs (556 tests passed; C2 IDENTICAL).
- **E030** (one lr, 4e-6): H30a inconclusive, U +2.66 [−0.10, +5.32].
- **E032** (Amendment 31 arm E030b; folder renamed by Amendment 32): per-group lr, 2e-5 base and 4e-6 tie factors.
  - H30b inconclusive: +1.34 [−1.78, +4.53].
  - **H30c SUPPORTED:** E032 − E030 at u250, U −1.32 [−2.76, −0.08].
- **Uses:** healing HYB221 is not the lead path on this evidence. Per-group lr is the heal recipe. No parity claim.
- **Descriptive:**
  - Healing moves the student closer to ViT-L on every GT-free distance, yet the GT error does not improve. HYB221@u0 had a lucky offset on Argoverse2 (−7.5) that healing removed.
  - The ARKitScenes gap is dominated by one teacher-failure frame, 7c6a12bd (events descriptive_note).
  - The heal exports have 247,439,912 params, within the cap.
- **Disk:** about 21 GB after cleanups; latest.pt and the exports of both runs were deleted (logged).
- **Next candidates:** these need the owner, or are design work.
  1. A fresh, larger confirmation cohort with a robust per-family companion statistic, registered before reading. The download budget is about 474 MB, so it is limited.
  2. A GPU heal on many unlabeled images with per-group lr.
  3. A per-matrix step-matched lr (S2 design).

## Update 2026-12-26 14:05 -0500: owner said "both"; Amendment 33 registered; A33 build in staging

- **Owner:** spend the remaining download budget (474,051,673 B) on a fresh local confirmation cohort AND prepare the GPU-side confirmation (RULES.md, 2026-12-26).
- **Amendment 33 (VOD-E033):** one-shot read of HYB221 (frozen tensor package hyb221.pt, d4700c60…) vs ViT-L and ViT-B on fresh, unexposed, never-fetched vod1 train-bucket groups: ARKitScenes 51 groups × 2 frames, Argoverse2 40 groups × 1 frame. Taskonomy excluded for cost (45–260 MB per building). Gates G33a–d; H33a (two-family U raw, non-inferiority +3 lp), H33b (ARKitScenes guardrail < +8), H33c (Argoverse2 advantage UB < 0), H33d (robust companion, robust.py edb3768e).
- **Planning (dev projection, not a result):** two-family SE ≈ 2.7 lp; H33a power ≈ 0.29 at a true gap of 0. Prediction: H33a inconclusive, H33b fail, H33c supported. Dev note: ARKitScenes per-group median log ratio is +18.1 lp (8 groups), so the indoor gap on dev is broad, not only frame 7c6a12bd.
- **Code:** A33 build (cohort train_unexposed and fetch guards; harness splits='train', control reader, analyze --split) running in staging scratchpad/vodstage8 with a Sonnet builder and reviewer. Live identity still 56fb92d8. No fetch until the merge, snapshot and G33b pass.
- **Disk:** about 20.7 GB; scratchpad vodstage7 deleted (logged), vodstage8 about 70 MB.

- Correction (13:41 -0500): the update above headed "14:05" was written at about 13:36 -0500; Amendment 33 was registered at 13:33:58 -0500.

## Update 2026-12-26 14:32 -0500: VOD-E033 complete (fresh-cohort read of HYB221). MPS idle.

- **Code:** live identity 5191b9f7 (A33 merge: cohort train_unexposed and fetch guards; harness splits='train', read_control, analyze --split). 674 tests passed in 14 files. Snapshot vodepth_20261226T1419.tgz. Records: experiments/VOD-A33merge_logs.
- **Gates:** G33a and G33b passed (package = E024 row, ALL IDENTICAL, 312/312 lines). G33c passed; v1 of the checker wrongly required the plan's family keys and was fixed (event gate_script_fix). G33d passed (142/142 frames, every row).
- **Cohort:** 91 fresh groups (ARKitScenes 51 × 2, Argoverse2 40 × 1), 402,586,660 B. Downloads total 5,328,534,987 B of 5.4e9, so 71,465,013 B remain. Exposure record: manifests/vod_exposure_e033.json.
- **Results** (U raw, lp, S = HYB221 vs ViT-L):
  - H33a inconclusive: +0.18 [−3.90, +4.03].
  - H33b FAIL: ARKitScenes +13.30.
  - H33c supported: Argoverse2 −12.94 [−17.88, −8.07].
  - H33d companion: −4.79 [−8.59, +0.06]. It disagrees with H33a; H33a decides.
  - Descriptive: K +6.59 [+2.91, +10.38]; oracle +3.87; vs ViT-B −19.21 [−25.35, −13.45].
- **Mechanism:**
  - The MoGe-2 teacher under-estimates Argoverse2 focal by about 11 %, and HYB221 does not. With the focal given, Argoverse2 is level.
  - Indoors, HYB221 is worse even with the focal given and in shape.
  - Correction to REASONED_IDEAS 19.11: the indoor gap is broad, not one photo.
- **Records:** results.csv (14 rows), events, REASONED_IDEAS 19.12, GPU_CONFIRMATION.md (P6 plan; powered read ≈ 310 groups across three families; needs an owner ruling on the cohort).
- **Disk:** footprint 21,854,416,880 B. Retained: conf_mac1 frames (~557 MB) and the E033 dumps (~490 MB). They cannot be re-downloaded within the budget, so they stay until closeout.
- **Next (owner):** rule on the GPU confirmation cohort (dev-estimate plus benchmarks now; a ~310-group cohort for a powered parity read), and start the GPU work in GPU_CONFIRMATION.md.

## Update 2026-12-26 17:15 -0500: VOD-E034 registered and ready; HOLD before fetch (owner decision on venue). MPS idle.

- **Owner:** "Use evaluated groups" (RULES.md). Registered as Amendment 34 + Addenda 34.1 and 34.2 (VOD-PREREG.md).
- **Audit** (experiments/VOD-A34_cohort/audit.json): 4 Sonnet auditors, 4 adversarial verifiers and a critic.
  - Evaluated train-bucket pool after exclusions: ARKitScenes 395, Argoverse2 368, Taskonomy 1. So the powered read is two-family (216 + 150 groups), with no Taskonomy arm.
  - HYB221 construction used 33 train groups (11 per family; 96 frames); all are excluded. Selection used dev_select only.
- **Claim rule (34.1):** parity needs H34a supported AND every family point < +8 lp. The expected outcome is "no parity claim", because the ARKitScenes gap is +13.3 in E033. This was stated before the read.
- **Driver:** experiments/VOD-E034_logs/. Built by Sonnet, 3 review rounds, 78 tests; code event recorded; snapshot e034_driver_20261226T1712.tgz.
- **Gates:**
  - G34a passed.
  - G34b passed on MPS: ALL IDENTICAL vs E024, 312/312.
  - Plan frozen: 366 groups equal to the frozen primary list; 0 listing bytes; projected fetch 1.755e9 B.
- **Blocked:** the fetch.
  - Mac: needs the owner to raise the download cap by about 1.9 GB (5.4 → about 7.3 GB, via experiments/VOD-E034_logs/owner_caps.json). It also needs about 1.2 GB of scratch freed to stay under the 25 GB working cap: footprint 21,854,416,880 B plus data and dumps of about 3.5 GB.
  - GPU box: needs the working tree shipped (commit or rsync; vodepth has untracked files), the weights and package, the owner's licence acceptance, and one detached command (README_E034.md).
- **Next:** the owner picks the venue, then `run_e034.sh` resumes at fetch (Mac: about 30 min end to end).

## Update 2026-12-26 17:42 -0500: VOD-E034 complete on the Mac (owner: "Raise it, run here"). MPS idle.

- **Cap:** download cap raised to 7.6e9 for E034 (owner_caps.json). Downloaded 1,625,246,641 B; ledger 6,953,781,628 B.
- **Cleanup:** 1.48 GB of superseded dumps freed first (E018 dev rows, E022 b1/b2 heal reads), each logged.
- **Footprint now:** 24,625,743,403 B, under the 25 GB working cap.
- **Gates:**
  - G34a and G34b (earlier) passed.
  - G34c passed: 366 groups == frozen primary list, 0 replacements; short group ARKitScenes 464754 (1 of 2 frames).
  - G34d passed: 581/581 frames, 0 failed.
- **Verdicts** (U raw, lp, S = HYB221 vs ViT-L, two-family):
  - H34a inconclusive: +1.85 [−1.20, +4.82], SE 1.83.
  - H34b FAIL: ARKitScenes +9.48.
  - H34c supported: Argoverse2 −5.78 [−10.06, −1.48].
  - H34d −0.15 [−3.96, +2.77]: disagrees with H34a; H34a decides.
  - H34e (K) inconclusive: +4.81 [+2.41, +7.21]. Predicted refuted, so this prediction missed.
  - **No parity claim** (the registered expected outcome).
- **Lead check:** points recomputed exactly from per_image.csv; own bootstrap bounds agree to within 0.05 lp.
- **Replicated mechanism:**
  - Outdoors, the teacher under-estimates focal by about 9 % (ViT-L −0.098 log, HYB221 −0.008).
  - Indoors, HYB221 has a stable shape gap: oracle +7.1, versus about +6.6 in E033.
  - The GPU recipe's first item becomes indoor shape (REASONED_IDEAS 19.13 corrects 19.12).
- **Sizing:** E034's per-group spreads are larger than E033's (37/32 vs 27/19 lp). A powered two-family parity test needs about 820 groups, more than the evaluated pool has left.
- **Records:** results.csv (16 rows), events, manifests/vod_exposure_e034.json, REASONED_IDEAS 19.13, GPU_CONFIRMATION.md section 8.
- **Retained:** conf_exp1 frames and the E034 dumps, conf_mac1 and the E033 dumps, until the owner decides the next step or campaign closeout.

## 2026-12-26T18:45:21-0500 — E033/E034 frames deleted (owner: "Delete them")
- Deleted `.scratch/.../vod/data/conf_mac1` (144 files, 583,997,958 B) and `vod/data/conf_exp1` (583 files, 2,312,313,500 B). Both were inside the scratch root and had no symlinks. Both deletions are logged in events.jsonl.
- Before deleting: each `frames.jsonl` was verified byte-identical to the copy under `experiments/VOD-E03x_cohort_fetch/`, and each `frames.plan.json` was copied there.
- Scratch footprint: 21,729,431,945 B. The download ledger is unchanged at 6,953,781,628 / 7,600,000,000 B.
- Kept: the E033/E034 prediction dumps under `vod/cache/teacher_eval/VOD-E03*` (~2.41 GB). Re-reading either cohort now requires a fresh download, which counts against the ledger.
