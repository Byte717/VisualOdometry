# Handoff runbook for the OpenCode agent (written 2026-12-25 ~17:20 -0500 by the lead)

Repo root: `/Users/Shared/Code/Projects/VisualOdometry`. Run every command from there.
Campaign root: `C=DepthModelMax_Research/campaigns/v5_macos_20261216`. Experiments: `X=$C/experiments`.
Python: always `source /Users/Shared/Code/Globals/globalEnv/bin/activate && ...` in the same shell invocation.
`PY=/Users/Shared/Code/Globals/globalEnv/bin/python`. Manifest: `M=DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl`.
Shared helpers: `G=$X/VOD-A26merge_logs` (rows_eq.py and others). Events log: `EV=$C/events.jsonl`.

Your progress file is `$C/HANDOFF_STATUS.md`. Create it at the start. Update it after every step: what is done, running or blocked, with the PID and log path. If you lose context, re-read this runbook and HANDOFF_STATUS.md, inspect running jobs, and resume.

## 0. Hard rules (no exceptions)

1. **Never open, print, copy or search credential files.** This covers `/Users/Shared/Code/Globals/apikeys.txt`, `github-recovery-codes.txt` and anything under `~/.local/share/opencode/` (auth.json).
2. **No git writes.** No commit, push, pull, reset, checkout, stash, clean or rebase. Read-only git (status, log, diff) is fine.
3. **Never edit `research_reset/vodepth/`, `depthModelMax/`, V2/V3/V4 code, or `$X/VOD-PREREG.md`.** The code is frozen at identity `a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f`.
   - Check it before every run:
     `python -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])'`
   - If it differs, STOP and report.
4. **One MPS job at a time.**
   - Before launching anything, run `pgrep -fl "vodepth\.(heal|harness|headfit|scalefit)"`. If anything is listed, wait.
   - While an MPS job runs, CPU-side scripts must stay under 3 GB RSS.
   - Watch `sysctl vm.swapusage` and `memory_pressure | tail -1`. If free memory drops below 15 % or swap grows by more than 2 GB during a job, write it in HANDOFF_STATUS.md. If the job's own guard stops it, report that; do not loosen guards.
5. **Do not touch anything under `/private/tmp/claude-502/`.** That includes the lead's staging copies, vodstage6 and the E030 build. Do not merge anything.
6. **Do not start jobs that are not in this runbook.** No new experiments, downloads or package installs. Do not kill processes you did not start. The OpenCode desktop server and Chrome are the owner's.
7. **Deletions.** The only one allowed is §3 step 6 (E031's duplicate stats and resume file), done exactly as written. Nothing else.
8. **Integrity.**
   - Never invent or round away numbers. Copy them from the files.
   - Report every number with its protocol: dev_select, 104 frames, 26 groups, common mask, U/K/Kc readout, raw AbsRel, family-mean paired log ratio in log-points (lp = 100·ln ratio), 10k bootstrap, one-sided 95 %.
   - A failed or partial run is a result. Record it; do not hide it.
   - Never use ground-truth depth or GT scale as a model input.
9. **Records are append-only.**
   - Append rows to `$C/results.csv`. Columns: id, timestamp, experiment, model, domain, protocol, camera, device, metric, value, n_images, status, note. Use the existing E027 rows as the template.
   - Append JSON lines to `$EV`.
   - Append a dated `## Update` section to `$C/CURRENT_STATE.md`. Do not rewrite older sections. Write to a temp file, then rename.
10. **Background jobs and waiting.**
    - Launch long jobs detached: `nohup zsh <driver> <arg> > <log> 2>&1 &`.
    - To wait, poll in short loops, for example `sleep 240; tail -3 <log>`. Repeat as long as it takes. Jobs run 1–2 h.
    - Do NOT end your turn while a job is running or queue items remain.

## 1. State when you start

- **E027:** complete and recorded (refuted).
- **Amendments 29 and 30:** registered.
- **E028 F1** (`scalefit run --fits-only`) was started at 16:43 by the lead, via `zsh $X/VOD-E028_logs/run_e028.sh fits`. Log: `$X/VOD-E028_logs/fits.log`. When it ends, the script appends `rc=N` to that log.
  - If no scalefit process is running and fits.log has no `rc=` line, the job died. Relaunch: `nohup zsh $X/VOD-E028_logs/run_e028.sh fits > $X/VOD-E028_logs/fits_driver2.out 2>&1 &`. Features are reused; a `Refused` message must be reported, not bypassed.
- **Queue:** E028 (finish) → E031 → E031 cleanup → E029 → records and owner report → optional stretch items.

## 2. E028 (Amendment 26 §7, 27 §3, 28 §5, 29 §3)

`HT=ST-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0`, `HREF=$X/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev`

**After fits.log ends with `rc=0`:**
- **F2a, HYB221 admission:**
  `python -c "import json; r=json.load(open('$X/VOD-E028_spr/summary.json'))['result']['subjects']['$HT']; a=r.get('admission') or {}; i=a.get('identity_vs_reference') or {}; print('status', r.get('status'), '| admitted', a.get('passed'), '| built', str(a.get('subject_backbone'))[:12], '| ref', str(a.get('reference_backbone'))[:12], '| identity all_equal', i.get('all_equal'), i.get('mismatched'), '|', r.get('reason'))" | tee $X/VOD-E028_logs/hyb_admission_fits.txt`
  - Expected: admitted True, built 13b3f268 = ref 13b3f268.
  - If it is not admitted, E028 continues without HYB221 and H28e is `not_run`. Record that.
- **F2b, gates:**
  `python -c "import json; g=json.load(open('$X/VOD-E028_spr/gates.json'))['subjects']; [print(t, v.get('status'), v.get('passed'), v.get('ratio'), v.get('chosen_k'), v.get('p1_forecast')) for t, v in g.items()]" | tee $X/VOD-E028_logs/gates.txt`
  - **If any `p1_forecast` says at_risk true: STOP E028 here.** Write it in HANDOFF_STATUS.md and skip to §3 (E031). Do not run the reads.
  - G28 is a *tuning gate* (Amendment 29 §3). Report a pass as "tuning gate passed".
- **R1, reads (MPS, about 1–1.5 h):** `nohup zsh $X/VOD-E028_logs/run_e028.sh reads > $X/VOD-E028_logs/reads_driver.out 2>&1 &`. Wait for `rc=` at the end of `$X/VOD-E028_logs/reads.log`.

**After `rc=0`:**
- `python -c "import json; r=json.load(open('$X/VOD-E028_spr/summary.json')); x=r.get('result') or {}; print(r.get('status'), x.get('phase'), x.get('pipeline'), x.get('deviations'))"`. `pipeline.void` must be false.
- **R2a:**
  `python -c "import json; r=json.load(open('$X/VOD-E028_spr/summary.json'))['result']['subjects']['$HT']; a=r.get('admission') or {}; print('status', r.get('status'), '| frozen == E024 row', a.get('frozen_vs_reference_identical'), '| reads', {k: v.get('status') for k, v in (r.get('reads') or {}).items()}, '| descriptive', r.get('descriptive_reasons'), '|', r.get('reason'))" | tee $X/VOD-E028_logs/hyb_admission_reads.txt`
- **R2b:**
  `HR=$(python -c "import json; print(json.load(open('$X/VOD-E028_spr/summary.json'))['result']['subjects']['$HT']['reads']['frozen']['row_dir'])"); python $G/rows_eq.py --ignore-model --json $X/VOD-E028_logs/hyb_frozen_vs_e024.json $HR $HREF`
  Expected: IDENTICAL.
- **A1, registered analysis:**
  `python -m research_reset.vodepth.scalefit analyze --exp-dir $X/VOD-E028_spr --h28 2>&1 | tee $X/VOD-E028_logs/analysis_h28.log`
  then
  `python -c "import json; s=json.load(open('$X/VOD-E028_spr/analysis_h28/summary.json'))['result']; print('roles', s['roles']); print('void', s.get('void'), 'registered', s.get('registered')); [print(h['id'], h.get('verdict'), h.get('point_lp'), h.get('lb95_lp'), h.get('ub95_lp'), 'confirmatory', h.get('confirmatory'), 'co-primary', h.get('co_primary_with'), h.get('cause') or '', h.get('reason') or '', h.get('descriptive') or '') for h in s['hypotheses']]; print(s.get('multiplicity')); print(s.get('selection_disclosure'))" | tee $X/VOD-E028_logs/h28_verdicts.txt`
- **A2, teacher distances:** run the exact `teacherdist analyze` command in `$G/a27_merge_addendum.md` §5 ("A2"), with `P=VOD-E028_spr`. Drop the pairs of any +SPR row that was not read.
- **Reading rules:**
  - H28a (T0+SPR < T0) and H28e (HYB221+SPR < HYB221) are co-primary, with no multiplicity correction (disclosed).
  - Supported iff UB < 0; refuted iff LB > 0; otherwise inconclusive.
  - Every HYB221 number carries the Amendment 27 selection disclosure.
  - Report K, Kc and the U oracle next to U.
  - **Lead's prior expectation, not a result:** H28e from −1 to −3 lp. A diagnostic showed that the teacher's per-image scale would move HYB221 from U +1.80 to −2.74.
- **Record:**
  - results.csv rows for each H28 hypothesis and each subject's frozen/+SPR U, K, Kc;
  - an `experiment_complete` event for VOD-E028 (verdicts, guards, deviations);
  - a CURRENT_STATE update.

## 3. E031: tied heal at lr 4e-6 (Amendment 30; read it in `$X/VOD-PREREG.md`, the last section)

1. **Preconditions:**
   - no MPS job running;
   - footprint headroom ≥ 2.3 GB:
     `python -B -c "from research_reset.vodepth import assets as A; t=A.footprint(cap=None, min_free=None); print(t/1e9, (25e9-t)/1e9)"`.
   If headroom is below 2.3 GB, STOP and report; do not delete anything.
2. **Event:** `{"kind":"experiment_start","id":"VOD-E031","code_identity":"a1671169…","prereg":"Amendment 30"}`.
3. **Launch:** `nohup zsh $X/VOD-E031_logs/run_e031.sh > $X/VOD-E031_logs/driver.out 2>&1 &`
   - The driver self-checks G31a (config equal to b1 except lr) and G31b (u0 read IDENTICAL to b1@u0). It kills the heal if either fails: exit 31/32. Record such a stop as a guard failure, and do not analyse.
   - Runtime is about 1 h: 250 updates at about 14.6 s each, plus 3 reads.
   - Watch `$X/VOD-E031_b1_heal_tied_heads_lr4e6/stdout.txt` and `$X/VOD-E031_logs/heal.log`. Wait for `rc=0` in heal.log.
4. **Guards and analysis.** E = `$X/VOD-E031_b1_heal_tied_heads_lr4e6`, B1 = `$X/VOD-E022_b1_heal_tied_heads`.
   - G31c: `python $X/VOD-E022_logs/ctrl_eq.py $B1/harness_reads $E/harness_reads > $X/VOD-E031_logs/g31c_ctrl_eq.json`. Both L1200_dev and B1200_dev must show `"identical": true`.
   - Record G31a, G31b and G31c in events **before** computing any statistic.
   - A1: `python -W ignore -m research_reset.vodepth.harness analyze --rows $E/harness_reads,$B1/harness_reads --controls $E/harness_reads --allow-mixed-code --h17 VOD-E031_b1_heal_tied_heads_lr4e6@u0250,VOD-E022_b1_heal_tied_heads@u0250 --h17-early u0000 --h17-zero u0100 --exp-id VOD-E031 --name analysis --e003 $X/VOD-E003_teacher_baselines > $X/VOD-E031_logs/analysis.log 2>&1`
   - Read `$X/VOD-E031_analysis/comparisons.csv`:
     - rows with metric `raw_absrel` (and `oracle_absrel`), kind `log_ratio`, mode U/K/Kc;
     - the subject column is `subject` (or `read`), the reference is `ref`;
     - values are fractions: multiply by 100 for lp.
   - **H31a:** E031@u0250 vs E031@u0000, U.
   - **H31b:** E031@u0250 vs VOD-E022_b1_heal_tied_heads@u0250, U.
   - Also report each read vs `vitl` and `vitb` in U, K and Kc, and the U oracle.
   - TD1: `python -W ignore -m research_reset.vodepth.teacherdist analyze --rows $E/harness_reads --controls $E/harness_reads --pairs VOD-E031_b1_heal_tied_heads_lr4e6@u0250,@u0000 VOD-E031_b1_heal_tied_heads_lr4e6@u0100,@u0000 --exp-id VOD-E031 --name teacherdist > $X/VOD-E031_logs/teacherdist.log 2>&1`
   - **H31c, train-side:**
     - Displacement: `OMP_NUM_THREADS=2 python -I $X/VOD-E027_step_geometry/dwc.py DepthModelMax_Research/.scratch/v5_macos_20261216/vod/checkpoints/heal/VOD-E022_b1_heal_tied_heads/input_stats.pt DepthModelMax_Research/.scratch/v5_macos_20261216/vod/checkpoints/heal/VOD-E031_b1_heal_tied_heads_lr4e6 u0000 u0250 qkv,proj,fc1 | tee $X/VOD-E031_logs/dwc.txt`. The "ALL" value must lie in [0.4, 1.6].
     - Training loss: the mean of the `loss` column of `$E/train_log.csv` over updates 201–250 must be below its mean over updates 1–25. Also report the bins 1–25, 26–50, 51–100, 101–150, 151–200 and 201–250.
     - H31c is supported only if both hold, and refuted if either fails.
   - **Verdicts:** supported iff UB < 0; refuted iff LB > 0; otherwise inconclusive. State which "Use" in Amendment 30 fires.
5. **Record:** results.csv rows, an `experiment_complete` event, and a CURRENT_STATE update.
6. **Cleanup** (the only deletion allowed). Delete E031's checkpoint-dir `input_stats.pt` and `latest.pt` ONLY IF all of these hold:
   - E031 exited rc 0;
   - `$E/whiten_stats.json` `stats_sha256` equals `$B1/whiten_stats.json` `stats_sha256`;
   - each path is a regular file, not a symlink;
   - its realpath is inside `DepthModelMax_Research/.scratch/v5_macos_20261216`.

   Use Python `os.remove` on exactly those two files. Then append a `{"kind":"cleanup","removed":[[path,bytes],...],"reason":...}` event. Keep u0000/u0100/u0250.pt.

## 4. E029 (Amendment 26 §8, Amendment 28; descriptive; subjects S_T, S_B2, S_Wr only)

- **Preconditions:**
  - no MPS job running;
  - headroom ≥ 1.5 GB, otherwise STOP and report;
  - a `experiment_start` event.
- **Compose (MPS, about 0.6 h):**
  `nohup $PY -m research_reset.vodepth.scalefit compose --exp-dir $X/VOD-E029_compose --headfit-exp $X/VOD-E021_r1_headfit --manifest $M --device mps --subject ST-F9r101w+ps+rma7b4c1693e --subject SE-VOD-E022_b2_heal_width_heads-u0250 --subject SW-Wobs-global+ridge > $X/VOD-E029_logs/compose.log 2>&1 &`
  - Create `$X/VOD-E029_logs` first.
  - After the process exits, record its exit status: check the log tail for errors and whether summary.json shows complete.
- **Then:**
  - `python -m research_reset.vodepth.scalefit analyze --exp-dir $X/VOD-E029_compose --h29 --e028-exp $X/VOD-E028_spr 2>&1 | tee $X/VOD-E029_logs/analysis_h29.log`
  - the teacherdist command in `$G/a26_merge_manifest.md` §7, verbatim.
- **Record** as for E028.

## 5. Owner report (required)

Write `$C/session_reports/OPENCODE_REPORT_20261225.md`. Use plain language for a non-expert owner whose goal is to beat established depth models with a model at least 25 % smaller than ViT-L (≤ 248,176,158 params). Include:
1. Per experiment: what it tested, the numbers (with protocol), the verdict, and what it means for the GPU plan.
2. **Whether the HYB221 scale refit (H28e) worked.** HYB221 is the lead candidate: 248,061,327 params (−25.03 %), zero-shot U +1.80 [−4.20, +7.33] vs ViT-L.
3. **Whether a smaller learning rate fixed tied healing (H31a/H31c),** and therefore whether the E030 heal of HYB221 should use step-matched learning rates.
4. Anything that failed, any guard stop, and disk/memory events.
5. A short "next steps for the lead" list.

Also append a short `## Update` to CURRENT_STATE.md pointing to the report.

## 6. Stretch items (only after §2–§5 are done; CPU-only, read-only inputs, new folders only)

**S1. Amendment 29 §3 descriptives on E028's saved train features.**
- Inputs: `$X/VOD-E028_spr/features/*.npz`, each with phi (n,V,h), ell (n,V) and ids, plus its .json. Train frames only; never a dev frame.
- Write a new script in `$X/VOD-E028_post/`:
  - (a) nested leave-one-group-out CV of the ridge refit (λ chosen in inner folds);
  - (b) view-0-only CV;
  - (c) a shrinkage-whitened truncated ridge with k ∈ {4, 8, 16} chosen inside folds;
  - (d) a bias-only control.
- Groups come from the frame ids. Check scalefit.py to see how frames map to groups, by reading only.
- Label all of it descriptive. It cannot change any verdict.

**S2. Design note on step-matched learning rates (no code in research_reset).**
- Read `$X/VOD-E027_step_geometry/amp.py`, `amp_out.txt` and `dwc_out.txt`, and Amendment 30.
- Write `$X/VOD-E027_step_geometry/DESIGN_stepmatch_lr.md`. It should cover:
  - the per-matrix rule lr_m = lr / sqrt(R_m), or separate A/B multipliers;
  - how to compute R_m at build time from the u0 factors and the input statistics;
  - how it plugs into AdamW parameter groups with the warm-up schedule;
  - the tests it would need;
  - how E031's result changes the recommendation.
