# X38a run order, cost table and commands

**Status:** draft (Y5, 2026-12-28), with the lead's decisions of 2026-12-28, reviews A and B and the frozen dev manifest folded in. Nothing here has run on a GPU. Start only after RULES.md is frozen.
**Estimates:** numbers marked [EST] are estimates. Measured rates replace them at decision D1.
**Launcher:** `research_autonomy/code/nextgen/x38a/x38a.sbatch` (one step per job; it prints `HOST`/`JOB`/GPU first and `EXIT <code>` last). Teacher labels use Y1's `nextgen/label.sbatch`.
**Success** is exit 0 plus the step's done record (`done.jsonl` line, `DONE.json`, or the `STAGED`/`VERIFIED`/`AUDIT`/`VALIDITY`/verdict line). A file existing is not success.
**Hosts:** all X38a data lives on **ilab3**. Only two steps run elsewhere, both on ilab1, where C1 is: the C1 ingest and the dev-panel file list. The lead copies their output to ilab3 (§1).

## 0. Before the first job
1. **RULES frozen:** reviews A and B are applied; a commit or a sha256 goes to the lead.
2. **Code on the cluster:** the cluster copy (`$VO/code/ra`) is the frozen revision, with `nextgen/x38a/frozen.json` (the manifest's sha256 and the power calibration). Every run records the code digest, which covers `frozen.json`.
3. **Prerequisites:**
   - Y3's frozen manifest `/common/users/$USER/vo/ng_dev/manifest.json`, sha256 `0c64d07b9aaae55a197d1da6afb9d0b8e7d2eb706c6b2bc4fd8863798c4c2174` (`DEV_MANIFEST.md`). Every step that reads it refuses another file (exit 2).
   - This tree's `nextgen/evaluate.py` (3cb2c3c1 or later) deployed: `dev_score.py` reads InSpaceType (pfm), ORAD-3D and Infinigen2 (16-bit PNG) with its `read_raw`.
   - Y1's web labels of shards 0–58 (`$NG/labels/<t>_U`, SHARD_FORMAT v1.2) finished for the five teachers and for `moge2_vitb`. Until then the targets step exits 6.
   - `moge2_vitb` and `moge2_vits` weights in `$HF_HOME` (offline; a missing file fails at once; X38a downloads nothing).
   - Free space: `df -h /freespace/local` on ilab3 ≥ 60 GB besides Y1/Y4 data (§6).
4. **Login-node variables** (after `ilab login`; paths expand on the login node; `$USER` is never written out):

```sh
S=/common/users/$USER/vo/code/ra/nextgen; J=$S/x38a/x38a.sbatch; X=/common/users/$USER/vo/x38a; C=/freespace/local/$USER/train; NG=/freespace/local/$USER/ng
export DEV_MANIFEST=/common/users/$USER/vo/ng_dev/manifest.json; DEVM=$DEV_MANIFEST     # required by files, dedupe, timing, fit, dev, power, validity, verdict, export
TEACH="moge2 metricanything_pointmap foundationgeo unik3d unidepth_v2"; BF16="moge2 metricanything_pointmap foundationgeo"
HOME_SETS=ARKitScenes,Argoverse2,Hypersim,TartanAirV2,MetricScenes-photo,MetricScenes-video
R3() { for a in a b c d; do for s in 0 1 2; do printf "$X/runs/$a$s${RUN_TAG:-},"; done; done; printf "$X/runs/c480${RUN_TAG:-}"; }; RUNS=$(R3)   # then remove D1's cuts
mkdir -p $X; echo "$(date -Is) <step> <job id>" >> $X/jobs.txt     # log every job id (GPU-h accounting at D1)
```

- **At most four GPUs at once** across X38a jobs, and X38a shares them with Y1's web labelling, which runs now on ilab3. X38a GPU jobs start as the lead frees GPUs.
- `sbatch` passes the login shell's exported variables (`DEV_MANIFEST`, `RUN_TAG`, `DEV_OUT`) to the job.

## 1. C1 to ilab3 (ingest on ilab1, the lead copies)

| Step | Command | Check |
|---|---|---|
| 1.1 test | `sbatch -J x38a_test -t 00:20:00 $J test` | `37 passed` (needs pytest in `$VO/env`) |
| 1.2 ingest (ilab1, CPU) | `sbatch -J x38a_ingest -w ilab1 -t 04:00:00 $J ingest $C/c1/ark,$C/c1/av2,$C/c1/hs,$C/c1/ta,$C/c1/ms1,$C/c1/ms2 $C/src/ark,$C/src/av2,$C/src/hs,$C/src/ta,$C/src/ms1,$C/src/ms2 /freespace/local/$USER/x38a_c1` | See below |
| 1.3 report-tier panel list (ilab1, CPU) | `sbatch -J x38a_files -w ilab1 -t 00:30:00 $J files $X/devpanels.txt` | `FILES 1968 (6.72 GB) … photos without a panel file under it: 3029` (the ranked tier, which is not under ilab1's `/freespace/local`: expected, not an error) |
| 1.4 copy C1 shards (the lead) | `sbatch -J x38a_stage -w ilab1 -t 01:00:00 $J stage out c1 /freespace/local/$USER/x38a_c1`, then `sbatch -J x38a_stage -w ilab3 -t 01:00:00 $J stage in c1 $NG`, then `rm -r $X/stage/c1` | `STAGED n files` (the job prints the size), then `VERIFIED n files in …/ng`. **≈ 7 GB [EST]** |
| 1.5 copy the report tier (the lead) | `sbatch -J x38a_stage -w ilab1 -t 01:00:00 $J stage out devpanels /freespace/local/$USER $X/devpanels.txt`, then `sbatch -J x38a_stage -w ilab3 -t 01:00:00 $J stage in devpanels /freespace/local/$USER`, then `rm -r $X/stage/devpanels` | `STAGED 1968 files`, then `VERIFIED 1968 files`. **6.72 GB** (Y3's measurement) |

**Ingest check (1.2).**
- The last line reads `DONE: … shards [900000, E] train, [950000, H] stop+gate`. Set `NT=$((E-899999))`.
- Missing source frames must be ≤ 1% (else exit 2).
- Counts per family are in `x38a/c1_shards.json`.

**What 1.4 copies.** C1's photos in SHARD_FORMAT (`images/shard-9*.tar`), the truth in label format (`x38a/gt/`), and `x38a/c1_photos.jsonl` and `x38a/c1_shards.json`. They land in ilab3's `$NG` without overwriting anything there.

**What 1.5 copies.** The report tier only: the C1 gate and stop frames of the six report sets, `/freespace/local/$USER/train/src/{ark,av2,hs,ms1,ms,ta}` (each panel's `index.jsonl` plus the listed npz), to the same absolute paths on ilab3, so the manifest's paths work unchanged. ilab3's own `train/ark` and `train/av2` are other paths and are not touched.
- **The ranked tier needs no copy** (`DEV_MANIFEST.md`): ZEDD, RELLIS-3D and FIORD are on `/common`; InSpaceType, ORAD-3D and Infinigen2 on ilab3's disk (indexes on `/common`); CARLA and PanoInfinigen under ilab3's `/freespace/local/$USER/train/{ca,pi}`.

**Copy routes.**
- `/common/users/$USER` has ≈ 29 GB free. The two stages are sequential and each is deleted after `VERIFIED`, so the peak is ≈ 7 GB.
- Node-to-node alternative, if ssh from ilab1 to ilab3 works (unverified): `ilab run ilab1 'rsync -a /freespace/local/$USER/x38a_c1/ ilab3:/freespace/local/$USER/ng/'`, and `rsync -a --files-from=$X/devpanels.txt /freespace/local/$USER/ ilab3:/freespace/local/$USER/` for the panels. Then run `stage in` checks by hand, or skip them.

## 2. Labels, base, targets, power (ilab3)

| Step | Command | Check |
|---|---|---|
| 2.1 C1 labels, same 5 teachers and precisions as the web | `P=$(( (NT+3)/4 )); prev=; for t in $TEACH; do o=; case " $BF16 " in *" $t "*) o="--dtype bf16";; esac; prev=$(sbatch --parsable -J ng_label_${t}_U -w ilab3 --array=0-3%4 -t 03:00:00 ${prev:+-d afterany:$prev} $S/label.sbatch $t U $P 900000 $o); echo $t $prev; done` | Each `$NG/labels/<t>_U/done.jsonl` lists the NT train shards; `dtype` bf16 for the three MoGe-like teachers, fp32 for the two Uni models. Ranges that overshoot find no shard (stop+gate start at 950000) |
| 2.2 fp32 audit | `sbatch -J x38a_audit -w ilab3 -t 01:00:00 -d afterany:$prev $J audit` | `AUDIT LIST 500 photos, 100 per family, … sites`, then `AUDIT ACCEPT {'ARKitScenes': 100, …}` and exit 0. `FLAG` (exit 5): stop before 2.4 and give `$X/audit.json` to the lead (RULES §12.3). A leftover `$NG/x38a/audit_fp32/images` symlink from the old layout stops it (remove the link) |
| 2.3 base (B on whole photos and crops) | `sbatch -J x38a_base -w ilab3 --array=0-3%4 -t 04:00:00 $J base 15 0` (web 0–59), `sbatch -J x38a_base -w ilab3 --array=0-3%4 -t 02:00:00 $J base $P 900000`, `sbatch -J x38a_base -w ilab3 -t 01:00:00 $J base 10 950000` | `$NG/x38a/base/done.jsonl` lists 59 web + all C1 shards. Exit 3 = a shard had > 5% failed views |
| 2.4 targets (CPU) | `sbatch -J x38a_targets -w ilab3 -t 04:00:00 $J targets 0 59`, `… $J targets 900000 $((900000+NT))`, `… $J targets 950000 950010 --no-teachers` | `DONE`, exit 0. Exit 6 = shards still wait for B or labels: rerun the same command later (built shards are skipped) |
| 2.5 dedupe against the dev tier (CPU, after 1.5) | `sbatch -J x38a_dedupe -w ilab3 -t 01:00:00 $J dedupe` | `DEDUPE n of ≈59000 web photos within 10 bits of 4991 dev photos`; `$X/targets/dev_dedupe.json` |
| 2.6 merge (CPU) | `sbatch -J x38a_merge -w ilab3 -t 00:30:00 $J merge` | Exit 0 and `summary.json` with `complete: true`. Exit 2: a part missing, a training row without teachers, or the B check (a group median of `b_check` > .01, or none at all): stop |
| 2.7 free B maps | `sbatch -J x38a_rm -w ilab3 -t 00:10:00 $S/../gpu.sbatch bash -c 'rm -f /freespace/local/$USER/ng/x38a/base/shard-*.tar'` | After 2.6 passes. Only B's maps go (≈ 21 GB); the scalar `.npz` files stay |
| 2.8 timing | `sbatch -J x38a_timing -w ilab3 -t 00:30:00 $J timing a` and the same with `c` | A fresh run each time (the job removes the timing state), hard cap 250 steps. `img_s_steady` (steps 50–250), `wait_frac`, `mem_gb` in the last line of `$X/timing/<arm>/log.jsonl`; the header prints the CPUs. Never a result |
| 2.9 power (CPU), before any arm's dev output | B's errors on the ranked photos: Y3's `moge2_vitb` records if they exist, `sbatch -J x38a_power -t 01:00:00 $J power '<out>/moge2_vitb_[0-9]*.jsonl'`; else a B-only dev pass on the ranked sets, `sbatch -J x38a_dev -w ilab3 --array=0-1 -t 01:00:00 $J dev none 2 ZEDD,RELLIS-3D,FIORD,InSpaceType,CARLA,Infinigen,ORAD-3D` (≈ 0.35 GPU-h, from the reserve), then `sbatch -J x38a_power -t 01:00:00 $J power` | `positive_control_passes`, `kill_powered`, `design_can_pass`, `p_pass_at_cal`. Exit 2 = B errors for < 99% of the ranked photos. Journal the sha256 of `$X/power.json` before step 4.1. If `design_can_pass` is false, write it down now (RULES §9) |

**Targets check (2.4–2.6).**
- `summary.json`: drops per reason (`dev photo match` among them), `b_check`, `gt_vs_cons` on the C1 photos, the rows of arms a–d, `complete`, `shards`, `targets_sha256`.
- Put the sha256 of `targets.jsonl` in the journal. `train_tower.py` refuses a `targets.jsonl` whose sha256 differs from `summary.json`'s, or one without `complete: true`.

### Decision D1 (before any fit; `$X/decision.json` plus a RULES amendment; no arm result exists yet)
- **The decision file** `$X/decision.json` is `{"run_tag": "", "cut": [<cut runs, e.g. "d2", "c480">], "views_s": v, "gpu_h_spent": h}`. The readouts read exactly the runs it names (`validity`: a0–a2; `verdict` and `export`: a–d × 0–2 and c480, less the cuts, all with the run tag). They never cut a, b or c.
- **Inputs, measured:**
  - training views/s `v` = `img_s_steady` of 2.8;
  - GPU-h spent (`sacct -j <ids from jobs.txt> -X --format=JobID,Elapsed,AllocTRES`).
- **Remaining:**
  - 13 runs × 192,000 / v;
  - dev ≈ 4,991 photos × (2 B + 26 tower forwards);
  - controls, if Y3 has not run them;
  - CPU steps 0.5;
  - reserve 3.
- **Cuts**, in this order, until total ≤ 45 GPU-h and training ≤ 10 GPU-h (lead: d's seeds first):
  1. d2;
  2. d1;
  3. c48;
  4. d0;
  5. the reserve to 1.
- **Speed thresholds** for training ≤ 10 GPU-h:
  - 13 runs need v ≥ 69.3 views/s;
  - 12 need ≥ 64.0;
  - 11 need ≥ 58.7;
  - 10 need ≥ 53.3;
  - a, b, c alone (9 runs) need ≥ 48.0.
  - Below 48, stop and ask the lead. The recipe never changes for speed.

## 3. Fits (ilab3) and the early validity check

| Step | Command | Check |
|---|---|---|
| 3.1 a0–a2 | `for s in 0 1 2; do sbatch -J x38a_fit -w ilab3 -t 03:00:00 $J fit a $s; done` | `$X/runs/a<s>/DONE.json`, step 2000, `EXIT 0`. Exit 2 with `STOP:` = the manifest is not the frozen one, `DEV_MANIFEST` unset, targets not from a complete merge, a training photo in a dev-tier family or site, or the manifest's C1 site keys do not match: stop. Resume = the same command; a finished run is a no-op |
| 3.2 home dev for a0–a2 | `DEV_OUT=$X/dev_validity sbatch -J x38a_dev -w ilab3 --array=0-1 -t 02:00:00 $J dev $X/runs/a0${RUN_TAG:-},$X/runs/a1${RUN_TAG:-},$X/runs/a2${RUN_TAG:-} 2 $HOME_SETS` | 2 parts written, named `dev_manifest_<sets hash><run tag>_runs<hash>_<i>of2` |
| 3.3 validity | `DEV_OUT=$X/dev_validity sbatch -J x38a_validity -w ilab3 -t 00:20:00 $J validity` | `VALIDITY {"passes": true …}`, exit 0. Exit 2 = refused (home coverage < 99%: a part is missing; or the runs differ). On exit 4, see below |
| 3.4 other arms, ≤ 4 at a time | `for r in "b 0" "b 1" "b 2" "c 0"; do sbatch -J x38a_fit -w ilab3 -t 03:00:00 $J fit $r; done`; then `"c 1" "c 2" "d 0" "d 1"`; then `"d 2" "c48 0"` (less what D1 cut) | `DONE.json` for each. Run dirs `$X/runs/<arm><seed>`; c48's is `c480` |

**Exit 4 at 3.3:** the one amendment of RULES §6.
- Record it, and set `"run_tag": "_lr3"` in `$X/decision.json`.
- `export RUN_TAG=_lr3`, then rerun a0–a2 with `$J fit a <s> lr=3e-5`.
- Repeat 3.2–3.3: the new parts carry `_lr3` and another run-list hash, and the validity check reads only the `_lr3` runs.
- Every later fit uses `RUN_TAG=_lr3 … fit <arm> <seed> lr=3e-5`; `R3` then names the `_lr3` runs.
- A second failure is INVALID: stop.

## 4. Dev, verdict (ilab3)

| Step | Command | Check |
|---|---|---|
| 4.1 dev | `sbatch -J x38a_dev -w ilab3 --array=0-3%4 -t 04:00:00 $J dev $RUNS 4` (`$RUNS` from `R3`, less D1's cuts) | Every part has `.meta.json` and `.jsonl`; failures per set printed |
| 4.2 controls (shared with Y3; skip what exists) | Y3's `evaluate.py <model> dev:$DEVM:all <out> --frames=W --cams=U` for moge2, metricanything_pointmap, moge2_vitb, foundationgeo, unik3d, unidepth_v2 (fp32, as `models.py` runs them) | `<out>/<model>_<i>.jsonl` |
| 4.3 verdict | `sbatch -J x38a_verdict -w ilab3 -t 01:00:00 $J verdict --controls moge2=<out>/moge2_[0-9]*.jsonl,metricanything_pointmap=<out>/metricanything_pointmap_[0-9]*.jsonl,moge2_vitb=<out>/moge2_vitb_[0-9]*.jsonl,foundationgeo=<out>/foundationgeo_[0-9]*.jsonl,unik3d=<out>/unik3d_[0-9]*.jsonl,unidepth_v2=<out>/unidepth_v2_[0-9]*.jsonl --targets $X/targets/targets.jsonl --root $NG` | One verdict line; `$X/readout.json` (coverage against the manifest, `run_check`, leave-one-family-out, `near_threshold`). Exit 2 = the runs differ (the mark is INVALID). Keep the `_[0-9]*` globs: `moge2_*` would also match moge2_vitb, and the readout refuses mixed models |
| 4.4 recount | `sbatch -J x38a_export -t 00:20:00 $J export`, then a fresh agent runs Y3's `judge.py $X/judge_records --slope=x38a_B:x38a_c0+x38a_c1+x38a_c2 --sets=<ranked sets> --home=$HOME_SETS --cams=U` | Same marks as 4.3 under RULES §7's recount rule, else UNCLEAR |

## 5. Cost table (GPU-h)
- **Rates:**
  - measured by Y1's smoke on ilab3 (RTX 4500 Ada; `X38_nextgen/SMOKE_RESULT.md`, model seconds): 5-teacher label .495 s/photo (MoGe-like in bf16); fp32 MoGe-like three .826 s; B .172 s/view;
  - × 1.2 for I/O and warm-up [EST];
  - tower 70 views/s training and .03 s per forward [EST].
- **Counts:**
  - C1 train ≈ 10.4k photos [EST], C1 holdout 1,962 (C1's stored records);
  - web 59,000 photos (≈ 57.8k with `split = train`);
  - dev 4,991 photos (the frozen manifest: ranked 3,029 + home 1,962).
- Web labels are Y1's job, already running: 0 here.
- CPU steps hold a GPU in this template and are counted.

| # | Step | Formula | Planned | If 1.5× slower |
|---|---|---|---:|---:|
| 1 | test, ingest, file list (CPU) | | 1.1 | 1.1 |
| 2 | copies 1.4 (≈ 7 GB), 1.5 (6.72 GB) (CPU; 0 if done node-to-node) | 4 jobs | 1.0 | 1.0 |
| 3 | C1 teacher labels | 10.4k × .495 s × 1.2 + 20 model loads | 2.1 | 3.2 |
| 4 | fp32 audit (stratified list, own shard) | 500 × .826 s × 1.2 + 3 loads | 0.2 | 0.3 |
| 5 | B on C1 | (12.4k whole + 20.8k crops) × .172 s × 1.2 | 1.9 | 2.9 |
| 6 | B on web | (59k whole + 115.6k crops) × .172 s × 1.2 | 10.0 | 15.0 |
| 7 | targets, dedupe, merge (CPU) | | 1.2 | 1.2 |
| 8 | timing a, c (fresh 250-step runs) | 2 × (start-up + 24,000 views / v) | 0.4 | 0.6 |
| 9 | fits: a, b, c, d × 3 seeds + c48 | 13 × 192,000 / 70 s | 9.9 | 14.9 |
| 10 | home dev for validity (a0–a2) | 1,962 × (2 × .172 + 6 × .03) s × 1.2 | 0.35 | 0.5 |
| 11 | dev, 13 runs, whole + 1.5× zoom | 4,991 × (2 × .172 + 26 × .03) s × 1.2 | 1.9 | 2.8 |
| 12 | controls (0 if Y3 runs them anyway) | 4,991 × 1.172 s × 1.2 | 2.0 | 3.0 |
| 13 | power, verdict, export (CPU) | | 0.3 | 0.3 |
| 14 | reserve (the §6 amendment would cost ≈ 2.6; a B-only dev pass for 2.9 ≈ 0.35) | | 3.0 | 3.0 |
| | **Total** | | **35.4** | **49.8** |
| | training (row 9; cap 10) | | 9.9 | 14.9 |

- **Training speed is the binding limit.** At 70 views/s the 13 runs fit just under 10 GPU-h, so D1 decides with the measured v.
- **1.5× slower case (v ≈ 47 views/s):** even a, b, c alone (9 runs) need 10.3 GPU-h, over the training cap, so the D1 rule stops and asks the lead. With those cuts the total would be ≈ 43.
- **Wall clock at four GPUs [EST]:**
  - ingest and copies ≈ 3 h;
  - C1 labels and audit ≈ 1 h;
  - B ≈ 3 h;
  - fits ≈ 3 h;
  - dev ≈ 1 h;
  - plus queue waits behind Y1's labelling.

## 6. Storage [EST]
- **ilab3 `$NG`, besides Y1/Y4 data** (peak ≈ 42 GB, ≈ 21 GB after 2.7; labels and C1 shards are kept for P3):
  - C1 shards ≈ 7 GB;
  - C1 labels 10.4k × 5 × 0.2 MB ≈ 10 GB;
  - B maps 208k views × 0.1 MB ≈ 21 GB (deleted at 2.7);
  - audit shard and labels ≈ 0.4 GB;
  - training state 13 × 0.3 GB.
- **ilab3 `/freespace/local/$USER/train/src/{ark,av2,hs,ms1,ms,ta}`:** the copied report tier, 6.72 GB. The ranked tier is read in place.
- **ilab1:** the ingest root ≈ 7 GB (delete after 1.4 is verified).
- **`/common`:**
  - one stage at a time: ≈ 7 GB (C1 shards), then 6.72 GB (report tier) (29 GB free);
  - `$X` ≈ 3 GB (targets, 13 EMA checkpoints, dev records, logs).

## 7. Failure and resume
- **Every step is rerunnable:** done shards are skipped; a dev part is skipped only for the same manifest, sets, part and run list (names and `final.pt` hashes); a run with `DONE.json` and the same settings is a no-op (other settings: refused); a fit resumes from `state.pt` with the same settings only, keeping its head-shift record; a timing run always starts fresh and never trains past its cap.
- **Targets:** exit 6 means some shards still wait for B or labels; rerun the same command later. The merge exits 2 until every part exists and the B check passes.
- **Teacher failures:** a teacher failing > 5% of a shard stops that shard (exit 3). Fix the cause and rerun the same command; never raise `--max-fail` without a recorded reason.
- **Non-finite gradients:** more than 50 non-finite gradient steps in a row stop a fit. One rerun with the same seed after a recorded fix; a second failure leaves the run "not run".
- **After the verdict:** keep `targets.jsonl`, the EMA `final.pt` files, dev records, `power.json`, `audit.json`, `readout.json` and every log. Delete `$NG/x38a/state`, `$NG/x38a/audit_fp32/images` and any leftover `$X/stage`.
