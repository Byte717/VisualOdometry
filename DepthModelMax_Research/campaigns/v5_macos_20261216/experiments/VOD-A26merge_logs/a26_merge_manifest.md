# Amendment 26 merge manifest (VOD-E027 / E028 / E029 code): staging vodstage4 -> live

Integrator: tag `integrate`, 2026-12-25. **None of the commands in this file has been run.** No live
file, campaign file or git state was written. All checks below ran on the CPU (OMP 2), one process at a time, no MPS.

- Staging root: `/private/tmp/claude-502/s/825626827942/scratchpad/vodstage4/research_reset/vodepth`
- Live root: `/Users/Shared/Code/Projects/VisualOdometry/research_reset/vodepth`
- Integrator evidence and merge-check scripts: `/private/tmp/claude-502/s/825626827942/scratchpad/a26/integrate/`
  (logs/staging/ = the suite run; ident.py; rows_eq.py; heal_reread.py; g27a.py; read_h27.py; heal_desc.py;
  dryparse.py; cfgcmp.py; test_integrate_scripts.py; td_dry_b1only/)
- Build and review notes: `/private/tmp/claude-502/s/825626827942/scratchpad/a26/` mwm_build.md, mwm_review.md,
  scalefit_build.md, scalefit.md, scalefit_review.md, tdist_build.md, tdist_review.md

## 1. Files: exactly these eight

The live pre-images are the files of identity `a793bdb9…` (live today). Outside these eight, live and staging are
byte-identical (all 23 other vodepth files, and every file under research_reset/ outside vodepth/).

| file | live pre-image sha256 (bytes, lines) | staging sha256 to merge (bytes, lines) | track |
|---|---|---|---|
| heal.py | a47dfd9fb7786862f9440bb080164fc711f68839bd69b8d4220f6a88e7068291 (251,852; 3,879) | c24f9aca155eadfb5b6906e97b7bb93d1080c9cdcda2ed7f9d62d6aab7cb94f9 (254,950; 3,913) | mwm build, reviewed (no defect) |
| headfit.py | 3625c157cdd3996aeff63a890c377a014bf807f263e91c2e3e3ea825a936948f (99,637; 1,708) | bdfaa15aaada79d251434838d0104da38a79521194dbdab6e3277221fba4590a (102,958; 1,757) | mwm build, reviewed (no defect) |
| scalefit.py | absent (new) | e1a8b5b1031facd1cb47ecda072b45016e4f40551e15c7b5f25d18b90091eefb (120,390; 2,076) | scalefit build + review fix D1 |
| teacherdist.py | absent (new) | 6133df2b7af86d9dc71aa09ffaa9b038ac8e14c3ea8b4d422afe67a8dab4ead5 (46,219; 810) | tdist build + review fixes D1, D2 |
| tests/test_heal.py | d8679884162dbf965d8c56870dde3caf85a81b0ac1efa1a7cf898a41206bdb5d (220,165; 3,444) | 94aadea997b4f0349b52ec151c85c1e90cad349021bf8b359d698b5767a4f057 (235,073; 3,671) | +227 lines appended, first 3,444 lines byte-identical |
| tests/test_headfit.py | b90f50ab88eed2d9292b0b84030eec3b168111ec286c81f8e66d39283d1e23f3 (50,155; 770) | a69a65e06c8d9fa6327ccde71c67637eb1f494c87cb6618f4fc158e962c81931 (60,999; 919) | +149 lines appended, first 770 lines byte-identical |
| tests/test_scalefit.py | absent (new) | 4b407f10e81dd4372c9ba424de9888661e57ad463c55988b34760511628a73f3 (53,336; 908) | 25 tests |
| tests/test_teacherdist.py | absent (new) | b537e00a6e9f3830e999ef3136af2fb2f7f4a30d5aff1805530ee8a4c4ebc28d (45,272; 790) | 26 tests |

All eight staging hashes equal the reviewers' final hashes. heal.py / headfit.py change only by the opt-in
`--mask-weight-max` (absent = the old code path, old config hashes; `_weights_rule` is the old body). scalefit.py and
teacherdist.py are new modules that nothing imports. Copy only these eight files, by name.

## 2. Code identity

**Expected after the merge: `e4c8fd550cfb8ab5dfa92e00c5d1220e28c10220d6f7845f11d9eae26cbe0b19`**, valid only if live is
still exactly `a793bdb9afc7e39da657359f95dfe97fa642de92d2af26c4cdebd3631cb3f95c` at merge time.
- Method (ident.py, read-only on live): a scratch copy of live vodepth/ with exactly the eight files copied in. A
  replica of `teacher_eval.vodepth_digest()` gives e4c8fd55…; the real `vodepth_digest()` executed from that scratch
  tree also prints e4c8fd55…; the same real function on live prints a793bdb9…. The scratch tree equals the staging
  tree file for file (staging also digests to e4c8fd55…).
- Any other change under live vodepth/ (a stray .DS_Store too) changes the value: record what `ident` prints.

## 3. Integrator verification (staging, CPU, OMP 2)

**(a) Whole staged suite, one file per process** (`a26/integrate/run_suite.sh`, logs in `a26/integrate/logs/staging/`).
Peak RSS of any process 564 MB (/usr/bin/time -l). Total about 6.6 min.

| file | result | known staging-only failure |
|---|---|---|
| test_alloc | 27 passed | |
| test_calib | 12 passed | |
| test_cohort | 30 passed, 1 failed | test_cli_plan_fetch_check_offline: empty git_head (staging is not a git checkout) |
| test_e017_contract | 2 passed | |
| test_harness | 110 passed, 1 deselected | deselected: test_e24fix_mlp_errors_runs_with_modules_on_mps_and_matches_cpu (runs on MPS; excluded by the no-MPS rule; harness.py is unchanged by this merge) |
| test_headfit | 22 passed | |
| test_heal | 124 passed | (the timing flake did not occur; run alone it passes: 1 passed, 2.2 s) |
| test_memprofile | 64 passed, 2 failed, 1 skipped | No module named depthModelMax in the CLI subprocesses (2); the skip needs depthModelMax under ROOT |
| test_prune | 42 passed | |
| test_scalefit | 25 passed | |
| test_teacher_eval | 47 passed, 1 failed | missing reasonedIdeas/REASONED_IDEAS.md (repo file not in staging) |
| test_teacherdist | 26 passed | (includes a read-only test on the live E022 b1/b2 rows) |
| test_tying | 74 passed, 1 failed | test_cli_end_to_end: empty git_head |
| test_vod_prereg | 16 passed, 55 failed | all 55 FileNotFoundError of campaign / repo files absent from staging |
| test_widthprune | 63 passed | |

**Real failures: none.** Every failure is one of the known staging-only kinds.

**(b) Merge-check scripts, tested on the tiny world** (`test_integrate_scripts.py`, 4 passed, 17.6 s, 510 MB):
- `heal_reread.py` on a tiny tied whitened heads-objective heal run with `--harness-reads`: the rebuilt u0 student
  (headfit.build_heal: recorded input_stats, sha256-checked checkpoint, weight-only load, LoRA merge) is read with
  harness.read_backbone; the u0 row, and with `--controls on` the L/B rows, equal heal's own reads in every scored
  column; nothing in the heal run or its checkpoint folder changes; a second call into the same `--out` is refused; a
  checkpoint with changed bytes fails before any read.
- `rows_eq.py`: volatile columns ignored, the label column only with `--ignore-model`, 1 ulp detected, row order,
  header and non-numeric mismatches detected.
- Read-only checks on real records: b1@u0 vs itself identical, b1@u0 vs b1@u250 different, E023 W-ridge vs E018 W-ridge
  identical (backbone 97530e72…), b1 controls = b2 controls = E023 controls, E023 T0 = E018 T-ps+wf.
- `g27a.py`: passes on b1's weights.json re-derived with the staged `weights_rule(..., mask_max=1.0)` (weights 1 / 1 /
  0.3229063438847227 / 3.57141099496377), fails on a 5e-18 change of one term, fails on b1 vs b1 (no cap).
- `read_h27.py` on VOD-E022_heal_b_analysis (b1 as A, b2 as B): reproduces the recorded b1 u250 − u0 +3.62 [−1.57,
  +7.81] (CURRENT_STATE, event 114); teacherdist on b1's own rows reproduces +0.68 [+0.17, +1.17] (abs:dlms, mechanics_registered true, 2.2 s,
  403 MB).
- `heal_desc.py` reproduces the design record's b1 mask share 68.5 % and grad max/median 62×.

**(c) Real-data evidence for the heal re-read path.** R1's S_B2 u0 read
(`VOD-E021_r1_headfit-SE-VOD-E022_b2_heal_width_heads-u0250@u0000_dev`, identity a793bdb9) equals b2's own u250 heal
read (identity c346f9fc) in every scored column; both record student_sha256 1723536f…. headfit.build_heal +
harness read therefore reproduce a heal read across identities on MPS. (Read-only observation; R1's G2 is the
lead's to record.)

**(d) Dry parse** (`dryparse.py`, staged parsers and pre-run validators, cwd = live root): E027, E027w, E028 (5
subjects + 4 refs), E029 (3 subjects), both scalefit analyze forms, teacherdist and headfit analyze all pass. The E027
config differs from b1's only in `exp_dir` and `mask_weight_max` (1.0). b1's and b2's command.txt re-parsed by the
staged heal reproduce their recorded config.json exactly (only `resume` differs), so the defaults are unchanged.

## 4. Live sequence (zsh), after R1's last invocation

- One MPS job at a time. Long steps run detached through `vodbg`; each log ends with `rc=<exit code>`.
- Never copy the whole staging folder. Copy only the eight files.

```sh
source /Users/Shared/Code/Globals/globalEnv/bin/activate
cd /Users/Shared/Code/Projects/VisualOdometry
R=/Users/Shared/Code/Projects/VisualOdometry
PY=/Users/Shared/Code/Globals/globalEnv/bin/python
S=/private/tmp/claude-502/s/825626827942/scratchpad/vodstage4/research_reset/vodepth
I=/private/tmp/claude-502/s/825626827942/scratchpad/a26/integrate
L=research_reset/vodepth
M=DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments
EV=DepthModelMax_Research/campaigns/v5_macos_20261216/events.jsonl
G=$X/VOD-A26merge_logs
F="heal.py headfit.py scalefit.py teacherdist.py tests/test_heal.py tests/test_headfit.py tests/test_scalefit.py tests/test_teacherdist.py"
vodbg() { local log=$1; shift; nohup /bin/zsh -c "cd $R && $* > $log 2>&1; echo rc=\$? >> $log" > /dev/null 2>&1 & }
ident() { PYTHONDONTWRITEBYTECODE=1 python -B -c "from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()['combined'])"; }
foot() { python -B -c "from research_reset.vodepth import assets as A; t=A.footprint(cap=None, min_free=None); print(f'footprint {t/1e9:.3f} GB, headroom to 25 GB {(25e9-t)/1e9:.3f} GB')" 2>/dev/null; }

# M0. Preconditions (all must hold).
#   - R1 finished: status complete, or the lead stopped it after invocation 2 and recorded S_W as "not run".
#   - Recommended: R1's registered analyses are run and recorded BEFORE M1, under a793bdb9 (as the E022b analyses
#     before the ALG-3 merge). Templates (labels checked against R1's tags and read folders; --h21 is derived):
#       python -m research_reset.vodepth.headfit analyze --exp-dir $X/VOD-E021_r1_headfit --e003 $X/VOD-E003_teacher_baselines
#       python -m research_reset.vodepth.harness analyze --rows $X/VOD-E021_r1_headfit/reads --controls $X/VOD-E021_r1_headfit/reads --h17 VOD-E021_r1_headfit-SE-VOD-E022_b2_heal_width_heads-u0250@u1000,VOD-E021_r1_headfit-SW-Wobs-global+ridge@u1000 --h17-early u0250 --h17-zero u0000 --exp-id VOD-E021 --name r1_h21f --e003 $X/VOD-E003_teacher_baselines
#       python -m research_reset.vodepth.harness analyze --rows $X/VOD-E021_r1_headfit/reads --controls $X/VOD-E021_r1_headfit/reads --h17 VOD-E021_r1_headfit-ST-F9r101w+ps+rma7b4c1693e@u1000,VOD-E021_r1_headfit-SW-Wobs-global+ridge@u1000 --h17-early u0250 --h17-zero u0000 --exp-id VOD-E021 --name r1_h21g --e003 $X/VOD-E003_teacher_baselines
python -c "import json; s=json.load(open('$X/VOD-E021_r1_headfit/summary.json')); print(s['status'], s.get('exit_code'))"
ps aux | grep -E "vodepth\.(heal|harness|teacher_eval|headfit|alloc|scalefit|teacherdist)" | grep -v grep   # must print nothing
ident     # expect a793bdb9afc7e39da657359f95dfe97fa642de92d2af26c4cdebd3631cb3f95c; otherwise section 2 applies
for f in ${=F}; do [ -f $L/$f ] && shasum -a 256 $L/$f || echo "absent $f"; done   # = section 1 live column
for f in ${=F}; do shasum -a 256 $S/$f; done                                          # = section 1 staging column
foot

# M0b. Baseline of the files staging could not run (live-only tests; unchanged by this merge; CPU, about 30 s).
#      Any failure here predates the merge: record it, do not attribute it to the merge.
for f in test_cohort test_memprofile test_teacher_eval test_tying test_vod_prereg; do
  echo "$f: $(OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider $L/tests/$f.py | tail -1)"
done

# M1. Merge-check scripts into the campaign record, then exactly the eight files.
mkdir -p $G
for s in rows_eq.py heal_reread.py g27a.py read_h27.py heal_desc.py; do cp $I/$s $G/$s; done
shasum -a 256 $G/*.py | tee $G/SHA256SUMS
for f in ${=F}; do cp $S/$f $L/$f; done
for f in ${=F}; do shasum -a 256 $L/$f; done          # = section 1 staging column

# M2. Identity.
ID=$(ident); echo $ID    # expect e4c8fd550cfb8ab5dfa92e00c5d1220e28c10220d6f7845f11d9eae26cbe0b19

# M3. Live suite: CPU, one file per process, about 7-8 min, foreground. No MPS job may run now, because test_harness
#     includes the 16x32 MPS regression test (or add --deselect for it if an MPS job is running).
#     Expected: alloc 27, calib 12, cohort 31, e017_contract 2, harness 111, headfit 22, heal 124, memprofile 67 (or
#     66 + 1 skipped), prune 42, scalefit 25, teacher_eval 48, teacherdist 26, tying 75, vod_prereg 71 (as in M0b),
#     widthprune 63. The heal timing flake is the only acceptable intermittent failure: rerun it alone.
for f in test_alloc test_calib test_cohort test_e017_contract test_harness test_headfit test_heal test_memprofile test_prune test_scalefit test_teacher_eval test_teacherdist test_tying test_vod_prereg test_widthprune; do
  echo "$f: $(OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider $L/tests/$f.py | tail -1)"
done 2>&1 | tee $G/live_tests.log
# python -m pytest -q -p no:cacheprovider "$L/tests/test_heal.py::test_a_run_truncated_before_update_1_does_not_judge_rule_6_on_its_zero_shot_read"

# M4. Snapshot (R4; AGENTS.md section 10).
T=$(date +%Y%m%dT%H%M)
tar --exclude __pycache__ -czf $X/VOD-code_snapshots/vodepth_$T.tgz -C research_reset vodepth
(cd $X/VOD-code_snapshots && shasum -a 256 vodepth_$T.tgz >> SHA256SUMS && tail -1 SHA256SUMS)
```

### M5. Post-merge bit-identity checks (Amendment 26 section 5), MPS, one at a time

Both checks compare per_image.csv in every scored column: all columns except forward_s, readout_s, rss_max,
mps_current_peak, mps_driver_peak (rows_eq.py; text equality, so bit-identical floats; 'nan' = 'nan'). A difference
means STOP: record it, start no Amendment 26 run, investigate.

```sh
foot     # needs about 0.33 GB for the four rows below (80.4 MB of dumps per row)

# C1. One E023 row: W-ridge, re-read exactly as VOD-E023_wridge_eval (--no-controls). Measured E023: 81 s, RSS 2.97 GB,
#     MPS driver peak 3.40 GB.
vodbg $G/c1_wridge.log $PY -m research_reset.vodepth.harness eval --manifest $M --plan $X/VOD-E018_wridge_plan --exp-id VOD-A26merge --name wridge_reread --no-controls --max-minutes 60
# after rc=0:
python $G/rows_eq.py --json $G/c1_wridge.json $X/VOD-A26merge_wridge_reread/vitl-W2401+ridge_dev $X/VOD-E023_wridge_eval/vitl-W2401+ridge_dev
#   expect IDENTICAL, backbone_sha256 97530e72… on both sides
python -c "import json; print(json.load(open('$X/VOD-A26merge_wridge_reread/environment.json'))['vodepth_sha256_recursive']['combined'])"   # = $ID

# C2. b1@u0: rebuild b1's u0000.pt student (recorded input_stats.pt, both kept in the scratch) and re-read it with
#     heal's label. build_heal refuses unless the export sha256 equals heal's own read (6a6e5760…). --controls off
#     (one row; estimated 5-6 min) is enough for the merge check; --controls on (3 rows, estimated 9-10 min) also
#     re-reads L/B under the new identity. Not measured: RSS estimated <= 5 GB, MPS driver <= 8 GB (b1's whole run
#     peaked at 4.96 GB RSS / 8.06 GB driver).
vodbg $G/c2_b1u0.log $PY $G/heal_reread.py --exp $X/VOD-E022_b1_heal_tied_heads --update 0 --out $X/VOD-A26merge_b1u0_reread --controls off --device mps
# after rc=0:
python $G/rows_eq.py --json $G/c2_b1u0.json $X/VOD-A26merge_b1u0_reread/VOD-E022_b1_heal_tied_heads@u0000_dev $X/VOD-E022_b1_heal_tied_heads/harness_reads/VOD-E022_b1_heal_tied_heads@u0000_dev
#   expect IDENTICAL, student_sha256 6a6e57603869cb45… on both sides
python -c "import json; d=json.load(open('$X/VOD-A26merge_b1u0_reread/reread.json')); print(d['status'], d['vodepth_combined'], d['build']['heal_read'], round(d['seconds']), d['rss_max_bytes'])"
#   with --controls on, also: python $G/rows_eq.py $X/VOD-A26merge_b1u0_reread/L1200_dev $X/VOD-E022_b1_heal_tied_heads/harness_reads/L1200_dev $X/VOD-A26merge_b1u0_reread/B1200_dev $X/VOD-E022_b1_heal_tied_heads/harness_reads/B1200_dev

# M6. Record the merge (after C1 and C2 print IDENTICAL).
SS=$(shasum -a 256 $X/VOD-code_snapshots/vodepth_$T.tgz | cut -d' ' -f1)
python -c "import json,datetime; open('$EV','a').write(json.dumps({'t':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'kind':'code_merge','what':'Amendment 26: heal/headfit --mask-weight-max (default None = unchanged), scalefit.py (E028/E029), teacherdist.py (descriptive GT-free distances; bootstrap RNG labels diag|A|B|family|metric)','reviews':'scratchpad/a26/mwm_review.md, scalefit_review.md, tdist_review.md, a26_merge_manifest.md','code_identity':'$ID','previous':'a793bdb9afc7e39da657359f95dfe97fa642de92d2af26c4cdebd3631cb3f95c','snapshot':'VOD-code_snapshots/vodepth_$T.tgz','snapshot_sha256':'$SS','bit_identity':{'E023_wridge':'$G/c1_wridge.json','b1_u0':'$G/c2_b1u0.json'},'tests':'$G/live_tests.log','prereg':'Amendment 26 section 5'})+'\n')"
```

## 5. VOD-E027 (Amendment 26 section 6): b1 + `--mask-weight-max 1`

b1's exact command (command.txt, first invocation) with a new folder and the cap as the only changes.
Cost (b1 measured solo where noted): about 1.0–1.2 h (setup + input statistics ≈ 3.4 min to u0000.pt; controls +
u0 read ≈ 6 min; 250 updates × 10.6–10.9 s ≈ 45 min; u100 and u250 reads ≈ 1.5–2.5 min each). MPS driver 8.06 GB,
phys_footprint 10.49 GB, RSS 4.96 GB (b1 measured). Disk +2.51 GB (input_stats 1.434, three milestones 0.336,
latest.pt 0.336, five rows of dumps 0.402), +2.17 GB after its latest.pt is removed.

```sh
mkdir -p $X/VOD-E027_logs
python -c "import json,datetime; open('$EV','a').write(json.dumps({'t':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'kind':'experiment_start','id':'VOD-E027','code_identity':'$ID','prereg':'Amendment 26 section 6'})+'\n')"
foot     # needs >= 2.6 GB headroom
vodbg $X/VOD-E027_logs/heal.log $PY -m research_reset.vodepth.heal run --exp-dir DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E027_b1c_heal_tied_heads_wm1 --manifest DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl --trunk-source moge-vitl --layout F9 --rank 101 --init aligned+split --whiten on --stats-images 48 --tie-metric ps --rank-map DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E020_wf_ps/rank_map.json --lr 2e-5 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads --device mps --objective heads --mask-weight-max 1
# progress: tail -n 3 $X/VOD-E027_b1c_heal_tied_heads_wm1/stdout.txt ; a stop (memory / disk guard) ends with rc=3: rerun the same command + --resume
```

Guards, checked read-only while the run continues (CPU, seconds):

```sh
# G27a, once weights.json exists (about 3 min in): terms_u0 max |diff| 0 vs b1; weights = b1's with mask 1; cap recorded.
python $G/g27a.py $X/VOD-E027_b1c_heal_tied_heads_wm1 $X/VOD-E022_b1_heal_tied_heads | tee $X/VOD-E027_logs/g27a.json
#   expect "G27a": "pass", weights {points 1.0, mask 1.0, scale 0.3229063438847227, normal 3.57141099496377},
#   stats_sha256 equal (5914431f…)
# G27b, once harness_reads.csv has a complete u0000 row (about 12 min in). The label differs by construction:
python $G/rows_eq.py --ignore-model --json $X/VOD-E027_logs/g27b.json $X/VOD-E027_b1c_heal_tied_heads_wm1/harness_reads/VOD-E027_b1c_heal_tied_heads_wm1@u0000_dev $X/VOD-E022_b1_heal_tied_heads/harness_reads/VOD-E022_b1_heal_tied_heads@u0000_dev
#   expect IDENTICAL (student_sha256 6a6e5760… on both sides)
# G27c, the Amendment 24 control-equality gate (record before any statistic is read):
python $X/VOD-E022_logs/ctrl_eq.py $X/VOD-E022_b1_heal_tied_heads/harness_reads $X/VOD-E027_b1c_heal_tied_heads_wm1/harness_reads | tee $X/VOD-E027_logs/g27c_ctrl_eq.json
#   expect identical: true for L1200_dev and B1200_dev
```
- G27b or G27c failing makes H27a descriptive (Amendment 26 section 6). A G27a failure has no registered consequence
  (decision 9).

Analyses after rc=0 (CPU; harness analyze measured 10–24 s, 0.66–0.89 GB on E022–E024; teacherdist 2–4 s, 0.4–0.6 GB):

```sh
# A1. H27a / H27b / H27c: one mixed-identity analysis (Amendment 24 mapping; arm A = E027, its own controls).
python -m research_reset.vodepth.harness analyze --rows $X/VOD-E027_b1c_heal_tied_heads_wm1/harness_reads,$X/VOD-E022_b1_heal_tied_heads/harness_reads --controls $X/VOD-E027_b1c_heal_tied_heads_wm1/harness_reads --allow-mixed-code --h17 VOD-E027_b1c_heal_tied_heads_wm1@u0250,VOD-E022_b1_heal_tied_heads@u0250 --h17-early u0000 --h17-zero u0100 --exp-id VOD-E027 --name analysis --e003 $X/VOD-E003_teacher_baselines 2>&1 | tee $X/VOD-E027_logs/analysis.log

# A2. GT-free teacher distances. TD1 = E027's own rows (one identity; the falsifier's |dl| read):
python -m research_reset.vodepth.teacherdist analyze --rows $X/VOD-E027_b1c_heal_tied_heads_wm1/harness_reads --controls $X/VOD-E027_b1c_heal_tied_heads_wm1/harness_reads --pairs VOD-E027_b1c_heal_tied_heads_wm1@u0250,@u0000 VOD-E027_b1c_heal_tied_heads_wm1@u0100,@u0000 --exp-id VOD-E027 --name teacherdist 2>&1 | tee $X/VOD-E027_logs/teacherdist.log
#     TD2 (descriptive, mixed identities): E027 vs b1 on one common mask
python -m research_reset.vodepth.teacherdist analyze --rows $X/VOD-E027_b1c_heal_tied_heads_wm1/harness_reads $X/VOD-E022_b1_heal_tied_heads/harness_reads --controls $X/VOD-E027_b1c_heal_tied_heads_wm1/harness_reads --allow-mixed-code --pairs VOD-E027_b1c_heal_tied_heads_wm1@u0250,@u0000 VOD-E022_b1_heal_tied_heads@u0250,@u0000 VOD-E027_b1c_heal_tied_heads_wm1@u0250,VOD-E022_b1_heal_tied_heads@u0250 --exp-id VOD-E027 --name teacherdist_vs_b1 2>&1 | tee $X/VOD-E027_logs/teacherdist_vs_b1.log

# A3. The verdicts, the falsifier and the Use condition in one place:
python $G/read_h27.py $X/VOD-E027_analysis VOD-E027_b1c_heal_tied_heads_wm1 VOD-E022_b1_heal_tied_heads $X/VOD-E027_teacherdist | tee $X/VOD-E027_logs/read_h27.json
# A4. Descriptive train-log quantities (mask share of the weighted loss; grad max / median; mask term last / first):
python $G/heal_desc.py $X/VOD-E027_b1c_heal_tied_heads_wm1 $X/VOD-E022_b1_heal_tied_heads | tee $X/VOD-E027_logs/heal_desc.json
```

Reading (protocol: dev_select, common mask, unknown intrinsics, U raw AbsRel primary, family-equal paired log ratio,
26-group bootstrap, 10,000 draws, seed 20261224, one-sided 95 %; lp = 100 × ln ratio):
- H27a = comparisons.csv (subject E027@u0250, ref b1@u0250, U, raw_absrel): supported iff UB < 0; refuted iff LB > 0.
  The harness flag says "not registered" (mixed code); it counts as registered only with G27b and G27c passed and
  recorded first. Its CI covers dev sampling only, not optimisation variance: state this with any attribution.
- H27b = (E027@u0250, E027@u0000, U); H27c = the same in K. Both are within-run pairs read from A1 (precedent:
  H22a′ / H22a2′ were read from the gated mixed analyses, events 105 and 107).
- Falsifier of the mask-weight explanation: H27a point ≥ 0 and TD1 abs:dlms (u250 − u0) LB > 0.
- Use (design record 4.1): H27a supported and TD1 abs:dlms UB ≤ 0 → b1's H22b failure attributed to the weight rule;
  the Amendment 21 trust-region branch is suspended. H27b needs H27c to agree before any U-based Use; H27b fails with
  H27c holding → "heals geometry; U limited by the scale path".
- Section 9: report U with K, Kc, U oracle, |Δℓ| and |Δφ| (TD1 abs:dlms, abs:dfoc); U and K disagreeing →
  "interference-confounded (1c)".
- After the analyses: the run's latest.pt (0.336 GB) can be deleted like the other completed heal runs' (ledger first).

### E027w (conditional: only if H27a is supported), b2 + `--mask-weight-max 1`

```sh
foot     # needs >= 2.6 GB; see section 8 (a cleanup is expected to be needed first)
vodbg $X/VOD-E027_logs/heal_w.log $PY -m research_reset.vodepth.heal run --exp-dir DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E027_b2c_heal_width_heads_wm1 --manifest DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl --trunk-source moge-vitl --layout W --width-plan DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E018_wridge_plan --match-trainable 27965440 --lr 2e-5 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads --device mps --objective heads --mask-weight-max 1
# guards, as G27a-c against b2:
python $G/g27a.py $X/VOD-E027_b2c_heal_width_heads_wm1 $X/VOD-E022_b2_heal_width_heads | tee $X/VOD-E027_logs/g27wa.json      # expect weights 1 / 1 / 0.22706482302922415 / 7.118982434930567
python $G/rows_eq.py --ignore-model --json $X/VOD-E027_logs/g27wb.json $X/VOD-E027_b2c_heal_width_heads_wm1/harness_reads/VOD-E027_b2c_heal_width_heads_wm1@u0000_dev $X/VOD-E022_b2_heal_width_heads/harness_reads/VOD-E022_b2_heal_width_heads@u0000_dev
python $X/VOD-E022_logs/ctrl_eq.py $X/VOD-E022_b2_heal_width_heads/harness_reads $X/VOD-E027_b2c_heal_width_heads_wm1/harness_reads | tee $X/VOD-E027_logs/g27wc_ctrl_eq.json
# analysis (arm A = E027w first) and the non-inferiority read (UB <= +2.0 lp in U and in K):
python -m research_reset.vodepth.harness analyze --rows $X/VOD-E027_b2c_heal_width_heads_wm1/harness_reads,$X/VOD-E022_b2_heal_width_heads/harness_reads --controls $X/VOD-E027_b2c_heal_width_heads_wm1/harness_reads --allow-mixed-code --h17 VOD-E027_b2c_heal_width_heads_wm1@u0250,VOD-E022_b2_heal_width_heads@u0250 --h17-early u0000 --h17-zero u0100 --exp-id VOD-E027 --name w_analysis --e003 $X/VOD-E003_teacher_baselines 2>&1 | tee $X/VOD-E027_logs/w_analysis.log
python $G/read_h27.py $X/VOD-E027_w_analysis VOD-E027_b2c_heal_width_heads_wm1 VOD-E022_b2_heal_width_heads --ni 2.0 | tee $X/VOD-E027_logs/read_h27w.json
python -m research_reset.vodepth.teacherdist analyze --rows $X/VOD-E027_b2c_heal_width_heads_wm1/harness_reads --controls $X/VOD-E027_b2c_heal_width_heads_wm1/harness_reads --pairs VOD-E027_b2c_heal_width_heads_wm1@u0250,@u0000 --exp-id VOD-E027 --name w_teacherdist
```
Cost as E027 (b2's run: 4,752 s including a stop and resume; disk +2.5 GB). Not measured solo.

## 6. VOD-E028 (Amendment 26 section 7): scale-path refit

Not before decision 1 (HYB221, Amendment 27 section 3, is NOT in this build: the run's subject list is fixed at its
start, and `--resume` refuses a changed configuration).

```sh
mkdir -p $X/VOD-E028_logs
python -c "import json,datetime; open('$EV','a').write(json.dumps({'t':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'kind':'experiment_start','id':'VOD-E028','code_identity':'$ID','prereg':'Amendment 26 section 7'})+'\n')"
foot     # needs >= 1.5 GB (17 rows x 80.4 MB of dumps + features of a few MB)
E028="--exp-dir $X/VOD-E028_spr --manifest $M --device mps --subject vitl --subject tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json --subject heal:$X/VOD-E022_b2_heal_width_heads@u0250 --subject width:$X/VOD-E018_wridge_plan --subject tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0 --ref ST-F9r101w+ps+rma7b4c1693e=$X/VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev --ref SE-VOD-E022_b2_heal_width_heads-u0250=$X/VOD-E022_b2_heal_width_heads/harness_reads/VOD-E022_b2_heal_width_heads@u0250_dev --ref SW-Wobs-global+ridge=$X/VOD-E018_ladder_eval/vitl-W2401+ridge_dev --ref ST-F9r101w+ps+rma7b4c1693e+wb0=$X/VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e+wb0_dev --e003 $X/VOD-E003_teacher_baselines"
# R1. Train phase only: features of 132 train frames x 8 views, fits, LOGO-CV, gates.json (no dev frame touched).
vodbg $X/VOD-E028_logs/fits.log $PY -m research_reset.vodepth.scalefit run ${=E028} --fits-only
# after rc=0: G28 per subject and the vitl P1 forecast (train only)
python -c "import json; g=json.load(open('$X/VOD-E028_spr/gates.json'))['subjects']; [print(t, v.get('passed'), v.get('ratio'), v.get('chosen_k'), v.get('p1_forecast')) for t, v in g.items()]"
#   p1_forecast at_risk true -> stop and decide (decision 6) before the reads; else:
# R2. Reads (in-run controls; frozen / +SPR (if G28 passed) / +SPRb per subject; P1, P2, G2-like, phi checks).
vodbg $X/VOD-E028_logs/reads.log $PY -m research_reset.vodepth.scalefit run ${=E028} --resume
python -c "import json; r=json.load(open('$X/VOD-E028_spr/summary.json')); x=r.get('result') or {}; print(r.get('status'), x.get('phase'), x.get('pipeline'), x.get('deviations'))"   # pipeline.void must be false
# A. Registered analysis, then the section 9 distances (|dphi| is not in --h28):
python -m research_reset.vodepth.scalefit analyze --exp-dir $X/VOD-E028_spr --h28 2>&1 | tee $X/VOD-E028_logs/analysis_h28.log
P=VOD-E028_spr
python -m research_reset.vodepth.teacherdist analyze --rows $X/VOD-E028_spr/reads --controls $X/VOD-E028_spr/reads --pairs $P-ST-F9r101w+ps+rma7b4c1693e+SPR,$P-ST-F9r101w+ps+rma7b4c1693e $P-ST-F9r101w+ps+rma7b4c1693e+SPRb,$P-ST-F9r101w+ps+rma7b4c1693e $P-SE-VOD-E022_b2_heal_width_heads-u0250+SPR,$P-SE-VOD-E022_b2_heal_width_heads-u0250 $P-SE-VOD-E022_b2_heal_width_heads-u0250+SPRb,$P-SE-VOD-E022_b2_heal_width_heads-u0250 $P-SW-Wobs-global+ridge+SPR,$P-SW-Wobs-global+ridge $P-SW-Wobs-global+ridge+SPRb,$P-SW-Wobs-global+ridge $P-ST-F9r101w+ps+rma7b4c1693e+wb0+SPR,$P-ST-F9r101w+ps+rma7b4c1693e+wb0 $P-ST-F9r101w+ps+rma7b4c1693e+wb0+SPRb,$P-ST-F9r101w+ps+rma7b4c1693e+wb0 --exp-id VOD-E028 --name teacherdist 2>&1 | tee $X/VOD-E028_logs/teacherdist.log
#   drop the pairs of any +SPR row that was not read (G28 failed) or of a TB0 that was not admitted
```
- Reading: H28a (T0+SPR < T0), H28b (vs +SPRb), H28c (b2), H28d (W-ridge), TB0 secondary; UB < 0 supported, LB > 0
  refuted. E028 is void if P1 or P2 fails (and, as built, if the vitl φ check vs E003 fails: decision 5). Falsifier:
  G28 passed but dev rms Δℓ(+SPR) ≥ 0.95 × the frozen row's.
- Cost (not measured): the design record estimates ≈ 1.1 h for T0, b2 and W-ridge (teacher views 1,056 forwards ≈
  9 min; per subject ≈ 18 min; controls 3 min). The vitl pipeline control and TB0 add an estimated ≈ 0.3–0.4 h →
  ≈ 1.4–1.5 h. MPS driver ≤ 6 GB (design); RSS ≤ 5.3 GB during the tied builds (design; E023 eval measured 4.76 GB).
  Disk ≈ 1.4 GB with TB0 (scalefit review).

## 7. VOD-E029 (Amendment 26 section 8, descriptive), after R1 and E028

```sh
mkdir -p $X/VOD-E029_logs
foot     # needs >= 1.2 GB
# Run from the repository root (R1's checkpoints.csv paths are relative). The three registered subjects only (not S_W):
vodbg $X/VOD-E029_logs/compose.log $PY -m research_reset.vodepth.scalefit compose --exp-dir $X/VOD-E029_compose --headfit-exp $X/VOD-E021_r1_headfit --manifest $M --device mps --subject ST-F9r101w+ps+rma7b4c1693e --subject SE-VOD-E022_b2_heal_width_heads-u0250 --subject SW-Wobs-global+ridge
python -m research_reset.vodepth.scalefit analyze --exp-dir $X/VOD-E029_compose --h29 --e028-exp $X/VOD-E028_spr 2>&1 | tee $X/VOD-E029_logs/analysis_h29.log
C=VOD-E029_compose
python -m research_reset.vodepth.teacherdist analyze --rows $X/VOD-E029_compose/reads --controls $X/VOD-E029_compose/reads --pairs $C-ST-F9r101w+ps+rma7b4c1693e@u1000,@u0000 $C-ST-F9r101w+ps+rma7b4c1693e@u1000+scale,@u0000 $C-ST-F9r101w+ps+rma7b4c1693e@u1000+dense,@u0000 $C-SE-VOD-E022_b2_heal_width_heads-u0250@u1000,@u0000 $C-SE-VOD-E022_b2_heal_width_heads-u0250@u1000+scale,@u0000 $C-SE-VOD-E022_b2_heal_width_heads-u0250@u1000+dense,@u0000 $C-SW-Wobs-global+ridge@u1000,@u0000 $C-SW-Wobs-global+ridge@u1000+scale,@u0000 $C-SW-Wobs-global+ridge@u1000+dense,@u0000 --exp-id VOD-E029 --name teacherdist 2>&1 | tee $X/VOD-E029_logs/teacherdist.log
```
- Reading: Δ(x) = lp(x) − lp(X@u0000) in U / K / Kc raw and U oracle; "scale path dominant" iff |Δ(scale)| > |Δ(dense)|
  in U; the parts need not add up. Each in-run re-read is compared with R1's own row (recorded).
- Cost (not measured): ≈ 0.6 h (design record). Disk ≈ 1.15 GB with `--subject` for the 3 tags (scalefit review; the
  design's 0.6 GB omitted the re-reads). `--rereads off` saves about 0.5 GB but leaves `--h29` without its X@u0000
  rows, so every Δ is None.

R1 descriptive distances (Amendment 26 section 4, "teacherdist after the merge"; one identity; drop S_W if not run):
```sh
H=VOD-E021_r1_headfit
python -m research_reset.vodepth.teacherdist analyze --rows $X/VOD-E021_r1_headfit/reads --controls $X/VOD-E021_r1_headfit/reads --pairs $H-SL@u1000,@u0000 $H-ST-F9r101w+ps+rma7b4c1693e@u1000,@u0000 $H-SE-VOD-E022_b2_heal_width_heads-u0250@u1000,@u0000 $H-SW-Wobs-global+ridge@u1000,@u0000 $H-SW-Wflap-uniform+bc@u1000,@u0000 --exp-id VOD-E021 --name r1_teacherdist 2>&1 | tee $X/VOD-E021_logs/r1_teacherdist.log
```

## 8. Resources: measured vs estimated

| step | time | memory | disk | basis |
|---|---|---|---|---|
| staged suite (15 files) | 6.6 min | ≤ 0.56 GB RSS | 0 | measured (this integration) |
| live suite (M3) | 7–8 min | ≤ 0.6 GB | 0 | estimated from the staged run |
| C1 W-ridge re-read | 81 s | RSS 2.97 GB, driver 3.40 GB | 80 MB | measured (VOD-E023_wridge_eval) |
| C2 b1@u0 re-read | 5–6 min (controls off), 9–10 min (on) | RSS ≤ 5 GB, driver ≤ 8 GB | 80 MB / 241 MB | estimated (b1 run, R1 S_B2 build) |
| E027 | 1.0–1.2 h | driver 8.06 GB, phys 10.49 GB, RSS 4.96 GB | +2.51 GB (+2.17 after latest.pt) | b1 measured; duration estimated |
| E027w | ≈ 1.1 h | as b2 (not extracted) | +2.5 GB | estimated |
| E028 (with TB0) | ≈ 1.4–1.5 h (design 1.1 h without vitl/TB0) | driver ≤ 6 GB, RSS ≤ 5.3 GB | ≈ 1.4 GB | estimated (design; scalefit review) |
| E029 (3 subjects) | ≈ 0.6 h | as E028 | ≈ 1.15 GB | estimated (design; scalefit review) |
| harness analyze | 10–24 s | 0.66–0.89 GB | < 5 MB | measured (E022–E024 analyses) |
| teacherdist | 2–4 s | 0.40–0.59 GB | < 1 MB | measured (this integration; tdist review) |

Disk (assets.footprint, 25 GB code cap; measured 2026-12-25 ≈ 13:45 while R1 ran):
- Now 22.34 GB, of which R1's in-flight files 5.43 GB; everything else 16.91 GB (measured).
- R1 retains ≈ 2.46 GB at its end (VERIFY.md; trunk / target caches and latest.pt are deleted by headfit) → ≈ 19.4 GB.
- + merge checks 0.16–0.32 GB → ≈ 19.7. + E027 2.51 peak → ≈ 22.2 (21.9 after latest.pt). + E028 1.4 → ≈ 23.3.
  + E029 1.15 → ≈ 24.4 GB. E027w (+2.5) does not fit without a cleanup (VERIFY.md reached the same conclusion).
  All projections are estimates.
- The 30 GB hard limit (AGENTS.md section 4) also counts this session's scratchpad (1.5 GB now).
- Cleanup candidates (campaign-owned; ledger first; lead's decision 10):
  - E027 latest.pt (0.336 GB) after its analyses;
  - the merge-check dumps (0.08–0.32 GB) after the comparison is recorded (per_image.csv stays);
  - b1's or E027's input_stats.pt (1.434 GB each; expected identical stats_sha256 5914431f…; recomputable on MPS in
    about 1 min; build_heal / heal_reread need the run's own file, so deleting it costs a re-read path);
  - VOD-E020_alloc_stats_in48 / ho48 (1.436 GB each): needed only if the HYB track recomputes from them;
  - weights/dinov2 (1.218 GB) is a download: refetching it would exceed the remaining 474 MB download budget
    (Amendment 26 section 11). Do not delete it while anything may need it.

## 9. Decisions for the lead

1. **Merge timing and HYB221.** Amendment 26 section 5 says one merge after R1; Amendment 27 section 4 says the HYB
   (and TB0) support is built after this build and merges with it after R1. This build has TB0 but no HYB221. Options:
   (a) merge this now (R1 done), run E027, and merge the HYB build before E028 (a second identity; record the
   deviation from "one merge"); (b) wait for the HYB build and review, then merge everything (E027 waits); (c) run E028
   now without HYB221 and read H28e in a separate scalefit run (its own controls; H28e is within-run). E028 must not
   start before this is decided.
2. **R1 first.** Amendment 26 registers 3 R1 invocations (S_W last) and no vodepth change until the last one ends.
   Run and record R1's analyses (M0 templates) before M1, under a793bdb9. If S_W is cut, record it as not run first.
3. **b1@u0 merge re-read.** C2 as a separate re-read (recommended; `--controls off`, ≈ 5 min, 80 MB), or accept E027's
   own G27b as the "b1@u0 re-read" (saves ≈ 5 min, but the merge would then be certified only after E027 starts).
4. **Merge-check names.** `VOD-A26merge_wridge_reread`, `VOD-A26merge_b1u0_reread`, `VOD-A26merge_logs`: accept or
   rename; keep or delete their dumps after recording.
5. **scalefit consequences not in the registration** (scalefit review 5.2): a failed vitl φ check vs E003 voids E028;
   a failed student φ dev check makes that subject descriptive. Accept as recorded deviations or amend.
6. **P1 risk.** Real h = 1024 (n/h = 1.03). Synthetic simulation says safe (fold shift ≤ 1.8e-8), but keep the
   `--fits-only` → read `p1_forecast` → `--resume` sequence. If `at_risk` is true, an amendment is needed before reads.
7. **E029 subjects.** Pass `--subject` for S_T, S_B2, S_Wr only (Amendment 26 section 8; the default would add S_W,
   +0.32 GB).
8. **teacherdist.** Record the RNG label scheme (`diag|A|B|family|metric`; harness-style labels would move CIs by
   ≈ 0.1 lp). Fix the row set before each section 9 report: recommended = each run's own reads + its controls (TD1);
   cross-identity distances (TD2) are descriptive. Decide whether train-split rows may be labelled "mechanics
   registered" (harness analyze accepts dev_select only).
9. **E027 guards.** G27a failing has no stated consequence (G27b/G27c → H27a descriptive): decide (stop the run, or
   finish it as descriptive). H27b/H27c are read from the gated mixed analysis A1 (precedent H22a′); its common mask
   includes b1's rows.
10. **Disk.** A cleanup before E027w (and likely before E029) is needed: choose from section 8's candidates.
11. **mwm open points.** headfit accepts `--mask-weight-max` with `--loss-weights unit` (mask = min(1, M)): keep or
    refuse; caps below 1/R = 0.01 allowed (no floor); a hand-edited weights.json with an invalid or JSON-`true` cap
    gets a generic message / compares equal to 1.0. None affects E027 (cap 1.0, auto rule).
12. **Live MPS test.** test_harness's 16×32 MPS regression test runs in M3; run M3 only between R1's end and E027's
    start, or deselect it.
13. **scalefit H28 roles with HYB221.** Two spliced subjects leave TB0 unassigned unless `analyze --roles` is given
    (HYB track).
