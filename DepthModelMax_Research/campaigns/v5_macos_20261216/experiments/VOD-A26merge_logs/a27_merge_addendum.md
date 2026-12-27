# Amendment 27 merge addendum (HYB221 in VOD-E028): staging vodstage5 -> live

Integrator: A27 `integrate`, 2026-12-25. This file amends `a26_merge_manifest.md`. **None of the commands below has
been run on live.** Nothing in the live repository, the campaign directory or git was written; all checks ran on the
CPU (OMP 2), one process at a time, no MPS, no ViT-L load. A `find -newer` sweep of the live repository after all
checks lists no file written (only git's own `.git/fsmonitor--daemon/cookies`, which none of these processes touch).

What this addendum replaces in the A26 manifest:
- section 1: the scalefit.py and tests/test_scalefit.py rows (the other six rows are unchanged and re-verified);
- section 2: the expected identity (**e4c8fd55… is superseded; do not record it**);
- section 4: the copy source `S` (vodstage5, not vodstage4), the M2 expectation, the M3 expected counts, the M6 event text;
- section 6: the E028 commands (HYB221 subject and ref from the first invocation);
- section 8: the E028 row and the disk projection;
- section 9 items 1 and 13 (resolved here).
Everything else in the A26 manifest (M0b, M1 merge-check scripts from `a26/integrate`, M4, M5 C1/C2, E027, E027w, E029)
is unchanged.

Evidence and scripts: `/private/tmp/claude-502/s/825626827942/scratchpad/a27/integrate/`
(treecmp.py, run_suite.sh, ident.py, dryparse.py; logs/treecmp.log, logs/staging/ (suite), logs/heal_flake_rerun.log,
logs/ident.log, logs/dryparse.log, logs/tw_hyb.log; tw/ = a kept tiny-world HYB run used to test the one-liners below).
Build and review notes: `/private/tmp/claude-502/s/825626827942/scratchpad/a27/` hyb_build.md, hyb_review_a.md,
hyb_review_b.md.

## 1. Files: exactly these eight (copy from vodstage5)

Live pre-images re-hashed now (identity a793bdb9…). Staging: `vodstage5/research_reset/vodepth`.

| file | live pre-image sha256 (bytes; lines) | vodstage5 sha256 to merge (bytes; lines) | vs A26 manifest |
|---|---|---|---|
| heal.py | a47dfd9fb7786862f9440bb080164fc711f68839bd69b8d4220f6a88e7068291 (251,852; 3,879) | c24f9aca155eadfb5b6906e97b7bb93d1080c9cdcda2ed7f9d62d6aab7cb94f9 (254,950; 3,913) | unchanged |
| headfit.py | 3625c157cdd3996aeff63a890c377a014bf807f263e91c2e3e3ea825a936948f (99,637; 1,708) | bdfaa15aaada79d251434838d0104da38a79521194dbdab6e3277221fba4590a (102,958; 1,757) | unchanged |
| scalefit.py | absent (new) | **ea8fc5c434013faa31172cb4e1885abba4571c570b1fa3739c7b6b53e48d72af (151,994; 2,518)** | was e1a8b5b1… (120,390; 2,076): HYB subject build |
| teacherdist.py | absent (new) | 6133df2b7af86d9dc71aa09ffaa9b038ac8e14c3ea8b4d422afe67a8dab4ead5 (46,219; 810) | unchanged |
| tests/test_heal.py | d8679884162dbf965d8c56870dde3caf85a81b0ac1efa1a7cf898a41206bdb5d (220,165; 3,444) | 94aadea997b4f0349b52ec151c85c1e90cad349021bf8b359d698b5767a4f057 (235,073; 3,671) | unchanged |
| tests/test_headfit.py | b90f50ab88eed2d9292b0b84030eec3b168111ec286c81f8e66d39283d1e23f3 (50,155; 770) | a69a65e06c8d9fa6327ccde71c67637eb1f494c87cb6618f4fc158e962c81931 (60,999; 919) | unchanged |
| tests/test_scalefit.py | absent (new) | **fba21d69da3b8401271e36aae821d287c19683ba84f228de0420017c9f6a196c (100,272; 1,618)** | was 4b407f10… (53,336; 908): 37 tests (25 + 5 builder + 2 review A + 5 review B) |
| tests/test_teacherdist.py | absent (new) | b537e00a6e9f3830e999ef3136af2fb2f7f4a30d5aff1805530ee8a4c4ebc28d (45,272; 790) | unchanged |

- scalefit.py ea8fc5c4… is the builder's file; both reviews left it unchanged.
- test_scalefit.py is append-only along the whole chain (checked by prefix hashes): its first 908 lines = A26 4b407f10…,
  first 1,292 = builder 6445edd5…, first 1,371 = review A a122f5e0…, all 1,618 = review B fba21d69….
- Tree comparison (treecmp.py, 1,412 files under research_reset/): vodstage5 differs from vodstage4 in exactly these two
  files. vodstage5 differs from live in exactly the eight files (4 changed, 4 new). Live vodepth has 27 files, none of
  them missing from staging, and no __pycache__ in vodstage5.

## 2. Code identity

**Expected after the merge: `a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f`** (31 files). This is
valid only if live is still exactly `a793bdb9afc7e39da657359f95dfe97fa642de92d2af26c4cdebd3631cb3f95c` at merge time.

- **Live today: a793bdb9…** Both the real `teacher_eval.vodepth_digest()` run on live (read-only, bytecode off) and the
  replica give this value.
- Method (a27/integrate/ident.py, the A26 method with the source changed): a scratch copy of live vodepth/ with exactly
  the eight files copied in from vodstage5. The replica digest is a1671169…, and the real `vodepth_digest()` executed from
  that scratch tree also prints a1671169…. The scratch tree equals vodstage5 file for file.
- A26's expected value e4c8fd55… belongs to the vodstage4 set and must not be used.
- Any other change under live vodepth/ (a stray .DS_Store too) changes the value: record what `ident` prints.
- E024 (the HYB221 reference row) ran under a793bdb9… (VOD-E024_eval/environment.json `vodepth_sha256_recursive`). Every
  non-test module of live today equals E024's recorded file, so the harness, tying, widthprune and alloc code that built
  HYB221 is the code scalefit calls.

## 3. Integrator verification (vodstage5, CPU, OMP 2)

**(a) Whole staged suite, one file per process** (`a27/integrate/run_suite.sh`, the A26 script with the root changed;
logs in `a27/integrate/logs/staging/`). Total 346 s; peak RSS of any process 563,920,896 B (test_teacherdist).
`harness.__file__`, `scalefit.__file__` and `teacher_eval.__file__` resolve to vodstage5.

| file | result | classification |
|---|---|---|
| test_alloc | 27 passed | |
| test_calib | 12 passed | |
| test_cohort | 30 passed, 1 failed | known staging-only: test_cli_plan_fetch_check_offline, empty git_head (staging is not a git checkout) |
| test_e017_contract | 2 passed | |
| test_harness | 110 passed, 1 deselected | deselected: test_e24fix_mlp_errors_runs_with_modules_on_mps_and_matches_cpu (MPS; no-MPS rule) |
| test_headfit | 22 passed | |
| test_heal | 123 passed, 1 failed | the known heal timing flake: test_a_run_truncated_before_update_1_does_not_judge_rule_6_on_its_zero_shot_read (`--max-hours 0.0001`; the tiny run did 2 updates before the wall cap). Rerun alone: 1 passed, 1.96 s, 362 MB. heal.py and test_heal.py are identical in vodstage4 and vodstage5 |
| test_memprofile | 64 passed, 2 failed, 1 skipped | known staging-only: No module named depthModelMax in the CLI subprocesses (2); the skip needs depthModelMax under ROOT |
| test_prune | 42 passed | |
| test_scalefit | **37 passed** (86 s, 512 MB) | |
| test_teacher_eval | 47 passed, 1 failed | known staging-only: reasonedIdeas/REASONED_IDEAS.md absent from staging |
| test_teacherdist | 26 passed | |
| test_tying | 74 passed, 1 failed | known staging-only: test_cli_end_to_end, empty git_head |
| test_vod_prereg | 16 passed, 55 failed | known staging-only: all 55 are FileNotFoundError of campaign or repo files absent from staging (46 of them VOD-PREREG.md) |
| test_widthprune | 63 passed | |

**Real failures: none.** For cohort, memprofile, teacher_eval, tying and vod_prereg, the set of failed and skipped test
ids is identical to the A26 integrator's run.

**(b) Live baseline of the staging-only files.** `a27/m0b_live_baseline.log` (15:16; written before this integration,
not by me) shows cohort 31, memprofile 67, teacher_eval 48, tying 75 and vod_prereg 71 passed on live. That is A26 M0b
already done.

**(c) Dry parse** (`a27/integrate/dryparse.py`; staged parsers and pre-run validators; cwd = live root; 0.8 s, 254 MB;
nothing written). Result: `DRYPARSE OK`.
- **E028, 6 subjects and 5 refs:**
  - passes `check_run_args`, including `preflight_hyb`;
  - roles in subject order are L, T0, B2, WR, TB0, HYB, one subject per role, so `analyze --h28` needs no `--roles`.
    This resolves A26 §9 item 13.
  - run-level `deviations_of` is [].
- **HYB preflight on the real records:**
  - label vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0 and tag ST-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0;
  - composed sha256 568c469d… and mlp_plan_digest 4236ae27… equal the registered constants;
  - ViT-L dims 24 / 1024 / 4096 / 1370 / 14;
  - width credit 7,343,616; planned_trunk 228,250,624; net 220,907,008, equal to the E024 row's `compressed_backbone`.
- **Ref backbone sha256 (read-only):**
  - T0: 500699ac…
  - b2@u250: 1723536f… (student)
  - W-ridge: 97530e72…
  - TB0: 6bcaeb43…
  - **HYB221: 13b3f268…**, equal to `HYB221_BACKBONE_SHA256`.
- **Other commands:**
  - E029 passes `check_run_args`;
  - E027 differs from b1 only in exp_dir and mask_weight_max, and E027w parses;
  - scalefit `analyze --h28` and `--h29` parse;
  - teacherdist parses with the E027 pairs and with the 10 E028 pairs (section 5);
  - headfit analyze parses.
- The E018 W-ridge files TB0 and HYB221 need are present under
  `DepthModelMax_Research/.scratch/v5_macos_20261216/vod/harness/VOD-E018_wridge_plan/`.

**(d) Statistics frames and split (from the reviews; not repeated here).**
- VOD-E018_wridge_plan, E024's `--plan`, lists the same 48 statistics frames as VOD-E014_harness_plan (ids sha 68046efa…).
- Only E018 records the fit/val split (f49d26ff…, `matches_plan` true). With E014 the build would be the same but would
  carry one recorded deviation, so the E028 HYB subject uses VOD-E018_wridge_plan.
- Moment blocks: cap ∪ iso = cap = pairs 5-6 … 17-18. Tie-statistics blocks: [1..18] for both the T0 and the HYB spec.
- E024 manifest = `$M`.

**(e) One-liners.** Every `python -c` check in section 5 was run against a kept tiny-world HYB run
(`a27/integrate/tw/…/VOD-E9HA_hyb`, the builder's end-to-end test re-run with `--basetemp`; 1 passed, 13.8 s, 483 MB).
They print what is described below.

## 4. Live sequence: changes to A26 section 4

R1 (E021) is complete. I checked this read-only: VOD-E021_r1_headfit/summary.json has status complete and exit_code 0,
r1_inv3.log ends "headfit complete (exit 0)", and VOD-E021_r1_h21f / _h21g exist. No python process was running at
integration time. Recording R1 and its analyses before M1 is the lead's step (A26 M0, decision 2).

Replace in the A26 variable block:
```sh
S=/private/tmp/claude-502/s/825626827942/scratchpad/vodstage5/research_reset/vodepth     # was vodstage4
I=/private/tmp/claude-502/s/825626827942/scratchpad/a26/integrate                       # unchanged: M1 merge-check scripts
```
F (the eight names), G, M, X, EV, vodbg, ident and foot are unchanged.

- **M0:** `ident` must print a793bdb9…. The two shasum loops must equal section 1's live and vodstage5 columns. M0b is
  done (section 3b); rerun it only if live changed since.
- **M1:** unchanged. Copy the five merge-check scripts from `$I` into `$G`, then exactly the eight files from the new `$S`.
- **M2:** `ID=$(ident); echo $ID` must print **a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f**.
- **M3** (live suite; CPU; one file per process; about 6–8 min, estimated). Expected:
  - alloc 27, calib 12, cohort 31, e017_contract 2;
  - harness 111 (110 + 1 deselected if an MPS job is running);
  - headfit 22, heal 124, memprofile 67 (or 66 + 1 skipped), prune 42;
  - **scalefit 37**;
  - teacher_eval 48, teacherdist 26, tying 75, vod_prereg 71, widthprune 63;
  - total 758.
  - The heal timing flake is the only acceptable intermittent failure: rerun it alone (A26's commented command).
  - test_scalefit includes one read-only test on the real E024 records, test_hyb221_label_tag_and_reference_from_the_real_e024_records,
    which runs on live.
- **M4 and M5 (C1, C2):** unchanged.
- **M6:** record the merge with this event (A26's, with the A27 parts added):
```sh
SS=$(shasum -a 256 $X/VOD-code_snapshots/vodepth_$T.tgz | cut -d' ' -f1)
python -c "import json,datetime; open('$EV','a').write(json.dumps({'t':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'kind':'code_merge','what':'Amendment 26 + Amendment 27 section 4: heal/headfit --mask-weight-max (default None = unchanged), scalefit.py (E028/E029; TB0 and HYB subjects, HYB221 = tied:...:mlp=composed.json with the W-ridge block-0 splice, H28e co-primary), teacherdist.py (descriptive GT-free distances; bootstrap RNG labels diag|A|B|family|metric)','staging':'vodstage5','reviews':'scratchpad/a26/mwm_review.md, scalefit_review.md, tdist_review.md, a26_merge_manifest.md; scratchpad/a27/hyb_build.md, hyb_review_a.md, hyb_review_b.md, a27_merge_addendum.md','code_identity':'$ID','previous':'a793bdb9afc7e39da657359f95dfe97fa642de92d2af26c4cdebd3631cb3f95c','snapshot':'VOD-code_snapshots/vodepth_$T.tgz','snapshot_sha256':'$SS','bit_identity':{'E023_wridge':'$G/c1_wridge.json','b1_u0':'$G/c2_b1u0.json'},'tests':'$G/live_tests.log','prereg':'Amendment 26 section 5; Amendment 27 section 4'})+'\n')"
```

## 5. VOD-E028 (Amendment 26 §7 + Amendment 27 §3): replaces A26 section 6

Run it after E027 (A26 order), with no other job holding memory. Use this exact subject list **from the first
invocation**: `--resume` refuses a changed configuration.

```sh
mkdir -p $X/VOD-E028_logs
python -c "import json,datetime; open('$EV','a').write(json.dumps({'t':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'kind':'experiment_start','id':'VOD-E028','code_identity':'$ID','prereg':'Amendment 26 section 7; Amendment 27 section 3 (HYB221, H28e)'})+'\n')"
foot     # needs >= 1.75 GB headroom (20 rows x 80.4 MB of dumps + features)
HT=ST-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0
HREF=$X/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev
E028="--exp-dir $X/VOD-E028_spr --manifest $M --device mps --subject vitl --subject tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json --subject heal:$X/VOD-E022_b2_heal_width_heads@u0250 --subject width:$X/VOD-E018_wridge_plan --subject tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0 --subject tied:$X/VOD-E018_wridge_plan:ps:mlp=$X/VOD-E024_composed_cap/composed.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0 --ref ST-F9r101w+ps+rma7b4c1693e=$X/VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev --ref SE-VOD-E022_b2_heal_width_heads-u0250=$X/VOD-E022_b2_heal_width_heads/harness_reads/VOD-E022_b2_heal_width_heads@u0250_dev --ref SW-Wobs-global+ridge=$X/VOD-E018_ladder_eval/vitl-W2401+ridge_dev --ref ST-F9r101w+ps+rma7b4c1693e+wb0=$X/VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e+wb0_dev --ref $HT=$HREF --e003 $X/VOD-E003_teacher_baselines"

# F1. Train phase only. HYB221 is built first and admitted or refused (backbone sha256 vs the E024 row) BEFORE the
#     teacher pass; then features of 132 train frames x 8 views, fits, LOGO-CV, gates.json. No dev frame is touched.
vodbg $X/VOD-E028_logs/fits.log $PY -m research_reset.vodepth.scalefit run ${=E028} --fits-only
# after rc=0:
# F2a. HYB221 admission (fits phase). Expect: status None | admitted True | built 13b3f268... | ref 13b3f268... |
#      identity all_equal True []. Admitted=False -> status not_admitted: E028 continues without it, H28e is not run.
python -c "import json; r=json.load(open('$X/VOD-E028_spr/summary.json'))['result']['subjects']['$HT']; a=r.get('admission') or {}; i=a.get('identity_vs_reference') or {}; print('status', r.get('status'), '| admitted', a.get('passed'), '| built', str(a.get('subject_backbone'))[:12], '| ref', str(a.get('reference_backbone'))[:12], '| identity all_equal', i.get('all_equal'), i.get('mismatched'), '|', r.get('reason'))" | tee $X/VOD-E028_logs/hyb_admission_fits.txt
# F2b. G28 per subject and the vitl P1 forecast (train only). The HYB row shows status not_admitted if F2a failed.
python -c "import json; g=json.load(open('$X/VOD-E028_spr/gates.json'))['subjects']; [print(t, v.get('status'), v.get('passed'), v.get('ratio'), v.get('chosen_k'), v.get('p1_forecast')) for t, v in g.items()]" | tee $X/VOD-E028_logs/gates.txt
#      p1_forecast at_risk true -> stop and decide (A26 decision 6) before the reads.

# R1. Reads: in-run controls; frozen / +SPR (if G28 passed) / +SPRb per subject; P1, P2, phi checks. HYB221 is rebuilt
#     once (features reused), and its frozen read must equal the E024 row in every scored column.
vodbg $X/VOD-E028_logs/reads.log $PY -m research_reset.vodepth.scalefit run ${=E028} --resume
# after rc=0:
python -c "import json; r=json.load(open('$X/VOD-E028_spr/summary.json')); x=r.get('result') or {}; print(r.get('status'), x.get('phase'), x.get('pipeline'), x.get('deviations'))"   # pipeline.void must be false
# R2a. HYB221 after the reads. Expect: status read | frozen == E024 row True | reads frozen/SPR/SPRb read (SPR not_read if G28 failed)
python -c "import json; r=json.load(open('$X/VOD-E028_spr/summary.json'))['result']['subjects']['$HT']; a=r.get('admission') or {}; print('status', r.get('status'), '| frozen == E024 row', a.get('frozen_vs_reference_identical'), '| reads', {k: v.get('status') for k, v in (r.get('reads') or {}).items()}, '| descriptive', r.get('descriptive_reasons'), '|', r.get('reason'))" | tee $X/VOD-E028_logs/hyb_admission_reads.txt
# R2b. Independent cross-check (recommended; read-only, seconds): the same comparison with A26's rows_eq.py.
HR=$(python -c "import json; print(json.load(open('$X/VOD-E028_spr/summary.json'))['result']['subjects']['$HT']['reads']['frozen']['row_dir'])")
python $G/rows_eq.py --ignore-model --json $X/VOD-E028_logs/hyb_frozen_vs_e024.json $HR $HREF   # expect IDENTICAL, backbone 13b3f268... both sides

# A1. Registered analysis (H28a-d, H28-TB0 and H28e).
python -m research_reset.vodepth.scalefit analyze --exp-dir $X/VOD-E028_spr --h28 2>&1 | tee $X/VOD-E028_logs/analysis_h28.log
python -c "import json; s=json.load(open('$X/VOD-E028_spr/analysis_h28/summary.json'))['result']; print('roles', s['roles']); print('void', s.get('void'), 'registered', s.get('registered')); [print(h['id'], h.get('verdict'), h.get('point_lp'), h.get('lb95_lp'), h.get('ub95_lp'), 'confirmatory', h.get('confirmatory'), 'co-primary', h.get('co_primary_with'), h.get('cause') or '', h.get('reason') or '', h.get('descriptive') or '') for h in s['hypotheses']]; print(s.get('multiplicity')); print(s.get('selection_disclosure'))" | tee $X/VOD-E028_logs/h28_verdicts.txt
# A2. Section 9 distances (|dphi| is not in --h28). A26's 8 pairs + the 2 HYB221 pairs. Drop the pairs of any +SPR row
#     that was not read (G28 failed), or of a TB0 / HYB221 that was not admitted.
P=VOD-E028_spr
python -m research_reset.vodepth.teacherdist analyze --rows $X/VOD-E028_spr/reads --controls $X/VOD-E028_spr/reads --pairs $P-ST-F9r101w+ps+rma7b4c1693e+SPR,$P-ST-F9r101w+ps+rma7b4c1693e $P-ST-F9r101w+ps+rma7b4c1693e+SPRb,$P-ST-F9r101w+ps+rma7b4c1693e $P-SE-VOD-E022_b2_heal_width_heads-u0250+SPR,$P-SE-VOD-E022_b2_heal_width_heads-u0250 $P-SE-VOD-E022_b2_heal_width_heads-u0250+SPRb,$P-SE-VOD-E022_b2_heal_width_heads-u0250 $P-SW-Wobs-global+ridge+SPR,$P-SW-Wobs-global+ridge $P-SW-Wobs-global+ridge+SPRb,$P-SW-Wobs-global+ridge $P-ST-F9r101w+ps+rma7b4c1693e+wb0+SPR,$P-ST-F9r101w+ps+rma7b4c1693e+wb0 $P-ST-F9r101w+ps+rma7b4c1693e+wb0+SPRb,$P-ST-F9r101w+ps+rma7b4c1693e+wb0 $P-$HT+SPR,$P-$HT $P-$HT+SPRb,$P-$HT --exp-id VOD-E028 --name teacherdist 2>&1 | tee $X/VOD-E028_logs/teacherdist.log
```

**Reading** (dev_select, common mask, unknown intrinsics, U raw AbsRel, paired family-equal log ratio, 26-group
bootstrap, 10,000 draws, one-sided 95 %; lp = 100 × ln ratio):
- **Co-primaries.** H28a (T0+SPR < T0) and **H28e (HYB221+SPR < HYB221)** are co-primary and read without multiplicity
  correction; this is disclosed. Supported iff UB < 0; refuted iff LB > 0; otherwise inconclusive.
- **Secondaries:** H28b (vs +SPRb), H28c (b2), H28d (W-ridge) and H28-TB0, as in A26.
- **Selection disclosure.** Every HYB221 result carries the Amendment 27 §2 disclosure: HYB221 was selected on
  dev_select readouts that were not its registered primary. `analyze` prints it in summary.json and report.txt.
- **H28e is not run** (verdict not_run, with its cause) when HYB221 is not admitted (fits or reads), when G28 fails for
  HYB221 (+SPR not read), or when E028 is void. In the void case the estimate is kept as `descriptive_estimate`.
- **Admission does not by itself make E028 or H28a fail.** E028 is void only on a P1 / P2 failure, or a vitl φ check
  failure against E003 (A26 decision 5).
- **Falsifier** (per subject, H28e included): G28 passed, but dev rms Δℓ(+SPR) ≥ 0.95 × the frozen row's (`dev_dl`).
- **Section 9 reporting.** Report U with K, Kc, U oracle and |Δℓ| / |Δφ| (A2); no parity claim from dev_select
  (Amendment 27 §5).

## 6. Resources (labelled)

| item | value | basis |
|---|---|---|
| staged suite, 15 files | 346 s; ≤ 0.564 GB RSS | measured (this integration) |
| live suite M3 | about 6–8 min; ≤ 0.6 GB | estimated from the staged runs |
| E024 eval (2 HYB builds, T0 and TB0 builds, G24, 4 tied rows and 2 controls) | 1,103 s; peak RSS 9,516,007,424 B; HYB moments 3,758,096,384 B float64 (CPU) | measured (VOD-E024_eval summary/progress) |
| one HYB221 build in scalefit | about 3–4 min; peak RSS about 8–9.5 GB while the moments are held, falling after the release | estimated (builder, from E024) |
| E028 with TB0 and HYB221 | about 1.8–2.0 h in total, with two HYB builds (F1, then the R1 rebuild) | estimated (A26 1.4–1.5 h + about 25–30 min for HYB221) |
| E028 guards | RSS cap 24 GB; `--min-free-pct 20` (about 6.9 GB of 34.4 GB must stay free); MPS driver abort 12 GB | defaults of scalefit run |
| E028 disk | about 1.65 GB (20 rows × 80.4 MB + features), up from A26's 1.4 GB | estimated |

Disk (assets.footprint, 25 GB code cap):
- Measured now (2026-12-25, after R1 ended): 19.365 GB, headroom 5.635 GB. The session scratchpad holds a further
  1.72 GB, which counts toward the 30 GB hard limit.
- Projection (estimates): merge checks C1 / C2 +0.16–0.32 GB → about 19.5–19.7 GB.
  - E027 peak +2.51 GB → about 22.0–22.2 GB (21.7–21.9 GB after its latest.pt is deleted).
  - E028 +1.65 GB → about 23.4–23.6 GB.
  - E029 +1.15 GB → **about 24.5–24.7 GB**, which leaves under 0.5 GB of margin under 25 GB.
  - E027w (+2.5 GB) does not fit without a cleanup.

## 7. Decisions for the lead

1. **Merge plan (resolves A26 §9 item 1).** One merge of the eight vodstage5 files after R1 (R1 is complete), giving
   identity a1671169…. This is A26 option (b): HYB is now in the build, so there is no second identity and the
   "one merge" rule (Amendment 26 §5, Amendment 27 §4) holds. Then E027, then E028 with HYB221 from its first invocation.
2. **HYB plan dir.** Use VOD-E018_wridge_plan (the builder and both reviews agree). It gives zero subject deviations.
   VOD-E014_harness_plan would give the same label with one deviation, which makes H28e descriptive.
3. **Fits-phase admission order.** With a HYB subject, phase 1 builds and admits HYB221 before the teacher pass
   ("before any feature extraction", read literally). Runs without HYB are unchanged; this was verified on 191 and 554
   output files. Accept.
4. **Rebuild-mismatch risk (review A risk 1).** A reads-phase HYB rebuild that differs from its fits-phase record
   refuses the whole run, which also voids H28a. It is not treated as "HYB not admitted". T0 and TB0 behave the same way.
   This needs MPS to reproduce E024 once and then differ, so it is unlikely. Accept, or amend before E028 starts.
5. **MPS determinism of the fc2-input moment pass.** It has run once (E024); a second run has not been tested. E028's
   F1 admission is the test. If HYB221 is not admitted, the registered consequence applies (H28e not run, E028
   continues). Any investigation is a later decision.
6. **Recorded nits (no code change made; the eight files are final as listed):**
   - In a void run, H28e becomes not_run with a `descriptive_estimate`, while H28a keeps a non-confirmatory verdict.
   - `admission.passed` stays true after a reads-phase refusal; read `status` and `frozen_vs_reference_identical`.
   - The Amendment 27 §2 disclosure appears at analysis level and in report.txt, not inside the H28e record.
   - The `run --subject` help string does not list `mlp=`. The module docstring and the error messages do.
   - G24 is not re-run inside scalefit; this is recorded as a note in the identity.
7. **Disk.**
   - Keep the E018 W-ridge files (`.scratch/.../vod/harness/VOD-E018_wridge_plan/`) until E028 ends; TB0 and HYB221
     need them.
   - E028's HYB build computes its statistics in memory and reads none of VOD-E020_alloc_stats_in48 / ho48
     (no reference in scalefit, harness or headfit). Those files (1.436 GB each) are candidates for the cleanup that
     E029 is projected to need (section 6), unless VOD-E030 is to reuse them.
8. **Memory.** Start E028 only when no other job holds memory: the HYB build's estimated 8–9.5 GB RSS plus the
   `--min-free-pct 20` guard.
9. **Optional R2b cross-check** (rows_eq on the HYB frozen read vs E024): keep it in the record. It costs seconds and
   checks scalefit's own admission independently.
