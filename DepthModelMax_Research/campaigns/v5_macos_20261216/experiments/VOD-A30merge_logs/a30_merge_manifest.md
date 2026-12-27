# Amendment 30 code merge manifest (heal layout X for VOD-E030): staging vodstage6 -> live

Integrator, 2026-12-26. **Nothing in this file has been run on live.** No live file, campaign file or git state was
written. All integrator checks: CPU, OMP 2, one test process at a time, no MPS, no real weights.

- Staging: `/private/tmp/claude-502/s/825626827942/scratchpad/vodstage6/research_reset/vodepth`
- Live: `/Users/Shared/Code/Projects/VisualOdometry/research_reset/vodepth`
- Integrator evidence: `/private/tmp/claude-502/s/825626827942/scratchpad/a30/integrate/` (treecmp.py, ident.py, dryparse.py, run_suite.sh, test_integrate_scripts.py, logs/)
- Build and reviews: `/private/tmp/claude-502/s/825626827942/scratchpad/a30/` build.md, design_final.md, review_a.md, review_b.md
- The session scratchpad is not durable (a reboot or cleanup can remove the staging tree). Merge or snapshot it first.

## 0. Read before merging: E030 command differs from the builder's

1. **lr.** Amendment 30 "Otherwise" fired (H31a inconclusive): **E030 uses 4e-6 for the tie factors**, disclosed as
   unconfirmed. build.md, design_final.md and the task text say 2e-5. heal has one lr for all trainables (no per-group
   lr), so this manifest uses `--lr 4e-6` for tie factors, vectors and adapters.
2. **Mask weight.** E027 refuted the cap (H27a: capped heal worse by +7.16 lp). This manifest **omits
   `--mask-weight-max`** (the default rule, as b1 and E031). build.md left `M` open.

Both are the lead's decisions, to be fixed in the E030 amendment (next free number: 31) before any E030 run.

## 1. Files: exactly these three

| file | live pre-image sha256 | staging sha256 to merge |
|---|---|---|
| heal.py | c24f9aca155eadfb5b6906e97b7bb93d1080c9cdcda2ed7f9d62d6aab7cb94f9 | bb5212d9f02c1dbcd21d5fd55d907bb594e990b054aef21f4e2ef0b8266b98f6 |
| tests/test_heal_x.py | absent (new; 20 tests) | a2f2754a3a937f524183816f060ac33ce999ea6e21740de3fc83a7bba061a3ab |
| tests/test_heal_x_review_a.py | absent (new; 4 tests) | 7298208352d205bb3e020b62cd522d099cde3e34577b0cf1202fb9c74953cc67 |

Tree compare over research_reset/ (1,414 staging / 1,412 live files, caches excluded): only heal.py differs, the two
test files are staging-only, nothing is live-only.

## 2. Code identity

- Live today: `a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f` (31 files; real vodepth_digest).
- **Expected after merge: `3f8dde86d7885a495715a9fe37cea3c4287b37b95be80ce782318918f1a1cb96`** (33 files). Obtained
  three ways that agree: staging tree, a copy of live plus the three files, and the real vodepth_digest on that copy.

## 3. Staged verification

Suite (17 files, one per process; test_harness's MPS test deselected; max RSS 0.56 GB):

| file | result |
|---|---|
| alloc 27, calib 12, e017_contract 2, headfit 22, heal 124, heal_x 20, heal_x_review_a 4, prune 42, scalefit 37, teacherdist 26, widthprune 63 | all passed |
| harness | 110 passed, 1 deselected (MPS) |
| cohort | 30 passed, 1 failed |
| memprofile | 64 passed, 2 failed, 1 skipped |
| teacher_eval | 47 passed, 1 failed |
| tying | 74 passed, 1 failed |
| vod_prereg | 16 passed, 55 failed |

**Real failures: none found.** The five failing files have the same failing test names as the A27 staged run, and the
causes are staging-only: missing repo/campaign files (REASONED_IDEAS.md, VOD-PREREG.md, depthModelMax/), no
`depthModelMax` under the staging root, empty git_head. None of the five imports heal.

- `test_integrate_scripts.py` against staged heal: 4 passed (heal_reread.py rebuilds and re-reads a tiny heal run
  bit-identically; rows_eq.py behaviour).
- Dry parse (staged `build_parser` + `check_x_args` on the real records, cwd = live root): E030 at 4e-6 no cap
  (recommended), 2e-5 no cap, 4e-6 cap 1, and the TB0 variant all pass. HYB221: ROW sha 13b3f2688ee5, F 18,542,080,
  P 80,896, r 116, trainable 27,926,016. TB0: r 0, 27,977,216.

## 4. Live merge sequence (zsh), no MPS job running

```sh
source /Users/Shared/Code/Globals/globalEnv/bin/activate
cd /Users/Shared/Code/Projects/VisualOdometry
R=$PWD; PY=/Users/Shared/Code/Globals/globalEnv/bin/python
S=/private/tmp/claude-502/s/825626827942/scratchpad/vodstage6/research_reset/vodepth
L=research_reset/vodepth
M=DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl
C=DepthModelMax_Research/campaigns/v5_macos_20261216
X=$C/experiments; EV=$C/events.jsonl
OLD=$X/VOD-A26merge_logs; G=$X/VOD-A30merge_logs
F="heal.py tests/test_heal_x.py tests/test_heal_x_review_a.py"
vodbg() { local log=$1; shift; nohup /bin/zsh -c "cd $R && $* > $log 2>&1; echo rc=\$? >> $log" > /dev/null 2>&1 & }
ident() { PYTHONDONTWRITEBYTECODE=1 python -B -c "from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()['combined'])"; }
foot() { python -B -c "from research_reset.vodepth import assets as A; t=A.footprint(cap=None,min_free=None); print(f'{t/1e9:.3f} GB, headroom {(25e9-t)/1e9:.3f} GB')" 2>/dev/null; }

# M0. Preconditions (all must hold)
ps aux | grep -E "research_reset\.|pytest" | grep -v grep     # prints nothing
ident                                                          # a1671169...
shasum -a 256 $L/heal.py $S/heal.py $S/tests/test_heal_x.py $S/tests/test_heal_x_review_a.py   # = section 1
ls $L/tests/test_heal_x*.py                                    # must not exist
foot                                                           # >= 2.0 GB headroom (merge checks + E030)

# M1. Exactly the three files
mkdir -p $G
for f in ${=F}; do cp $S/$f $L/$f; done
for f in ${=F}; do shasum -a 256 $L/$f; done

# M2. Identity
ID=$(ident); echo $ID      # 3f8dde86d7885a495715a9fe37cea3c4287b37b95be80ce782318918f1a1cb96, else STOP

# M3. Live suite: CPU, one file per process, about 8 min
for f in alloc calib cohort e017_contract harness headfit heal heal_x heal_x_review_a memprofile prune scalefit teacher_eval teacherdist tying vod_prereg widthprune; do
  echo "$f: $(OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider $L/tests/test_$f.py | tail -1)"
done 2>&1 | tee $G/live_tests.log
#   Expected 782 tests: the 758 of the A26/A27 live run (757 + the heal timing flake) plus 24 new. Estimated, not run:
#   memprofile may show 66 + 1 skipped. Only the known heal timing flake is acceptable; rerun it alone.

# M4. Snapshot (AGENTS.md section 10)
T=$(date +%Y%m%dT%H%M)
tar --exclude __pycache__ -czf $X/VOD-code_snapshots/vodepth_$T.tgz -C research_reset vodepth
(cd $X/VOD-code_snapshots && shasum -a 256 vodepth_$T.tgz >> SHA256SUMS && tail -1 SHA256SUMS)
# rollback: restore research_reset/vodepth from vodepth_20261225T1539.tgz (a1671169) and remove the two new tests

# M5. Bit-identity checks, MPS, one at a time (wait for rc=0 before the next)
# C1: one E023 row (W-ridge)
vodbg $G/c1_wridge.log $PY -m research_reset.vodepth.harness eval --manifest $M --plan $X/VOD-E018_wridge_plan --exp-id VOD-A30merge --name wridge_reread --no-controls --max-minutes 60
python $OLD/rows_eq.py --json $G/c1_wridge.json $X/VOD-A30merge_wridge_reread/vitl-W2401+ridge_dev $X/VOD-E023_wridge_eval/vitl-W2401+ridge_dev
#   ALL IDENTICAL
# C2: b1@u0 rebuilt by the NEW heal.py (needs b1's input_stats.pt and u0000.pt; both present today). No adjustment to
#     the script; its recorded "purpose" string still says Amendment 26 (cosmetic).
vodbg $G/c2_b1u0.log $PY $OLD/heal_reread.py --exp $X/VOD-E022_b1_heal_tied_heads --update 0 --out $X/VOD-A30merge_b1u0_reread --controls off --device mps
python $OLD/rows_eq.py --json $G/c2_b1u0.json $X/VOD-A30merge_b1u0_reread/VOD-E022_b1_heal_tied_heads@u0000_dev $X/VOD-E022_b1_heal_tied_heads/harness_reads/VOD-E022_b1_heal_tied_heads@u0000_dev
#   ALL IDENTICAL (student_sha256 6a6e5760...). Any difference in C1 or C2: STOP, no E030.

# M6. Record
SS=$(shasum -a 256 $X/VOD-code_snapshots/vodepth_$T.tgz | cut -d' ' -f1)
python -c "import json,datetime; open('$EV','a').write(json.dumps({'t':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'kind':'code_merge','what':'heal.py layout X (HYB221 / TB0 students, VOD-E030) + two new test files','reviews':'a30/build.md, review_a.md, review_b.md, a30_merge_manifest.md','code_identity':'$ID','previous':'a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f','snapshot':'VOD-code_snapshots/vodepth_$T.tgz','snapshot_sha256':'$SS','bit_identity':{'E023_wridge':'$G/c1_wridge.json','b1_u0':'$G/c2_b1u0.json'},'tests':'$G/live_tests.log'})+'\n')"
```

## 5. VOD-E030 run and guards (after the amendment is registered)

```sh
E=$X/VOD-E030_hyb221_heal_heads; LOG=$X/VOD-E030_logs; mkdir -p $LOG
HYBREF=$X/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev
SPEC="tied:$X/VOD-E018_wridge_plan:ps:mlp=$X/VOD-E024_composed_cap/composed.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0"
ident; foot      # 3f8dde86...; >= 1.8 GB headroom. Close other heavy apps: materialize needs >= 14 GB available
python -c "import json,datetime; open('$EV','a').write(json.dumps({'t':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'kind':'experiment_start','id':'VOD-E030','code_identity':'$ID','prereg':'Amendment 31'})+'\n')"
# one command, detached; --student-ref must be the path exactly as written
vodbg $LOG/heal.log $PY -m research_reset.vodepth.heal run --exp-dir $E --manifest $M --trunk-source moge-vitl --layout X --student-spec "$SPEC" --student-ref "$HYBREF" --match-trainable 27965440 --objective heads --lr 4e-6 --warmup 50 --accum 4 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads --seed 0 --device mps
#   monitor: tail -n 3 $E/stdout.txt $LOG/heal.log
#   rc=3 is a stop or not_admitted (read summary.json). After a resource stop: same command + --resume.
```
TB0 variant (not part of E030): `--exp-dir $X/VOD-E030b_tb0_heal_heads`, spec
`tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0`,
ref `$X/VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e+wb0_dev`, `--adapter-rank 0` instead of `--match-trainable`.

Guards, recorded in events.jsonl before any statistic is read:

```sh
# G30a: u0 read of the HYB student = E024 HYB221 row in every scored column. heal enforces this itself as G-B (and G-A on
# the backbone sha) before update 1; this is the independent record.
python $OLD/rows_eq.py --ignore-model --json $LOG/g30a.json $E/harness_reads/VOD-E030_hyb221_heal_heads@u0000_dev $HYBREF
cat $E/admission.json
# G30b: controls equal E027's (Amendment 24 gate)
python $X/VOD-E022_logs/ctrl_eq.py $X/VOD-E027_b1c_heal_tied_heads_wm1/harness_reads $E/harness_reads | tee $LOG/g30b_ctrl_eq.json
# G30c: weights rule recorded (terms, weights, rule, sha256; no mask_weight_max under the recommended command)
python -c "import json,hashlib; p='$E/weights.json'; d=json.load(open(p)); print(json.dumps({'sha256':hashlib.sha256(open(p,'rb').read()).hexdigest(),**{k:d.get(k) for k in ('mode','weights','terms_u0','ratio','applied','rule','mask_weight_max')}},indent=1))" | tee $LOG/g30c.json
```
Suggested consequences (to register): G30a fail = no training (built in). G30b fail = cross-identity comparisons
descriptive; the within-run u250 - u0 pair stands. G30c is a record, with no pass threshold.

## 6. Analyses (after rc=0; CPU)

```sh
N=VOD-E030_hyb221_heal_heads
an() { # name, other run dir, other label base
  python -m research_reset.vodepth.harness analyze --rows $E/harness_reads,$2/harness_reads --controls $E/harness_reads --allow-mixed-code --h17 $N@u0250,$3@u0250 --h17-early u0000 --h17-zero u0100 --exp-id VOD-E030 --name $1 --e003 $X/VOD-E003_teacher_baselines 2>&1 | tee $LOG/$1.log; }
# A1: E030 vs HYB221 frozen (u250 - u0, within run; u0 = HYB221 by G30a) and vs E031 (b1 at the same lr and weight rule)
an analysis   $X/VOD-E031_b1_heal_tied_heads_lr4e6 VOD-E031_b1_heal_tied_heads_lr4e6
# A2, A3: descriptive
an vs_b1      $X/VOD-E022_b1_heal_tied_heads       VOD-E022_b1_heal_tied_heads
an vs_e027    $X/VOD-E027_b1c_heal_tied_heads_wm1  VOD-E027_b1c_heal_tied_heads_wm1
# A4: GT-free teacher distances
python -m research_reset.vodepth.teacherdist analyze --rows $E/harness_reads --controls $E/harness_reads --pairs $N@u0250,@u0000 $N@u0100,@u0000 --exp-id VOD-E030 --name teacherdist 2>&1 | tee $LOG/teacherdist.log
```
- Protocol: dev_select 104 frames, 26 groups, common mask, 1200 tokens, unknown intrinsics for U, raw AbsRel,
  family-mean paired log ratio, 10,000 group bootstrap draws, one-sided 95 %; lp = 100 ln ratio.
- The harness output labels these "VOD-E017 hypotheses" and, with mixed code, "not registered"; the E030 amendment
  defines the hypotheses. Suggested primary: E030@u250 - E030@u0 in U (supported iff UB < 0).
- Report per-family U beside K and Kc (the E031 Argoverse2 pattern) and state HYB221's selection disclosure
  (Amendment 27). No parity claim from dev_select. Re-count export parameters against the 248,176,158 cap
  (Amendment 29) with `heal export --exp-dir $E --update 250`; headfit cannot load an X run.
- Afterwards: ledger, then delete latest.pt. Keep base_u0.pt and the milestones (needed to rebuild the export).

## 7. Resources

| step | time | memory | disk | basis |
|---|---|---|---|---|
| live suite (M3) | about 8 min | <= 0.6 GB RSS | 0 | estimate from the staged run (measured there) |
| C1 | about 1.5 min | RSS about 3 GB | 80 MB | estimate (E023 measured 81 s) |
| C2 | 5-6 min | RSS <= 5 GB, driver <= 8 GB | 80 MB | estimate |
| materialize child | minutes | <= 9.5 GB RSS | base 0.62 GB | estimate (E024 eval measured 9.52 GB) |
| E030 training + 3 reads | 1.0-1.5 h | driver 8-9 GB, footprint 10-11.5 GB | about 0.7 GB checkpoints + about 0.4 GB dumps | estimate (b1 / b1c measured 4,903 / 3,408 s) |
| analyses | < 2 min total | < 1 GB | < 20 MB | estimate (E031 analyze measured 15 s, 0.73 GB) |

Disk: footprint measured now 21.765 GB of the 25 GB cap (3.23 GB headroom). Projected after merge checks and E030:
about 23.7 GB (estimate). TB0 as well would add about 1.7 GB and needs a cleanup first. Machine: 32 GiB.

## 8. Decisions for the lead

1. **E030 lr:** 4e-6 single lr (Amendment 30, recommended here) or build per-group lr first (tie factors 4e-6, fresh
   adapters 2e-5; new code and review). With one lr the zero-B adapters also move at 4e-6, so E030 may under-use them.
2. **Mask weight:** default rule (recommended). HYB221's own u0 terms set the weights; whether the mask weight again
   reaches 100 as in b1 is not measured.
3. **Comparator:** E031 is the matched-lr arm; b1 and E027 differ in lr (and E027 in the cap), so they are descriptive.
4. **Register Amendment 31** with primary, guards G30a-c, and the Use conditions before any run.
5. **M3 and C2:** run the full live suite and C2 (C2 is the only live check of the changed heal.py on real weights).
6. **Open review items (not fixed):** GPU use needs a GPU reference row and base (G-B and G-A are pinned to the Mac
   sha256); headfit refuses layout X only after loading the teacher; `heal closure` does not call x_check_meta; a killed
   materialize can leave base_u0.pt.part (about 0.62 GB).
7. **Risk now lower than design_final states:** E028 and the 2026-12-25 export check both rebuilt HYB221 to
   13b3f268... on MPS. heal's own materialize path has still not run on real weights; G-A checks it.
8. Commit or otherwise preserve the merged source: research_reset/vodepth is largely untracked in git.
