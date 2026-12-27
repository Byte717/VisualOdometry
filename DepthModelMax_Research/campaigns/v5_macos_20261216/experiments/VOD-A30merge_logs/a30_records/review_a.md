# VOD-E030 layout X: review A (correctness and bit-identity)

Scope: staging heal.py (builder c09d50ed…) vs orig/live heal.py (c24f9aca…), plus the new test_heal_x.py. The only
differences between the staging tree and live research_reset are heal.py and the new tests. The review was CPU only
with OMP_NUM_THREADS=2 and one test process at a time. No weights were loaded. The real-data checks were read-only.

## Hashes

| file | sha256 |
|---|---|
| orig / live heal.py | c24f9aca155eadfb5b6906e97b7bb93d1080c9cdcda2ed7f9d62d6aab7cb94f9 |
| builder staging heal.py (reviewed) | c09d50ed95e5255b7e86245a03e5a4f15daf7262ecc5fc21454f79ed5244bda9 |
| **final staging heal.py (after review A fixes)** | **bb5212d9f02c1dbcd21d5fd55d907bb594e990b054aef21f4e2ef0b8266b98f6** |
| test_heal_x.py (builder, unchanged) | 17e073048681219f25958443b095e25ec6784479c3fef1bb3459cd376170d85f |
| **test_heal_x_review_a.py (new, 4 tests)** | **7298208352d205bb3e020b62cd522d099cde3e34577b0cf1202fb9c74953cc67** |

- Fix diff (builder → final): a30/ra_work/review_a_fix.diff (70 lines).
- Suite logs: a30/ra_work/suites/.

## Fixes (staging heal.py; regression tests in tests/test_heal_x_review_a.py)

**A30-RA-1 (latent; no effect on HYB221 or TB0): adapter sites outside the design rule.**
- **Defect:** x_counts added adapter sites for any rank-map 'untie' fc1/fc2, including NON-composed pairs.
  - Those matrices are the teacher's own (I3-aligned) matrices and carry no closed-form error.
  - design_final §4 puts adapters only on "the refitted or pruned matrices". Untied attention is frozen for the same
    reason.
- **Fix:** sites now come only from composed entries (r1 / fc2 'untie') plus the spliced blocks. The docstrings were
  updated to match.
- **HYB221 and TB0 unchanged:** HYB221 keeps P 80,896 with the same 22 sites. TB0 keeps P 3,072. The recorded-spec
  test still passes.
- **Test:** test_a30_ra_x_counts_puts_adapters_only_on_refitted_or_pruned_mlp_matrices. It fails on the builder
  version (2 extra sites) and passes after the fix.

**A30-RA-2 (records): summary.json of an X run.**
- **Defect:**
  - `rank` was '64', the fixed and unused `--rank` (X_FIXED). The tie ranks come from the spec; the rank trained on
    top is the adapter rank.
  - The harness-read note said "LoRA merged", but export_x keeps the tie factors unmerged.
- **Fix:** for X only, `rank` = None, `rank_argument` = '64', `adapter_rank` = r, and the note now names export_x.
  When x_info is None the summary is unchanged.
- **Tests:**
  - test_a30_ra_summary_and_export_records_of_a_layout_x_run fails on the builder version
    (`'64' is None`).
  - test_a30_ra_other_layouts_summary_keeps_its_rank_and_note: F9 keeps rank, the note, and no new keys.

**A30-RA-3 (records): the `heal export` record had no code identity.**
- **Defect:** AGENTS.md §10 requires the code digest with every run.
- **Fix:** the record now includes `code` (harness.code_identity(), the value every harness row records), `checks`
  (the G-A′ / G-S checks of the assembly) and `device`.
- **Test:** covered by the same X record test.

**Coverage added, no defect found:** test_a30_ra_materialize_child_runs_the_heal_module_in_a_child_process.
- test_heal_x replaces materialize_child with an in-process call, so the real subprocess plumbing was untested.
- The new test runs the real child with `--help`, which returns 0 and appends a header line and the help text.
- It also runs the child with missing options, which returns 2 and writes nothing.

## Suites after the fixes

All runs were CPU, one at a time, under /usr/bin/time -l. Max RSS is about 0.52 GB.

| suite | result | max RSS |
|---|---|---|
| test_heal_x_review_a | 4 passed (15 s) | 512 MB |
| test_heal_x | 15 passed (52 s) | 520 MB |
| test_heal | 124 passed (116 s) | 522 MB |
| test_headfit | 22 passed (51 s) | 519 MB |
| test_scalefit | 37 passed (106 s) | 507 MB |
| test_e017_contract | 2 passed (19 s) | 505 MB |

On the builder version, the new file gives 2 failed and 2 passed: the RA-1 and RA-2 tests fail as intended.

## Verified (no defect)

**HYB221 accounting**, re-derived independently from the real E024 composed.json (read-only):
- Tie LoRA: 18,272,256 = 220,907,008 − 202,634,752 frozen/vector parts. This equals tying.spec_lora_params and E024's
  compressed_backbone of 220,907,008.
- F = 18,542,080. P = 80,896: fc2 53,248 + fc1 24,576 + block 0 3,072, over 22 sites.
- r = 116 gives 27,926,016 trainable, against b1's recorded 27,965,440. r = 117 would give 28,006,912.
- Unique parameters 230,290,944.
- The design's "36 tied apps" should read 18, which the builder already noted.

**Build path = scalefit's:**
- materialize builds through SF.resolve_subject / SF.build_subject (build_hyb / build_spliced).
- G-A requires the built backbone sha to equal the ROW's.
- The live E028 run built HYB221 with the same function on MPS: sha 13b3f2688ee5…, equal to the E024 ROW.

**u0 student = harness HYB row:**
- Tested on the tiny world: the u0 read equals the eval HYB row in every scored column.
- At run time, G-B refuses (exit 3) before update 1 otherwise.
- Heal's read path reproduced an eval row bit-for-bit on MPS when the shas match: b2@u0 and a2@u0 equal the E018
  W-ridge row, 312/312 rows identical.

**Other checks:**
- **Trainable set:** b1's rule plus adapters; counts are asserted at build. TB0 at rank 0.
- **Adapter init and forward:** A comes from a float64 CPU generator by site order, B = 0, so the student is inert at
  u0 and dL/dA = 0. export_x skips the fold while B = 0.
- **LN fix:** apply_ln_fix covers block 0, because `adapted` includes the spliced block.
- **Determinism:** resume 2 + 1 == 3 is bit-exact, and the checkpoint meta pins the order of the trainable names.
- **Default layouts:** behaviour unchanged. Config hash pins hold, and the builder's default-run diffs touch only
  volatile fields (time, memory, sha, pid, code identity, env paths).

## Not fixed (reported; ranked)

1. **GPU path (important for any GPU-readiness claim, not for the Mac E030).**
   - The base and G-B are pinned to the Mac ROW sha. On a GPU, G-B bit-identity to the Mac ROW would fail.
   - A GPU read_backbone ROW is refused as a student_ref mismatch.
   - A GPU ROW protocol and re-recording of the base are needed. G-S at 1e-5 across devices is untested.
2. **headfit.build_heal loads the teacher before refusing X.** headfit's `heal:<exp>` subject does not know layout X;
   it refuses with "unknown variant 'X'", but only after load_moge_base. headfit is out of scope, so E030 head re-fits
   must use `heal export`.
3. **cmd_closure does not call x_check_meta.** load_checkpoint still checks names and shapes, and the base is pinned by
   G-A′. E030 runs with --no-probe-reads.
4. **A SIGTERM to the parent kills the materialize child, which can leave base_u0.pt.part (~0.62 GB).** It is
   overwritten by the next materialize, and it counts toward scratch until then.
5. **Ledger row can go missing.** If the parent dies after the child succeeded but before it writes the
   checkpoints.csv base_u0 row, that ledger row is missing when the cache is reused.
6. **materialize_child runs with cwd=REPO but passes relative paths unchanged.** This only matters if the parent's cwd
   is not REPO; the E030 command runs from the repo root.
7. **x_other_mps_jobs false positive.** Any other process with '-m research_reset.' in its command line blocks
   materialize. This is a safe, visible stop.
8. **x_check_meta on resume loads latest.pt a second time.** The memory cost is transient.
9. **AdapterLinear modules stay in training mode inside an eval-mode trunk.** No functional effect (no dropout).
