# X38a pre-registration review B (ML engineering and execution)

**Reviewer:** fresh agent, 2026-12-28. **Scope:** `RULES.md`, `RUN_ORDER.md`, `research_autonomy/code/nextgen/x38a/*` (read against `train_c1.py`, `train_scale.py`, `c1_audit.py`, `c1_score.py`, `nextgen/{targets,shards,label,prep_dev,acquire}.py`, `models.py`, `SMOKE_RESULT.md`). No file was edited. No cluster command was run.
**Tests (Mac, CPU):** `OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -m pytest -q research_autonomy/code/nextgen/x38a/` → **24 passed in 21 s**. All tests use toy data. No test runs real MoGe weights, so the hook, encoder signature, `output_projections` naming and strict EMA reload are first exercised on the GPU. Failures on that path are loud and cheap: base exits 3 on its first shard, and the fit fails in the 2.6 timing step.

## Verdict: **freeze after the listed changes** (F1–F6 are required; F7–F11 are recommended)

The core math matches RULES:
- c\* (median of L_T − L_B on V_T∩V_B), t = ln s_B + c\*, al;
- crop c\*: B on the crop against the full-photo map cut to the same box;
- the δ bias shift (d0 = t − ln S0);
- the Gaussian-weighted loss and lr schedule, which match `train_c1.py`;
- the EMA warm-up;
- two-hot labels and the softmax-mean readout;
- the student error e_B + c, and zoom follow dz_B + c(Z) − c(W);
- the slope weights, which match `c1_audit.within_family`;
- PASS/KILL/UNCLEAR, with the seed mean for the slope and seed-averaged |e| for the gains.

The budget plan (35 of 45 GPU-h) is credible. The problems are in input coverage, resume and accounting, where a step can quietly differ from its spec.

## Findings (ranked)

### F1 (high): the fp32 audit covers one family, not five
- **Where:** `ingest_c1.py:103-104` (key `c1_<family>_<hash>`, jobs sorted by key) → RULES §12.3 ("first 500 photos of shard 900000 … key order = hash order, so all five families").
- **Why it matters:** the sort orders keys by family name first. Train shard 900000 therefore holds the first 1,000 `c1_ARKitScenes_*` frames. If ARKitScenes has at least 500 train-site frames (likely), the audit is ARKitScenes-only, and every teacher trained on that family. Then the ACCEPT/FLAG gate does not measure what RULES says it measures.
- **Fix (either one):**
  - make keys `c1_<sha12>` (family is already in the json) or sort jobs by the hash part; or
  - draw the audit as a fixed stratified list of 100 per family, then run `label.py` on a mini-shard built from that list.
- **Test:** ingest 5 toy families of 300 frames each with `--per 1000`. Assert that the first 500 keys of shard 900000 span ≥ 4 families.

### F2 (high): dev output is keyed without the run list, so the amendment path re-reads old runs
- **Where:** `dev_score.py:110-113`. The tag is manifest names + sets hash + part. RUN_ORDER §3 "Exit 4" repeats 3.2 with the same `DEV_OUT=$X/dev_validity`.
- **Why it matters:** after the `_lr3` rerun, the dev job prints "exists: nothing to do" and exits 0. `validity` then re-reads the old a0–a2, fails again, and X38a is declared INVALID without the fixed recipe ever being scored. The same silent skip happens if 4.1 is rerun after D1 or a fit rerun changes `$RUNS`. Also, `R3()` in RUN_ORDER §0 ignores `$RUN_TAG`.
- **Fix:**
  - add sha256(sorted run dirs + each `final.pt` sha)[:8] to the tag; or
  - on "exists", compare the `.meta.json` runs with the requested runs and exit 2 if they differ.
  - Make `R3` append `${RUN_TAG}`.
- **Test:** score runs {a0}, then {a0_lr3}, into one dir. Assert that the second call scores (or exits ≠ 0), and that `load_dev` meta names the new run.

### F3 (high): ranked coverage ignores missing dev parts
- **Where:** `readout.py:201,248` (coverage = 1 − failed/rows present). `load_dev` globs whatever parts exist.
- **Why it matters:** if one of the 4 array parts times out, crashes or never runs, 25% of ranked photos disappear and coverage still reads 100%. The INVALID rule ("ranked coverage < 99% of manifest photos") is then not enforced. `power` has the same gap.
- **Fix:**
  - `load_dev` reads `part` and `manifests` from each `.meta.json`, asserts that all `i/n` parts are present with one manifest set, and loads the manifest;
  - coverage = scored rank photos / manifest rank photos;
  - `power` refuses an incomplete dev dir.
- **Test:** a fake dev dir with parts 0, 1 and 3 of 4 → verdict INVALID (or exit ≠ 0), and power exits ≠ 0.

### F4 (medium-high): the targets step can leave arms short; the B check is not enforced
- **Where:** `build_targets.py:198-206` (prints "DONE, N shards still waiting" and returns 0), `merge` at 106-130 (merges whatever parts exist), and the `b_check` gate (RULES §4: "the run stops"), which is only a manual reading.
- **Why it matters:**
  - Y1's web labelling is still running. A `targets 0 59` job started early exits 0, and the merge then silently trains arm c on fewer photos than N_web ≈ 57.8k.
  - "Success = exit code" (RULES §10) is violated for the B check.
- **Fix:**
  - exit 6 when `wait` is non-empty;
  - `merge` takes the expected shard ranges (web 0–58, C1 train and holdout from `c1_shards.json`) and exits 2 if a part is missing, or if any `b_check` group median is > .01;
  - write `complete: true` and the shard list into `summary.json`;
  - `train_tower` refuses targets without it.
- **Test:** targets with one teacher shard not done → exit ≠ 0. Merge with a missing part, or with b_check .02 → exit 2.

### F5 (medium): D1's training-speed input is biased low, and a rerun of `timing` keeps training
- **Where:** `train_tower.py:200,210,235`. `t0` is set before `monitor(0)` (~740 stop photos) and before DataLoader start-up, and `img_s` is cumulative. `limit` is VOLATILE, so a second `timing <arm>` resumes the step-60 state and trains toward step 2000 until the 30-minute kill.
- **Why it matters:**
  - With a 60-step window (~82 s at 70 views/s), the overhead plausibly understates speed by 10–20%. At the D1 thresholds (69.3 / 64 / 58.7 / 48 views/s) that can cut d-seeds needlessly, or trigger "stop and ask".
  - The template has no `-c`, so the CPU count available to 8 workers is unknown. A loader-bound rate would look like a GPU rate.
- **Fix:**
  - start the clock after `monitor(0)` and step 10, and log a steady-state rate over steps 20–60 plus the fraction of time spent waiting in `next(it)`;
  - print `nproc` and `$SLURM_CPUS_ON_NODE` in the sbatch header;
  - `timing` deletes its state dir first.
- **Test:** a toy fit with a slow monitor stub. Assert that the logged steady `img_s` excludes the monitor time. Run timing twice and assert that both stop at step 60.

### F6 (medium): nothing checks at readout that every run matches its spec
- **Where:** `x38a.sbatch:54` (`${DEV_MANIFEST:+--exclude …}`, so the exclusion check is skipped if the variable is unset in a new shell); `train_tower.excluded`, which passes trivially if the manifest's `sites` keys do not match `part`; `readout.verdict`, which never compares runs.
- **Why it matters:**
  - A rebuilt `targets.jsonl`, a code change, an unset manifest, or an accidental `key=value` can make one seed or arm differ without any error.
  - `targets_sha256` and `code_digest` are recorded but never compared.
- **Fix:**
  - `fit` fails if `DEV_MANIFEST` is unset;
  - `excluded()` asserts that the manifest's sites are non-empty and equal the gate+stop (part, scene) set in `c1_photos.jsonl`;
  - `verdict` asserts one `targets_sha256`, one `code_digest`, one tower weight hash, `step == 2000`, and config == DEFAULTS except `seed` (and `lr=3e-5` only under `_lr3`). Otherwise the mark is INVALID.
- **Test:** two fake run metas with different `targets_sha256` → INVALID. A manifest with mismatched site keys → exit 2.

### F7 (low-medium): c48 against c is confounded
- **Where:** RULES §5 and §9, `train_tower.py:133-138,189-196`.
- **Why it matters:** reg predicts the absolute ln S and starts at ViT-S scale + δ. cat48 predicts c directly and starts exactly at B (c = 0). The contrast mixes head type, target parameterisation and initialisation, so "probability head vs regression" overstates what it isolates.
- **Fix:** state the confound in §9, or bin cat48 over t − (ln S0 + δ). It stays reported-only.
- **Test:** none needed beyond the wording.

### F8 (low): the untrained-tower control is not reported
- **Where:** RULES §5 lists it. `dev_score` stores `ln_S0`, but `readout` never reports it.
- **Why it matters:** without its arm's δ, the stored value is not a meaningful correction.
- **Fix:** report c₀ = ln S0 + bias0(arm) − ln s_B, using bias0 from `final.pt`.
- **Test:** a fake dev row → the readout contains `S0_<arm>`.

### F9 (low): a fit rerun after DONE is not a no-op
- **Where:** `train_tower.main` (RUN_ORDER §7 says DONE runs are skipped).
- **Why it matters:** it reruns the monitor and rewrites `final.pt`. On resume, `config.json` loses `bias0`, `before_bias` and `after_bias`.
- **Fix:** exit 0 if `DONE.json` exists with the same cfg key, and keep `info` from state on resume.
- **Test:** call fit twice → the `final.pt` mtime is unchanged.

### F10 (low, GPU waste)
- **Where:** `base_run.py` (B ≈ 12 of the 35 GPU-h).
- **Why it matters:** B runs one view at a time, with JPEG decode and npz writes inline. Whole-photo B also duplicates Y1's `moge2_vitb` pass, ≈ 3.4 GPU-h, which is needed only for ln s_B and the class token.
- **Fix:** add a prefetch thread for decode and crop. A 1.2–1.5× gain would add 2–4 GPU-h of headroom.

### F11 (low): C1 phash is not comparable with Y4's
- **Where:** `ingest_c1.phash`.
- **Why it matters:** it calls `acquire.phash(ndarray)`, which needs a PIL image (and returns an int), so it always falls back. The fallback uses a different median rule (it excludes the DC term), so C1 phashes cannot be compared with Y4's.
- **Fix:** call `acquire.phash(Image.fromarray(rgb))` and format the result as 16 hex digits.

## Checked and fine
- **Device handling:** CUDA-only calls are guarded (`is_cuda`), and the GradScaler and autocast are disabled on CPU.
- **Data access:** `TarIndex` reopens files per PID, so it is safe in workers. `ShardWriter` uses `flock`, so a killed job leaves no stale lock.
- **Inputs and exclusions:**
  - labels are read from `$NG/labels/<t>_U`, and the `dtype` precision check uses label.py's done lines;
  - the a/b/d-C1 rows are identical, and c48 uses the same draws as c;
  - CARLA and PanoInfinigen are dropped at ingest;
  - stop and gate shards are offset by 50,000.
- **Budget:** the 45 GPU-h cap holds under the plan. In the 1.5× case, the D1 rule stops correctly.
