# X41 same-size comparator table: rules (written before any run)

Engineer Y6, 2026-12-28, for the NEXTGEN lead. **Description only: every set is exposed [E].** Nothing here passes or kills anything, and no number may be read as generalization.

## 1. Question
Where does MoGe-2 ViT-B (the NEXTGEN student's starting point) stand on the X22 protocol against
- every public same-size model: MoGe-2 ViT-S, UniK3D ViT-S/B, UniDepthV2 ViT-S/B,
- the new large ones: DA3METRIC-L (needs the camera: K only), MoGe-3 ViT-L,
- the stored large models: MoGe-2 ViT-L, MetricAnything PointMap, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L (X22 records), Depth Pro 2 H (X36 records),
- and the tuned trivial reference **MoGe-2 L + .0407 ln** (`const`)?

## 2. Protocol (X22)
- **Photos:** the six public sets of X22, list `$VO/code/x22/list.json` (sha256 eeb3ded0…, = repo `research_autonomy/code/x22/list.json`). NYUv2 654, KITTI 652, ETH3D 373 (locked scenes excluded by the list), iBims-1 100, DDAD 1,000, HAMMER 775 = 3,554 photos.
- **Frame W only** (the whole stored photo, primary in X22). The cut frame L is not run (budget).
- **Cameras:** U (none) and K (the benchmark's), plus X (focal × 1.10, every 20th photo) as X22's positive control. DA3METRIC-L: K and X only.
- **Level top:** MoGe-like models at the top of their token range, Uni models at resolution level 9, DA3 at its 504-px input. fp32 as `models.py` runs them (DA3: its makers' bf16 autocast).
- **DIODE: not run.** Decided now, not after seeing numbers: the stored references have DIODE top-level records for only every 20th photo (X25), so a DIODE column could not be paired with them, and it would add 22% GPU time.
- **Runner:** `research_autonomy/code/nextgen/evaluate.py` at commit 191fba2f (file sha256 a035dfa4…), deployed with `models.py` of 1179957f (4885e86e…), `depth_guard.py` (11f2a0db…), `x22/run.py` (67875b81…), `x25/run.py` (41850b8e…), `x16/cutouts.py` (bb9e2bd2…) to `$VO/code/ra_y6`; `prep_mogeeval.py` comes from `$VO/code/ra` (79852c75…, = repo). Command per model: `python nextgen/evaluate.py <model> bench:$VO/code/x22/list.json $VO/results/x41 --frames=W --cams=U,K,X --level=top` (DA3: `--cams=K,X`; MoGe-3: its sub-list and folder, §5). Records = X22's fields plus rel, d1, al, rel_c, d1_c, cov, bf1. Resumable. Weights are sha256-checked at load by `models.py`.
- **Stored models are never rerun.** Their records (`research_autonomy/results/x22/records.jsonl.gz`, `x36/records.jsonl.gz`) hold the size error e only, so **AbsRel and δ1 are not available for them, nor for `const`**; those cells say "not measured".

## 3. Parity check (is the protocol identical?)
Before the table: MoGe-2 L (`moge2`) and UniK3D-L (`unik3d`, where the camera enters the network) through the X41 runner on 20 photos, frame W, cameras U and K, against the stored X22 records of the same photos and cameras.
- Photos: the named sub-list `experiments/X41_comparators/code/parity_list.json` (sha256 8ba07726…): list indices 0, 20, 40, … of each set: NYUv2 4, KITTI 4, ETH3D 3, iBims-1 2, DDAD 4, HAMMER 3. Own output folder `$VO/results/x41_parity` (never mixed with the table's records).
- **Holds, per model, if** all 40 values exist, n_truth is identical on all 40 (same photo, same truth), |Δn| ≤ .001·n_truth on all 40, **median |Δe| ≤ .001 and max |Δe| ≤ .005** (X22 ran on an RTX A6000, this runs on RTX 4060s). If either model fails: stop, report, no table.
- Limit: both stored models go through x22's `Model` (`build()`: names in x22's SHA, on CUDA); the new models go through `wrap()`, which is the same class built without x22's weight/code-home checks (`models.py` checks the pinned sha256 instead). The parity check therefore tests the photos, truth, mask, cameras and score, not `wrap()` itself.

## 4. Marks and counting
- e = median ln(pred/true) over X22's mask (raw metres); size error = |e|. AbsRel raw. δ1 = share with max(p/t, t/p) < 1.25. Aligned AbsRel and boundary F1 are recorded, diagnostic only.
- Counting: `research_autonomy/code/nextgen/judge.py` (sha256 3030acf2…, = 191fba2f): photos equal within a place, places equal within a set, sets equal; 95% intervals from 10,000 redraws of whole places within each set, seed 20261223, e28's set streams. A map covering < 99% of the measured points is lost (X22) and has no value.
- **Absolute table** (U and K; e, AbsRel, δ1): per model, per set and the six-set mean with its interval, with judge.py's `Table`, `means` and e28's `mean` (the same draws), on the photos where the model has a value; lost maps and missing photos are counted per set and reported.
- **Pairwise:** each model over `moge2_vitb` (judge.py `mark`, cand = model, ref = moge2_vitb) for e, AbsRel, δ1, U and K, with by-set values; and each model over `const` for e. judge.py pairs only photos where both have values and leaves out sets with < 99% of them (reported).
- **MoGe-3 (subset, §5):** all records are first cut to MoGe-3's photos, then `Table` is built (otherwise `mark` would drop every set at k > 1). Its absolute row is shown only next to every other model's row on the same photos; its pairwise marks use only those photos.
- **"Best same-size model"** (among moge2_vits, moge2_vitb, unik3d_s, unik3d_b, unidepth_v2_s, unidepth_v2_b; per camera and mark): the best six-set mean. It is called **clearly best** only if its gain interval over every other same-size model lies wholly on its side; otherwise "best on the point estimate, not separated from <names>".
- Positive control (description): median e_X − e_K per model. DA3 must give ln 1.1 = .0953 within .002 **on every X photo** (its metres are proportional to the given focal), which shows that K reaches the model; if not, its K numbers are marked unverified.
- Parameter counts: measured (`EXTRA_MODELS.md`; MoGe-2 S/B and the stored models counted from their weights where needed).

## 5. Compute
- Idle lab desktops (RTX 4060 8 GB; owner's approval, RULES.md §4), outside Slurm: one job per desktop, only with 0 users logged in and an idle GPU (checked before each model; a queue stops if a user is logged in), `nice -n 10`, host and GPU name logged, inputs from `/common/users/$USER` (NFS), each job's SSH session kept open for its whole run (keep-alive). At most 3 desktops at once. **Cap 4 GPU-hours** (sum of job wall times, loading included). Timings are reported as RTX 4060 numbers only.
- Order: parity, then the six same-size models and DA3 (at most 3 desktops at once), and MoGe-3's timing run; MoGe-3's table run starts only when every other job has ended, so the rest of the cap is known.
- **MoGe-3 subset rule** (it is ~8× slower than an S/B model):
  - Timing run: MoGe-3 on `parity_list.json` (all six sets, 20 photos, cameras U and K), own folder `$VO/results/x41_moge3_timing` (timing only, not in the table). t = its run time after loading (evaluate.py's `DONE … s`, warm-up included) / 20.
  - k = the smallest of 1, 2, 4, 5, 10, 20 with 1.3 · t · Σ_s ceil(n_s/k) + 5 min (loading) ≤ the rest of the cap − 15 min. The factor 1.3 covers the L cut that x25's reader makes for every photo and a photo mix heavier than the 20 timed ones (mean 1.31 vs 1.21 MP stored).
  - Sub-list `experiments/X41_comparators/code/moge3_list.json` = `{s: v[::k]}` of the X22 list (sha256 recorded before the run), own folder `$VO/results/x41_moge3`, cameras U, K, X (X falls on the sub-list's every-20th photos, i.e. every 20k-th of X22's list).
  - It runs under `timeout` = the rest of the cap − 10 min. **If it is cut off,** evaluate.py has run the sub-list's every-20th photos of all six sets first; MoGe-3 is then reported only on those photos (complete in all six sets) and the cut-off is stated; photos done beyond them are not used (they are only the first sets of the list).
- Desktop queue: `experiments/X41_comparators/code/queue.sh` (checks users and GPU before each model, logs host, GPU and code hashes). Tables: `experiments/X41_comparators/code/x41_table.py`. Parameter counts: `experiments/X41_comparators/code/params.py` (CPU).
- Outputs: `research_autonomy/results/x41/records.jsonl.gz` (the table's records, MoGe-3's included), `parity_records.jsonl.gz`, `moge3_timing.jsonl.gz`, `SHA256.txt` (all scrubbed of the login name), `RESULT.md` here.

## 6. Review and freeze
One fresh reviewer (the default; the lead asked for none beyond it) read this file against the code before any run. Its three must-fix items are applied above: named sub-lists with their own folders for parity and MoGe-3 (§3, §5), records cut to MoGe-3's photos before `Table` (§4), and a time projection with margin plus a stated cut-off rule (§5). Its suggestions taken: n_truth and n in the parity check, the `wrap()` limit stated, DA3's control on every photo, lost maps reported. The file is then frozen: its sha256 is written to `RULES.sha256` and not changed afterwards; any later change goes into `RESULT.md` as a deviation.

## 7. Lead amendment (2026-12-28 20:47 EST, written before MoGe-3 runs)
Sections 1–6 above are unchanged and stay frozen as sha256 47d3d22b… (the `RULES.sha256` of before this amendment). The lead's instruction: *MoGe-3 is a main 'model of the day' comparator, so measure it fully. Cap raised by +3.5 GPU-h for MoGe-3 only (fp32, U and K, all photos), on a 4th idle desktop (same idle rules), as a recorded lead amendment in X41 RULES.md (written before it runs; the other models' cap and rules are unchanged). If MoGe-3 projects above +3.5 GPU-h after its first 300 photos, stop it and report the measured part as partial (not in the table). Continue otherwise as planned.*
- **Replaces** §5's MoGe-3 timing run and subset rule. The timing run queued on desktop `cpp` is cancelled before it starts (the queue is stopped after `moge2_vitb`, and `moge2_vits` is run by a new queue on the same desktop). §4's cut to MoGe-3's photos is not needed: MoGe-3 is judged on all 3,554 photos like every other model.
- **Run:** `moge3` (MoGe-3 ViT-L with its sparse 3D refiner, 3 refinement steps, fp32: `models.py` MoGeLike, `use_fp16=False`), all 3,554 photos of the X22 list, frame W, **cameras U and K** (no X control for MoGe-3), level top, folder `$VO/results/x41_moge3`, by `experiments/X41_comparators/code/moge3_job.sh`. Checked before the run: MoGe-3's `forward()` takes no camera (the field of view enters only in `infer()`'s post-processing), so evaluate.py's one network pass per photo for both cameras is valid for it.
- **Where:** a 4th idle desktop, same idle rules (0 users logged in, idle GPU, `nice -n 10`, host and GPU logged, SSH session kept open). Up to 4 desktops at once while it runs.
- **Budget:** +3.5 GPU-h = 12,600 s wall time of this job, loading included, for MoGe-3 only (hard `timeout`). The 4 GPU-h of §5 stays for everything else.
- **300-photo stop rule** (automated in `moge3_job.sh`): a watcher logs (time, photos done) every 10 s. evaluate.py runs the every-20th photos of each set first (179 photos, a stratified 1/20 sample of all six sets). When 300 photos are done: r = (t(179) − t(1)) / 178 s per photo, **projected total = elapsed(300) + 1.05 · r · 3,254 s** (1.05: the other 121 of the first 300 are light NYUv2 photos). If the projection exceeds 12,600 s, the run is stopped at once. If it is stopped, or the hard timeout hits, or it fails, its records are reported as **partial, not in the table**.

## 8. Lead amendment 2 (2026-12-28 22:44 EST, written before any action on MoGe-3)
Sections 1–7 are unchanged (sha256 27f88492… with section 7, committed in 2ef5adf5). The lead's ruling: *an infrastructure interruption (login/session drop) is not a model failure.* **A run interrupted by infrastructure may be resumed once from its own records (evaluate.py resume); its GPU time counts toward the same +3.5 GPU-h cap; a run failing for any other reason stays partial.**
- **Login check:** after the owner runs `ilab login`, checked with the harmless `ilab run assembly true`, at most once every 10 minutes, giving up after 6 hours.
- **If MoGe-3's records are complete** (3,554 photos with both cameras, the log's `== moge3 exit 0`), they are added as run.
- **If not, and the log shows an infrastructure interruption** (the job and its log stop without an error from evaluate.py or the model), the run is resumed **once**:
  - on an idle desktop under the same rules (0 users, idle GPU, `nice -n 10`, host and GPU logged, SSH session kept open);
  - with the same command, list, folder and cameras;
  - by `code/moge3_resume.sh`, which refuses a second resume (marker file) and runs under a `timeout` of 12,600 s minus the first segment's wall time (taken from its last `WATCH` line, rounded up by 60 s for the gap after it).
  - The 300-photo decision of section 7 stands; it is not taken again.
- **If the log shows any other failure** (a traceback, out of memory, the projection stop or the hard timeout), the run stays partial and is not in the table.
- **Records:** MoGe-3's records go to `results/x41/records_moge3.jsonl.gz`, beside the committed `records.jsonl.gz`, which is left as committed. It is judged as in sections 4 and 7: all photos, U and K, against MoGe-2 L, `const` and each same-size model (e, AbsRel, δ1 where both have them).
