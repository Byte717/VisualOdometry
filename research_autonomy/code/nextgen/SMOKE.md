# X38 labeler: GPU smoke on ilab3 (one Slurm job, ~25 min, 1 GPU)

What it does: it packs 40 EgoWalk training photos (RGB only, `DATA_SUPPLY.md`: TRAIN-DL) into one test shard. Then, for each of 7 teachers, each in its own process, it runs `label.py`:
- U fp32;
- K fp32 with a **made-up 60° field of view** (`--smoke-fov 60`; refused on any photo whose source is not `smoke`);
- U bf16.

After each teacher it runs `shards.py check` (every label against the contract, plus counts, s/photo and peak memory from `done.jsonl`) and `shards.py parity` (bf16 against fp32).
- **The K labels of this smoke are not K labels:** the camera is invented. Never train on or report anything from `ng_smoke/labels/*_K`. Every done line there carries `smoke_fov: 60`.
- Everything lands in `/freespace/local/$USER/ng_smoke`, outside `$NG`. These are not acquisition photos.

Run the commands one at a time, from the repo root on the Mac. Each `ilab run` string is in single quotes, so `$USER` is expanded on iLab, never on the Mac.

## 0. Mac: tests (no GPU, ~5 s)
```sh
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider research_autonomy/code/nextgen/test_label.py research_autonomy/code/test_depth_guard.py
```
Expect `16 passed` and `11 passed`.

## 1. Deploy `models.py`, `depth_guard.py` and `nextgen/` to `$VO/code/ra`
Only these files are copied: the other files in `ra/` have frozen sha256 checks (for example x36 checks x22's `run.py`), and a whole-tree copy could break them.

1a. Before overwriting, compare the cluster's `models.py` with the one this change started from:
```sh
git show HEAD:research_autonomy/code/models.py | shasum -a 256
```
```sh
ilab run ilab3 'sha256sum /common/users/$USER/vo/code/ra/models.py; ls /common/users/$USER/vo/code/ra/nextgen 2>&1 | head -3'
```
The two sha256 values must be equal. If they differ, the cluster has its own edits: stop and merge them by hand.

1b. Pack, send and unpack. The old `models.py` is kept as `models.py.bak_x38`:
```sh
COPYFILE_DISABLE=1 tar -C research_autonomy/code --exclude=__pycache__ --exclude='*.pyc' --no-xattrs -czf "${TMPDIR:-/tmp}/ng_code.tgz" models.py depth_guard.py nextgen
```
```sh
ilab put "${TMPDIR:-/tmp}/ng_code.tgz" ng_code.tgz
```
```sh
ilab run ilab3 'set -e; R=/common/users/$USER/vo/code/ra; cp -p $R/models.py $R/models.py.bak_x38; tar -C $R -xzf ~/ng_code.tgz; cd $R; sha256sum models.py depth_guard.py nextgen/label.py nextgen/shards.py nextgen/make_test_shard.py'
```
```sh
shasum -a 256 research_autonomy/code/models.py research_autonomy/code/depth_guard.py research_autonomy/code/nextgen/{label,shards,make_test_shard}.py
```
The lists must match line for line. `label.py` writes the digest of `label.py` + `models.py` + `shards.py` into every done line.

## 2. Look at the photo tree once (seconds)
```sh
ilab run ilab3 'D=/freespace/local/$USER/datasets/egowalk/frames; find $D -type f | head -5; find $D -type f | sed "s/.*\.//" | sort | uniq -c'
```
- `make_test_shard.py` takes only 8-bit colour JPEG/PNG files and passes over grey or 16-bit ones (depth, masks).
- If RGB files are not separable that way, add `--glob '<pattern>'` in step 3, for example `--glob '*rgb*'`.
- If the tree is missing, use `/freespace/local/$USER/datasets/octosense/frames` in `F=` below.

## 3. Submit the smoke: one job, teachers one after another, one process per run
```sh
ilab run ilab3 'cd /common/users/$USER/vo/code/ra && sbatch -J ng_smoke -w ilab3 -t 01:30:00 --mem=32G gpu.sbatch bash -c "S=/freespace/local/\$USER/ng_smoke; F=/freespace/local/\$USER/datasets/egowalk/frames; [ -f \$S/images/shard-000000.tar ] || python nextgen/make_test_shard.py \$F \$S --n 40 || exit 2; mkdir -p \$S/bf16 && ln -sfn \$S/images \$S/bf16/images; for t in moge2 metricanything_pointmap foundationgeo unik3d unidepth_v2 moge2_vitb moge2_vits; do echo \"== \$t \$(date -Is)\"; python nextgen/label.py --teacher \$t --cam U --shards 0:1 --root \$S --device cuda; python nextgen/label.py --teacher \$t --cam K --shards 0:1 --root \$S --device cuda --smoke-fov 60; python nextgen/label.py --teacher \$t --cam U --shards 0:1 --root \$S/bf16 --device cuda --dtype bf16; python nextgen/shards.py check \$S/labels/\${t}_U \$S/labels/\${t}_K \$S/bf16/labels/\${t}_U; python nextgen/shards.py parity \$S/labels/\${t}_U \$S/bf16/labels/\${t}_U; done"'
```
- `sbatch` prints the job id.
- **Resubmitting the same command resumes it:** the shard is not rebuilt, and done label shards are skipped.
- The quoting was checked on the Mac with a mock `sbatch` that runs the job string the way `gpu.sbatch` does.
- `bf16` labels go to a second root (`ng_smoke/bf16`, whose `images` is a link). One label directory never mixes `--dtype` values; `label.py` refuses that.

## 4. Watch
```sh
ilab run ilab3 'squeue -u $USER -o "%.10i %.10j %.8T %.10M %R"'
```
```sh
ilab run ilab3 'tail -n 30 $(ls -t /common/users/$USER/vo/slurm/ng_smoke_*.log | head -1)'
```

## 5. Read the result
```sh
ilab run ilab3 'grep -E "^(HOST|==|CHECK|    |PARITY|STOP|EXIT|DONE)|Error|Traceback" $(ls -t /common/users/$USER/vo/slurm/ng_smoke_*.log | head -1) | cut -c1-900'
```
For each teacher, check:
- **3 `CHECK OK` lines** (`<t>_U`, `<t>_K`, bf16 `<t>_U`).
  - `labels` should be 40 (`failed` > 0 lists the first reasons).
  - `s_per_photo_median` (s per photo; the first photo's warm-up is excluded by the median) and `peak_gpu_gb` (torch allocator peak; the CUDA context, about 0.3–0.5 GB, is extra).
  - `own_mask`: 40 means the model returned its own mask (expected for `moge2`, `moge2_vitb`, `moge2_vits`, probably `metricanything_pointmap`; unknown for `foundationgeo`). 0 means the < 1000 m rule (expected for `unik3d`, `unidepth_v2`).
  - `valid_mean`: the fraction of usable label pixels.
  - `fov_median_deg` (U) should be plausible (EgoWalk: a wide body camera).
  - K lines: `fov_k_max_dev_deg` in `done.jsonl` is the largest difference between the field of view a model reports and the 60° it was given. It is ≈ 0 for MoGe-like models; for the Uni models it may differ (X37: they report their own).
- **1 `PARITY` line** (bf16 against fp32, 40 photos; medians and maxima over photos):
  - `d_size` = |median over pixels of (logd_bf16 − logd_fp32)|: the size error bf16 would add if fp32 were the truth. These photos have no measured depth, so a true Δ size error cannot be measured here; this is the truth-free stand-in.
  - `d_logscale` = |median of bf16's valid log depth − fp32's|: the shift of the photo's log scale.
  - `px50`/`px90`: pixelwise |Δ log depth|. `iou`: agreement of the valid masks. `d_fov`: degrees.
  - `identical: true` means bf16 changed nothing: autocast did not reach the network. Also check `autocast_forward_calls` in `ng_smoke/bf16/labels/<t>_U/done.jsonl` (> 0: the network's forward ran under bf16 autocast).
  - For scale, the float16 storage step of `logd` is ≤ .002–.004 in log units.
- Any `STOP` or `Traceback` line is a failure to report, not to work around: for example a model that does not load (`FileNotFoundError` = weights not where `models.py` looks; `RuntimeError ... sha256` = other ViT-B/S weights than X34 used).

Optional table from the done lines (s/photo, peak memory, own mask, dtype):
```sh
ilab run ilab3 'cd /freespace/local/$USER/ng_smoke && for f in labels/*/done.jsonl bf16/labels/*/done.jsonl; do python3 -c "import json,sys; r=[json.loads(l) for l in open(sys.argv[1])][-1]; print(sys.argv[1], r[\"labelled\"], r[\"failed\"], r[\"own_mask\"], r[\"s_per_photo_median\"], r[\"peak_gpu_gb\"], r[\"dtype\"], r[\"gpu\"])" $f; done'
```

## 6. Keep the record, then clean up
Save the log into the repo through the scrub (RULES §11), into the X38 experiment folder of your choice. Replace `<JOBID>` and `<dir>`:
```sh
ilab run ilab3 'cat /common/users/$USER/vo/slurm/ng_smoke_<JOBID>.log' | perl -pe 's/(?<![A-Za-z0-9])va\d{3}(?!\d)/\$USER/g' > <dir>/smoke_label_<JOBID>.out.txt
```
The smoke root holds roughly 0.1–0.3 GB (40 photos + 21 label shards of 40 compressed maps). Remove it only after the record is saved:
```sh
ilab run ilab3 'rm -r /freespace/local/$USER/ng_smoke ~/ng_code.tgz'
```
