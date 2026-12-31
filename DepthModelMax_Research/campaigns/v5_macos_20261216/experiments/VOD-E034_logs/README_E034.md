# VOD-E034 driver (Amendment 34 + Addendum 34.1)

One read of HYB221 (S) against MoGe-2 ViT-L (R) and ViT-B (B) on 216 ARKitScenes and 150 Argoverse2 frozen, already
evaluated vod1 train groups. Protocol next to every number: common <= 0.4 MP, 1200 tokens, common mask, raw AbsRel,
exposed groups, no generalization claim. Expected registered outcome (Addendum 34.1): no parity claim.

Below, C = DepthModelMax_Research/campaigns/v5_macos_20261216, D = C/experiments/VOD-E034_logs,
S = DepthModelMax_Research/.scratch/v5_macos_20261216/vod (all relative to the repository root).

## Install and code event (before any plan or fetch, on any machine)

Copy the eight driver files (e034lib.py, plan_e034.py, fetch_e034.py, read_e034.py, g34c_check.py,
verdicts_e034.py, run_e034.sh, monitor_e034.sh), this README and tests/ into D. After review, the lead records the
code event (the driver never writes events.jsonl):

    cd <repo> && source /Users/Shared/Code/Globals/globalEnv/bin/activate
    python DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E034_logs/e034lib.py code-event \
      >> DepthModelMax_Research/campaigns/v5_macos_20261216/events.jsonl

Any later edit of a driver file needs a new code event; otherwise identity fails (mismatch).

Tests (no network, no model load):

    cd <repo> && source /Users/Shared/Code/Globals/globalEnv/bin/activate
    PYTHONDONTWRITEBYTECODE=1 E034_REPO=$PWD python -m pytest <D>/tests/test_e034.py -q -p no:cacheprovider

## Stages and exit codes

identity(10) g34b(20) plan(30) fetch(40) g34c(45) read(50) g34d(55) analyze(60) robust(65) verdicts(70);
2 = usage, 11 = another job running. Finished stages have a marker in D/done/ and are skipped (identity runs every
time). A stage with partial output and no marker HOLDs; `--resume STAGE` continues it. The conf read is never
repeated once marked done.

Outputs: X/VOD-E034_g34b_device, VOD-E034_cohort_plan, VOD-E034_cohort_fetch, VOD-E034_conf_exp1_hyb221,
VOD-E034_analysis (verdicts.json, verdicts.txt), D (status.json, driver.log, <stage>.log, identity.json, g34c.json,
g34d.json, h34d_robust.json), data in S/data/conf_exp1.

## Network faults and replacements in the fetch

A group is replaced only when the group itself cannot be planned or fetched. A round with any network-class fault
(connection, DNS, timeout, HTTP 408/429/5xx, cut-off transfer, unreadable zip) records nothing as failed or replaced:
the same groups are retried after 30, 120 and 300 s, then the stage HOLDs (exit 40). A local fault (disk full, a done marker whose npz
files are gone) HOLDs at once. When fixed, run again with `--resume fetch`. Only for a group that is broken for good add
`--accept-failures` (lead decision; it lets the faults of one round be recorded and waives the replacement maximum).
A reserve group that itself cannot be planned or fetched uses one of the 22 / 15 replacements and is listed (lead to
confirm this reading of Amendment 34 before the code event). ARKit `wide_intrinsics` folders of unfinished fetches are
renamed to `wide_intrinsics.partial-*`, not reused.

An unreadable zip (`BadZipFile`) is in that list because Python's zipfile reports a failed first range read of an ARKit
zip that way. A zip that is really corrupt therefore HOLDs too, until `--accept-failures`.

`S/data/conf_exp1/frames.jsonl` is written last. A fetch stage killed at any earlier point is finished with
`--resume fetch` from the done markers, without fetching again.

G34a also pins verify_hyb221_export.py, build.json and the E024 reference per_image.csv by sha256.

## Stop a detached run

From the repository root:

    kill "$(cat DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E034_logs/driver.pid)"

The driver passes the signal to the running stage, records `failed` (rc 130) and exits; the stage then needs
`--resume <stage>`. `kill -9` does not do this: use a plain `kill`, and check with the monitor first that the pid is
ALIVE (a finished run leaves a stale pid file).

## G34b rules

On CUDA / CPU (Addendum 34.2) a scored cell fails iff |a - b| > 1e-3 * max(|a|, |b|) + 1e-4 (column units).
g34b_tolerance.json reports max absolute and relative differences per column and the worst cells. A G34b pass is void once e034lib.py or
read_e034.py changes. To redo G34b, for that reason or after a failed gate, do all three, then run g34b again:

1. move `C/experiments/VOD-E034_g34b_device` aside (keep it);
2. move the row's dump folder `S/cache/teacher_eval/VOD-E034_g34b_device__hyb221pkg_dev` aside (keep it; the reader
   HOLDs while it is not empty and no row exists);
3. remove `D/done/g34b`.

## Mac

Foreground (run one at a time):

    bash DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E034_logs/run_e034.sh --until g34b

then

    bash DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E034_logs/run_e034.sh --until plan

Detached (survives closing the terminal):

    bash DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E034_logs/run_e034.sh --detach

Monitor:

    bash DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E034_logs/monitor_e034.sh --follow 30

Without any option the Mac run will HOLD at fetch (exit 40), for two separate reasons:

1. Download cap: 71,465,013 B remain under 5.4 GB. Only the owner raises it, by having
   D/owner_caps.json recorded as {"download_cap": <int bytes>, "ruling": "...", "recorded": "..."}.
2. Disk cap: the scratch footprint was about 21.87 GB; data (about 2.3 GB) plus per-frame dumps (about 1.75 GB), with
   a 10 % margin, exceed the 25 GB working cap. Raising the download cap does not fix this.

`--until plan` is fine on the Mac (listings are cached; the bytes charged are recorded in plan.sidecar.json).

## Linux CUDA box

### What to ship (same repository-relative paths; ship the working tree, not a git clone: vodepth has untracked files)

- research_reset/ (about 70 MB; exclude __pycache__ only; add no file under research_reset/vodepth, every file there
  is part of the identity 5191b9f7)
- depthModelMax/ (about 3 MB)
- C/events.jsonl (with the code event)
- C/manifests/vod_cohort_plan_e033.candidates.jsonl (sha256 5603399124fb...)
- C/manifests/vod_exposure_e033.json (sha256 e2d5b7d3f327...)
- C/experiments/VOD-A34_cohort/a34_groups.json (835fc270e1cb...)
- C/experiments/VOD-E033_logs/robust.py (edb3768ef2d3...)
- C/experiments/VOD-A26merge_logs/rows_eq.py (db6ce06bb562...)
- C/experiments/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev/ (about 2 MB)
- C/experiments/VOD-E033_analysis/comparisons.csv (44deb7eafa2d..., for the descriptive pooled point)
- C/session_reports/hyb221_export_check/verify_hyb221_export.py (5add719c2f60...) and build.json (21826521b884...)
- D: the eight driver files, this README, tests/. Do NOT ship D/done, status.json, logs or the Mac's plan: the box
  plans itself.
- S/data/native/frames.jsonl (1c17052f0912...) and the 104 dev_select npz it names (319,199,390 B)
- S/exports/HYB221_opencheck_20261225/hyb221.pt: 989,942,965 B,
  sha256 d4700c602faaf0394ef18bdaf9012cf6db36bfce75deadcc24fd5a7deebebcaa
- S/weights/moge-2-vitl-normal/model.pt: 1,323,815,904 B,
  sha256 280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01
- S/weights/moge-2-vitb-normal/model.pt: 419,110,160 B,
  sha256 16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6

Real files and folders only (no symlinks for S or the package). Do not ship S/downloads.jsonl: the box keeps its own
ledger under its own cap (Amendment 34 section 1).

### Environment

Python with a CUDA torch build. Packages on the Mac: torch 2.8.0, numpy 2.0.2, requests 2.32.5, Pillow 11.3.0,
opencv-python 4.13.0.92, scipy 1.13.1, pandas 2.3.3, pyarrow 21.0.0, huggingface_hub 0.36.2, typing_extensions
4.15.0, tqdm, pytest 8.4.2. Reuse the established remote environment.

Disk: the tool refuses to leave less than 20 GB free; have at least 30 GB free before starting.

Checkpoints: assets.py defaults RR_CKPT_VITL / RR_CKPT_VITB to the two S/weights paths. It uses setdefault, so a
value already in the shell wins: unset both, or set them to these absolute paths (they must be inside the repository):

    unset RR_CKPT_VITL RR_CKPT_VITB

Optional: E034_CUDA_MIN_FREE_BYTES (default 4e9, free GPU memory required before each model load),
E034_ROW_MAX_MINUTES (default 180).

### Licence step (the owner does this personally, once, in a terminal; the driver never writes the record)

    RR_VENV=<venv with bin/python> RR_DATA=$PWD/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data \
      bash research_reset/deploy/prepare_data.sh accept

It creates S/data/LICENCES_ACCEPTED.json (and log folders under $RR_HOME, default ~/rr_work). Without it the plan
stage stops with a HOLD that says so.

Optional owner cap for the box: D/owner_caps.json as above. The default (5.4 GB, empty ledger) covers the projected
1.76 GB, so it is normally not needed.

### Run (one command, detached; from the repository root)

    E034_PYTHON=<python of the remote environment> bash DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E034_logs/run_e034.sh --device cuda --detach

It runs identity, then the G34b device gate before any download, then everything else; a failed gate stops the chain.

### Monitor and reconnect

SSH in again, cd to the repository root and run:

    bash DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E034_logs/monitor_e034.sh

(add `--follow 30` to refresh; Ctrl-C stops only the monitor). Results: C/experiments/VOD-E034_analysis/verdicts.txt.
Analysis runs on the box because each row's config.json stores absolute dump paths.

If G34b fails on CUDA: nothing has been planned or fetched. Read VOD-E034_g34b_device/g34b_tolerance.json and take it
to the lead; do not loosen the tolerance without a registered amendment. A new G34b run needs the three steps under
"G34b rules" first.

## Not verified

- Nothing has been run on CUDA or Linux.
- No model was loaded: load_package, read_e034.py, the g34b comparison inside a real run, harness analyze on the new
  rows and robust.py inside the launcher were not executed (the launcher was exercised with a stand-in interpreter).
- The real family listings and fetch were not run (tests use fake listings and frames with the real cohort code).
- G34b on CUDA: a literal relative 1e-3 on columns that are near zero (s_i, signed_log, mean_log, shift; some are
  float16-quantized) may fail although depth metrics agree.
- Newer Python or library versions against research_reset.training.compat.
- shellcheck is not installed on the Mac; setsid is absent there (nohup alone is used).
