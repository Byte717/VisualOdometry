# VOD-E038 on the GPU machine: guide for a Claude model

You work with the owner on their Linux machine (2x RTX 3090). `bundle.sh` copied this folder and the files it needs from the
owner's Mac. The rest of the project, its git history and the earlier conversations are not here. Run all commands from the
repository root, the folder that holds `research_reset/` and `AGENTS.md`.

Read first: section 5 below, then Amendments 38 and 39 at the end of
`DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-PREREG.md` (the registered plan). `AGENTS.md` holds the
general project rules; its Mac paths and Mac limits do not apply here. The plan refers to many files that exist only on the Mac.
Use only `research_reset/hyb_gpu/run.sh`. The scripts in `research_reset/deploy/` (`train.sh`, `stop.sh`, ...) belong to an earlier experiment: do not run them.

## 1. What this is

**Goal of the owner:** an original depth model at least 25 % smaller than MoGe-2 ViT-L, at parity on metric depth from one photo.

**Current model, HYB221:** 247,439,912 parameters against 330,901,544 for ViT-L (25.2 % fewer). It is a closed-form reduction of
ViT-L; it has never been improved by training. Short trainings on 132 frames did not beat it.

**Question of VOD-E038:** does training HYB221 on many more images with measured depth make it more accurate?
- Arm **S**: the MoGe-2 losses against measured depth.
- Arm **SD**: the same, plus a term that pulls the depth shape toward ViT-L's.
- H38a: SD against untrained. H38b: S against untrained. H38c: SD against S. All on a holdout that is never trained on.

**Before this run** (Mac, dev_select, 104 frames, 1,200 tokens, fp32, AbsRel, mean of three datasets; lower is better):

| Model | U: focal unknown | K: focal known | U oracle: best single scale (diagnostic) |
|---|---|---|---|
| HYB221, untrained | 0.10205 | 0.08698 | 0.06562 |
| MoGe-2 ViT-L | 0.10229 | 0.08630 | 0.06356 |
| MoGe-2 ViT-B | 0.11479 | 0.10454 | 0.06988 |

HYB221 was selected on these frames, so this is not a fair test and not evidence of parity.

## 2. Run it

Before the first start, check: `research_reset/hyb_gpu/BUNDLE.sha256` exists (else the copy did not finish or the list was deleted: the owner runs `bundle.sh` again);
`nvidia-smi` shows both GPUs without other compute processes; `df -h ~` shows 60 GB or more free. Show the owner `research_reset/deploy/licences.txt`.
After `start`, run `status` until the gates have passed: a fault of the machine shows there, before the download.

```bash
bash research_reset/hyb_gpu/run.sh start --accept-licences   # the owner's decision, see section 5; returns at once
bash research_reset/hyb_gpu/run.sh status                    # one screen: phase, progress, failure and its reason
bash research_reset/hyb_gpu/run.sh logs                      # newest log of the current phase; add -f to follow
bash research_reset/hyb_gpu/run.sh logs arm_SD               # one log by name
bash research_reset/hyb_gpu/run.sh stop                      # arms save a checkpoint first; at most about 20 minutes
```

`start` runs in the background and survives the SSH logout. It also **resumes**: finished phases are skipped and arms go on from
their last checkpoint. Options are remembered, so a resume needs only `start`. Other options: `--hours N` (per arm, default 24),
`--steps N`, `--gpus 0,1`, `--skip-arm S|SD`, `--home DIR` (not remembered: give it to every command). Hours and steps are fixed once an arm has started.

What `start` does, in order (the names are those in `status`):
1. `verify`: SHA-256 of every copied file. `environment`: a new environment in the run folder. It uses `$HYB_PY`, else
   `~/vo_max/venv-cu128`, read-only and adds missing packages on top; if that has no torch it builds one with python3.10. `weights`.
2. `g38a`: HYB221 and ViT-L must reproduce the Mac numbers. `g38c`: loss and gradients. `g38d`: memory and step time. `steps`: one step count for both arms.
3. `data-plan`, `data-fetch` (6 processes), `data-index`, `g38b` (data split check).
4. `arms`: training, with a dev_select read every 1,000 steps. `final`: holdout and dev_select reads. `summary`.

Where: gates A and C and the final read use one GPU, gate D every free GPU (up to two), and the arms one GPU each. With one free GPU,
SD trains first, then S. Data preparation uses CPU and network only.

Time: the step count is chosen so that an arm takes about `--hours` (4,000 to 40,000 steps). Not measured: everything else, including
environment, gates, download and final read. Nothing here has run on CUDA or Linux before the first `start`.

Disk: the copied bundle is about 3.4 GB. `start` wants 60 GB free until the data plan is made, and 32 GB before the first arm starts. Downloads are capped at 80 GB in
total; raw files are deleted group by group. The estimates in the code (corpus about 15 GB, checkpoints about 12 GB per arm) are not measured.

## 3. Where everything lands

Run folder: `~/hyb221_runs` (or `--home`, or `$HYB_HOME`).

| Path | Content |
|---|---|
| `summary.md`, `final/final.json` | the result; the full record |
| `final/holdout/*.csv`, `final/dev_select/*.csv` | per-frame rows of each model |
| `arms/<arm>/final/` | trained package `hyb221.pt` (EMA of the last step) and `build.json` |
| `arms/<arm>/` | `result.json`, `status.json`, `metrics.jsonl`, `events.jsonl`, `config.json`, `reads/`, `checkpoints/`, `resumes.json`, `codes.json` |
| `gates/` | `g38a.json`, `g38b.json`, `g38c.json`, `gpu_*/g38d.json` |
| `plan.json`, `run.json`, `state.json`, `events.jsonl`, `environment.json` | step plan, options, current state, history, versions |
| `data/` | `plan.json`, `state/`, `failures.jsonl`, `prepared/` (training), `holdout/` |
| `logs/`, `venv/`, `done/` | logs by phase, environment, finished phases |

**Reading `status`:** the top line says RUNNING, DONE, FAILED, STOPPED or NOT RUNNING. FAILED shows the phase, reason and log. NOT RUNNING means
that the launcher died (reboot, out of memory). The arm lines show lp against untrained: lp = 100 x log ratio, negative is better.
dev_select values during training are monitoring, not results. "Taskonomy training: 78 of 90 planned buildings" is expected (Amendment 39 item 5).

**Reading `summary.md`:** each hypothesis is judged on the holdout, U raw, with one-sided 95 % bounds.
- *supported*: upper bound < 0. *refuted*: lower bound > 0. *inconclusive*: neither.
- *not measured*: an arm has no result, or the holdout read is not complete. A complete read has all three datasets, and at least 98 % of the
  scoreable frames were read by every model.
- "stopped at step ...": that arm ended early, so it is not an equal-step comparison.
- Candidate rule, against untrained: last step reached, U raw upper bound < 0, U oracle upper bound <= +2, K raw upper bound <= +3.
  If both arms pass, the one with the lower U raw mean is taken. "none, untrained HYB221 stays the lead" is a valid result.

## 4. When something fails

Start with `status`, then `logs`. After the cause is fixed and the owner agrees, a plain `start` goes on; a failed gate is
then repeated. Do not get past a gate by editing its limit, its files or `done/`. If the cause is not clear, report the numbers and change nothing.

| Symptom | Where to look | What to do |
|---|---|---|
| `start` prints the licences and stops | terminal | The owner reads them and decides. |
| "kills your processes at logout" | terminal | It prints a `loginctl`/`systemd-run` command. This changes a login setting: the owner runs it. Add `--hours`, `--gpus` etc. again. |
| "No free GPU", "GPU n is used by process ..." | `nvidia-smi` | Ask the owner about that process; never stop it. Or `--gpus` with a free one. |
| Only one GPU is used | terminal, `status` | A GPU that becomes free later is not added by itself: `stop`, then `start`. |
| "files differ from the bundle", "files missing" | `logs launch` | Broken copy or edited file. `stop`, then the owner runs `bundle.sh` again on the Mac. It overwrites edits made here: save them first (section 5). |
| `environment` fails | `logs environment`, `environment.json` | No CUDA, no bf16, no `pipeline` package or no torch. Network fault: `start` again. Another Python with torch: `HYB_PY=/path/python bash .../run.sh start`; not remembered. |
| `weights` fails | `logs weights` | Normally not needed (shipped). `start` resumes the download. |
| G38a fails | `gates/g38a.json`, `gates/g38a_*.csv` | This machine does not reproduce the Mac. Compare versions and per-frame rows; report. Do not train. |
| G38c fails | `gates/g38c.json`: `checks` | The false check names the fault (loss, gradients, teacher patches, bf16 against fp32, sharing). Report. |
| G38d fails | `gates/gpu_*/g38d.json`: `reason`, `tried` | Another program: ask the owner about it, or leave that GPU out with `--gpus`. Under 2 GB left at batch 1: report; smaller images or tokens need an amendment. |
| "4000 steps need N hours" | `status` | The owner decides on the `--hours` value that it prints. |
| `data-plan` or `data-fetch` fails | `logs data-plan`, `logs data-fetch_0` to `_5`, `data/failures.jsonl` | Server or network: `start` again later; finished groups are kept. |
| Download cap reached | end of `logs data-fetch_*`: `stopped` | The run goes on, and G38b decides whether the data is enough. If G38b then fails, `start` cannot help: report. Do not raise the cap or edit `data/download_state.json`. |
| G38b fails | `gates/g38b.json`: `problems` | Under 80 % of the groups: `start` tries the missing ones again. A split or firewall problem: stop and report. |
| "GB of disk free ... needed" | `df -h`, `du -sh ~/hyb221_runs/*` | The owner frees space. Do not delete run data yourself. |
| `nvidia-smi fails`, lost GPU | `status`, `dmesg` | After 10 minutes with no arm running, the run fails. A lost GPU often needs a reboot: ask the owner. Then `start`. |
| "arm crashed", "arm hangs" (no sign of life for an hour) | `logs arm_SD`, `arms/<arm>/resumes.json`, `status.json` | The launcher resumes an arm three times by itself, a minute after each crash: do nothing but look for the cause. |
| "given up", "crashed after 3 automatic resumes" | same | The fourth crash. The other arm trains on, and only then the run fails: let it finish. Then see below. |
| Arm ended with `futility` or `nonfinite` | `result.json`, `reads/` | A registered stop, not a fault. It cannot be the candidate. Report it. |
| "the code on disk changed since this start" | `status` | `stop`, then `start`. See section 5 on changing code. |
| "written with a different configuration" | arm log | Settings or index changed after the arm started. Restore them; do not delete the checkpoints. See section 5. |
| Final read fails | `logs final` | Tried twice; finished model reads are kept. `start` tries again. The same frame every time: section 7. |
| "NOT COMPLETE" in the summary | `summary.md`, `final.json`: `why_incomplete`, `failed` | See below. |
| `stop` does not end | terminal | Only after `stop` itself says "Still running": `stop --force`. Work since the last checkpoint (every 250 steps) is lost. |

**An arm was given up.** The owner chooses; nothing is deleted in either case:
- Cause found and fixed: `start` gives one more try from the last checkpoint. The plan allows three resumes, so this needs a dated note first (section 5) and goes into the report.
- `start --skip-arm S` (or `SD`) finishes without the arm. No option undoes it. Without SD, H38a and H38c are "not measured"; without S, H38b and H38c.

**The holdout is NOT COMPLETE.** Read `why_incomplete` and `failed` (model, frame, reason) under `sets.holdout` in `final.json`.
A frame that every model failed on does not count against 98 %.
- `too_few_pixels`, or an error from non-finite output: that model gives no usable depth there. This is a result. Report it with "not measured"; do not repeat the read.
- A fault of the machine (for example an `OSError` for one model): the read may be repeated after the cause is fixed. The plan reads the holdout once, so
  this needs the owner's yes and a dated note first (section 5). Keep the old folder and report both. Never repeat a complete read.
- `start` does not download or convert data again once an arm has started. If holdout files are damaged, stop and report.

`start` keeps the old `final.json` until its folder is moved aside. With another `--home`, change the paths; the target folder must not exist yet:

```bash
bash research_reset/hyb_gpu/run.sh stop
mv ~/hyb221_runs/final ~/hyb221_runs/final_incomplete_1
mv ~/hyb221_runs/summary.md ~/hyb221_runs/final_incomplete_1/
bash research_reset/hyb_gpu/run.sh start
```

## 5. Rules

- **The registered plan is fixed.** Numbers, gates, data rules and the candidate rule do not change after results are seen.
- **No setting changes halfway**: batch (8 images per step; G38d chooses 4, 2 or 1 at a time), learning rates, tokens, losses, and steps once an arm has started. Both arms
  must be equal, and a checkpoint refuses other settings. If the owner wants one changed, it is a new experiment: its own registration, a copy of the
  code in another folder (`bundle.sh user@host:other_folder`) and a new `--home`, which downloads the data again. Do not edit `plan.json` or delete checkpoints.
- **A dated note** (what, why, what was already seen) comes before any departure from the plan. It goes at the end of `VOD-PREREG.md` **on the Mac**: write the text,
  the owner adds it there. Do not edit the copy here: it is in the checksum list, and `start` would refuse it. For a note alone nothing here changes.
- **A code fix** (only in `hyb_gpu`), in this order: `stop`; the dated note; a copy of the old files outside this folder; the code with a test; the fix to the Mac; there the owner runs
  `bash research_reset/hyb_gpu/bundle.sh user@host:<this folder>`; `start`, which repeats the gates while an arm still has to be trained.
  - All code and this guide are in the checksum list too. Do not edit `BUNDLE.sha256`. The Mac files may be newer than these: give the owner a diff against the
    old files (there is no git here), never whole files to copy over them.
  - `bundle.sh` is for the Mac. After a code change here, run the tests, and only while nothing runs:
    ```bash
    CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD ~/hyb221_runs/venv/bin/python -m pytest research_reset/hyb_gpu/tests
    ```
    They pass on the Mac on a copy of exactly the bundled files (one test is skipped there); they have not run on Linux. pytest may be missing; then the owner runs them on the Mac.
  - If an arm has already started, tell the owner that a resume would mix two versions of the code. A clean run needs a new `--home`.
- Never update code while a run is active.
- Never stop a process or delete a file that `run.sh` did not start or create. Ask the owner before deleting any run data, also checkpoints and data.
- Do not install anything into `~/vo_max`, and do not change it.
- `start` begins downloads and a day or more of GPU work: run it only when the owner asks. `--accept-licences` is the owner's acceptance of dataset terms: ask before you type it, every time.
- Never give a model ground-truth depth or a scale taken from it at test time. "U oracle" is a diagnostic. "K" uses the true focal length by definition.
- Do not read or write any evaluation of the sealed dev-estimate split or of benchmarks from this code. None is written in `hyb_gpu`, and no dev-estimate
  frames are shipped. `research_reset/vodepth` and `research_reset/evaluation` hold older evaluation code: do not run it, and do not edit `vodepth`.
- Report only measured numbers, with their protocol (set, frames, tokens, focal known or not, raw or oracle). Report failures, early stops and lost frames too.
- Do not commit or push unless the owner asks. Do not open credential files. Give the owner one command at a time.

## 6. After the run

Tell the owner the verdicts with their bounds, the candidate, early stops, lost frames, and any note about changed code. Then the owner copies the record back. On the Mac:

```bash
rsync -a --progress --exclude checkpoints --exclude venv --exclude setup --exclude weights --exclude 'data/raw' --exclude 'data/prepared' \
  --exclude 'data/holdout' --exclude native_moge --exclude '*.lock' user@host:hyb221_runs/ ~/hyb221_runs_from_gpu/
```

This keeps the summary, final and per-frame reads, trained packages (about 1 GB per arm), metrics, gates, plans, logs and the data plan. With another `--home`, change the
source path. Leave everything on this machine until the owner has checked the copy.

Next steps, all the owner's decisions; no code for them is here:
- A candidate exists: it may get one read of the sealed dev-estimate split and then the benchmark gate, on the Mac side, under its own registered note.
- No candidate: record the negative result. Untrained HYB221 stays the lead.
- Inconclusive: a longer run or more data is a new experiment with a new registration, not a continuation of this one.

## 7. Known limits

- CUDA and Linux behaviour is unverified until the gates pass here. Gates do not cover a full-length training or the final read.
- Code that changed between two starts of an arm is only reported (`codes.json`, `summary.md`), not refused. This covers `config`, `model`, `evaluate`,
  `data` and `train` only. Once every wanted arm has a result, `start` does not repeat the gates, so a changed `evaluate.py` is not checked by G38a.
- Frames that were already converted are not converted again after a fix in `data.py`. Wrong frames would stay in use: tell the owner.
- A RuntimeError caused by one frame stops the final read on every try. It is never recorded as a failed frame (Amendment 39 item 1). It needs a code fix through section 5.
- There is no early stop when a dataset server goes down after the plan: each group is tried several times, and only G38b fails at the end. If `failed` in
  `status` climbs quickly, look at `logs data-fetch_0` and suggest `stop`.
- The holdout comes from datasets that MoGe-2 was trained on, and earlier work read many of its groups. The result is a development lead, never a parity claim.
- One seed per arm: the bounds cover the choice of holdout groups, not the randomness of training.
