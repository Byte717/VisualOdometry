# State, 2026-12-28 13:15

Read RULES.md (the brief), ASSESSMENT.md, PREREG.md, SPEC.md, LITERATURE.md.  Only the probe has finished.

## Running
- Two queues at once: the level field's (process 11535) and this study's (manifests/run_queue.sh, started without a
  process id; graphics memory cap about 8 GiB).  Events in events.jsonl, output in logs/.
- Measured: depthpro_s 1.87 s/step alone, 3.04 beside our 12-block run (2.53).  Estimated gain in total work about 25 %.
- Order: shared core, once, focal branch, plain wide, JEPA mask, plain on JEPA, loop, 12 blocks, then the rest.
- Rough estimate: first study run done about 19:00 on 12-28, the whole study early on 12-31; the level field's queue
  about the evening of 12-30 (was 12-29 22:00).
- Memory was 48 % free with swap steady; if it gets tight, stop this study's queue, not the level field's.

## Probe result (registered rule: failed, mechanism 2D is dropped)
True depth beats the blank predictor by 0.19 % (ARKit) and 0.22 % (Hypersim), needed 2 %; rank correlation with smooth
distortion 0.06 and 0.30, needed 0.5.  The blank predictor beats the position mean (0.737 against 0.766 and 0.760), so
the rule counts it as informative, but the predictor is very small (one attention head, about a minute of fitting).

## After the runs
1. `python -m research_reset.match.extras --curves <run>` and `... extras <run>` (boundaries, normals, outdoor).
2. `python -m research_reset.match.focal_test <run...>` for the camera arms.
3. Error per pass for detail_shared (set `rollout` to 1, 2, 4, 8).
4. Judge by PREREG.md only; seeds 1 and 2 for whatever passes the screen.
Set MATCH_CAMPAIGN=DepthModelMax_Research/campaigns/recurrent_depth_20261228 for these.

## Checked so far (no accuracy results)
- 24 tests pass; every variant trains a few steps on synthetic data on the graphics chip; recurrent variants are
  bit-identical to the reference at the start.
- Pretraining and probe ran end to end on a few photos; the probe dry run is not a result.
- Storage: scratch about 12 GB after finished checkpoints were cut to weights; projected peak about 21 GB (cap 30,
  target 25).  No new downloads.

## RTX 4080 (ready, waiting for access)
From the Mac: `sh research_reset/match/remote/send.sh user@host`; there: `sh research_reset/match/remote/run.sh PYTHON`
(checks, then the study, detached), `.../status.sh`; back on the Mac: `.../get.sh user@host`.  Linux or WSL, key-based
sign-in, a Python with CUDA PyTorch, NumPy, OpenCV, Pillow (installing them needs the owner's OK).  Tried so far only
on a stand-in and, for the checks, on the Mac's processor: never on NVIDIA hardware.

## The other machine (RTX 4080, same network as the Mac)
This repository is public, so its address and sign-in name are not written here.
- Running since 2026-12-28 16:15 under WSL: the 48 study jobs (`rtx4080/`), and since 16:22 the level field's seven
  8,000-step runs beside them (`../depthpro75_20261227/rtx4080/`).  Folder there: `code/visualodometry_study` in the
  owner's home, with its own Python environment.  Nothing else on the machine is touched.
- Check: `sh research_reset/match/remote/status.sh [campaign-folder]` there.  A stopped queue restarts with
  `sh research_reset/match/remote/run.sh .venv-python [campaign-folder]` and resumes from checkpoints.
- Two checks stopped a start and were fixed: the NYU scene list was not being sent; `huggingface_hub` was missing.
- WSL stops if Windows sleeps or restarts, and the queues with it.
- When all jobs are done: run the extra measures and learning curves THERE first, then
  `PORT=2222 sh research_reset/match/remote/cleanup.sh USER@HOST FOLDER` (fetches both sets, checks, deletes our folder).
- 17:10: study paused there.  Sharing the chip gave no extra throughput (alone 0.36 s/step for the Depth Pro copy and
  0.16 for a study job; together each took about twice that), so the side-by-side runs go first.  A helper resumes the
  study when that queue ends (`rtx4080/logs/pause.log`).  `detail_once_s1`'s recorded seconds include the pause.

## 2026-12-28 evening: all training moved to the RTX 4080
The owner asked to run everything on the 4080 and remove the large data from the Mac.
- Mac queues stopped. `detail_once__long` stopped near step 6060 of 8000 and `moge_s__long` at 240 of 8000; both are incomplete and are not results. The 4080 queues already hold every design with seeds 0, 1 and 2.
- Finished Mac runs stay as repeats: `detail_shared__long` (seed 0) and `depthpro_s__long`.
- Large data on the Mac was deleted after the owner confirmed: 14.54 GB of downloaded data and weights and Mac-trained weights, listed in `manifests/scratch_delete_20261228.json`. Kept: `hyb221.pt` (checked against its recorded sha256), frame lists, ledgers, logs. Rerunning anything on the Mac needs a new download; study data still sits on the 4080.
- Before running `cleanup.sh`: it copies every trained weight back to the Mac. Change it to bring back scores, logs and only the weights worth keeping.

## 2026-12-28 21:20: more training data downloading on the RTX 4080
Ledger: `manifests/downloads_20261228.json`. `./progress` shows it. If it stops (machine restart), run the same two commands
again from the study folder there with the queue's PYTHONPATH: `python -m research_reset.match.remote.more_data arkit` and
`... hypersim`; finished videos and scenes are kept. Training on the new set needs `data.SOURCES` to include it: change that
only after the queued study runs are over, or their comparisons stop being like for like.

Also 21:20: three OpenCode models were asked (sandboxed, outputs only) for MoGe-2-informed designs; review before use.

## Postponed behind the diagnosis runs (2026-12-28 21:40, owner's decision)

The study stays paused at `detail_once_s1` step 1340 until the seven runs of `../why_20261228` end (about 04:00 on
12-29).  Its designs build on the 8-block base; read the diagnosis results (`detail12`) before drawing conclusions from it.
