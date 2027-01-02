# Diagnosis runs: current state (2026-12-28 evening)

**Queued on the RTX 4080 at 21:40 on the owner's word ("run them first").**  They start when the level field's long
pass ends (about 22:13) and should end about 04:00; the paused study then continues by itself.

Checked before queueing: all seven designs took training steps and predicted on the graphics card (peak 4.9 GB); the
three new module entry points each did a two-step run with scoring on the real 9,049 photos (same data digest
6d2a85dbcf15 as the controls; the trial runs were deleted); `detail_vitb`'s weights are downloaded
(`manifests/downloads_20261228.json`).

Source: three outside reviews (GPT-6.3-astra, GPT-6.2-astra-pro, GPT-6.2-sol-pro, via a sandboxed OpenCode job) given our
code, the MoGe-2 copy's code and the finished results.  Their code is in `research_reset/match/variants_{loss,arch,scale}.py`
(22 designs; all built and took two training steps on the 4080's processor; the ViT-B ones without pretrained weights).

Their claims, checked against the code:
- Right: the base design loads only encoder blocks 1-8 of 12 (`candidates.py`, `load_encoder`).
- Wrong: the reported constructor bug in `variants.py` (`ds` does have a bias).
- Right but intended: `detail_ray` trains half of its unknown-camera photos with the true camera's rays; test time always
  uses estimated rays.  Read the study's ray comparison with that in mind.
- Not checked against the photo convention: a half-pixel offset in the augmented intrinsics (`data.py`).  It applies to
  every model alike.

Runs: `rtx4080/manifests/jobs.json` (7, hypotheses in `PREREG.md`), about 6 h.

If the machine restarts: start them again with
`nohup setsid sh DepthModelMax_Research/campaigns/why_20261228/rtx4080/run_after.sh > /dev/null 2>&1 &` (finished runs
are skipped), and start the study with `run.sh` once they are over.

## Check-ins and analysis (22:15-22:30)

The new set started at 22:12.  A recurring check every 30 minutes was set in the owner's Claude session (session-only):
progress, failures, `diagnose.py` on newly finished runs, findings in `ANALYSIS.md`.

## Overnight (from 2026-12-28 about 23:30)

Owner, going to sleep: decide at every checkpoint how to proceed, consulting the Opus agent and OpenCode.
- Limits kept: one training at a time on the 4080; existing data and weights only; no paid compute; study paused, not
  discarded; scores ranked on development photos only, hypotheses written in PREREG.md before results.
- Wake-ups: `research_reset/match/remote/watch.py` (background) and an hourly scheduled check.
- Consultation on the next runs started (Opus agent; gpt-6.3-astra and gpt-6.2-sol-pro through OpenCode).
- New photos: merged training lists built on the 4080 by `remote/train_more.py --make` (ARKit 26,099 photos / 447 scenes,
  Hypersim 6,780 / 113; 20 new Hypersim scenes, 1,200 photos, held out as extra test scenes).
- Running set ends about 03:45; the paused study then resumes by itself unless a new queue is put ahead of it.
- 23:34: overnight queue chained behind the diagnosis set (`../overnight_20261229/`): detail12 on all photos, MoGe-2 copy
  on all photos, detail12 on all photos for 16,000 steps; about 03:47 to 07:17.  The old hand-over script (which would
  have resumed the study at 03:47) was stopped; the new one resumes the study only after the overnight list is empty.
  Add runs by editing `../overnight_20261229/rtx4080/manifests/jobs.json` on the 4080 (read again before every run).
- Restart if the machine reboots: `nohup setsid sh DepthModelMax_Research/campaigns/overnight_20261229/rtx4080/run_after.sh > /dev/null 2>&1 &`
- 01:28: W5 came in (MoGe-2's lead is its loss).  Consulted Opus, astra, sol (`reviews/ADVICE_*.md`).  New order, registered
  as stage 3 in `../overnight_20261229/PREREG.md`: moge5 (old photos) -> detail12_all -> moge5 size-apart -> moge_s_all +
  rescore -> moge5 all -> detail12 16k.  About 80 min per MoGe-loss run.  Next decision: when moge5 finishes (about
  04:40): if it beats or matches reference_fit, queue seed 1 of it and of the copy.

### Checkpoint 03:48 (replaces the earlier stage-3 order; rules in `../overnight_20261229/PREREG.md`, stage 4)
Done: detail12_moge5 0.224 (bar 0.217); calibrated 0.2172 against the copy's 0.2159.  Results in
`../overnight_20261229/ANALYSIS.md`.
Queue: detail12_all (running) -> detail12_moge5_all -> moge_s_all -> reference_fit_all -> detail12_moge5_rel_all ->
moge_s_all seed 1 -> reference_fit_all seed 1.  Ends about 10:30.
Next checkpoints: (1) after detail12_all, apply the data rule: use all photos unless raw is not better overall or one set
is over 2 % worse; if old photos win, drop or move the all-photo jobs.  (2) once the leading recipe is known, queue our
seed 1.  (3) Score each new model with the size constant too (`remote/calibrate.py --runs ...`).

### Checkpoints 4 and 5 (04:37; rules in `../overnight_20261229/PREREG.md`, stage 5; replaces the queue above)
Done: detail12_all 0.211 (data rule: use all photos).  Found: the camera guess fails outside the training cameras and
reads blur as a long lens (`../overnight_20261229/ANALYSIS.md`).
Queue: detail12_moge5_all (running) -> moge_s_all -> reference_fit_all -> detail12_blur_all -> detail12_metric_all ->
moge_s_all seed 1 -> reference_fit_all seed 1.  `rel` dropped.
Next: (1) after moge5_all, recipe = MoGe-style loss if shape is 4 % better than detail12_all with raw not worse, else
plain.  (2) After the two screens run `python -m research_reset.match.remote.camera --out .../camera_screen.json --runs
detail12_blur_all__long,detail12_metric_all__long` (MATCH_CAMPAIGN = overnight) and apply stage 5.  (3) If blur passes,
give the copy the same augmentation (needs a `moge_s` variant with `variants_twelve.Soft`), replace the unblurred copy
seed 1 with it, and queue our final recipe.

### 05:22: recipe = MoGe-2 terms (detail12_moge5_all 0.197)
Queue now: moge_s_all (ends ~07:15) -> reference_fit_all -> detail12_moge5_blur_all (~73 min, control
detail12_moge5_all) -> detail12_metric_all (control detail12_all) -> moge_s_all seed 1 -> reference_fit_all seed 1.
No new reviewer round here: the choice follows their last one.  Next round when the copy's all-photo score is in.
After the blur run: camera.py on it, apply stage 5; if it passes, queue `moge_s_blur` (all photos) + `rescore_fit
--source moge_s_blur_all__long` as `reference_fit_blur_all`, then seed 1 of both, in place of the unblurred copy seed 1.

### 08:23: blur passed, so the recipe is detail12_moge5_blur (stage 6 of PREREG)
Queue: detail12_metric_all (registered screen, fallback only) -> moge_s_blur_all + fit -> ours seed 1 -> copy seed 1 +
fit (two-seed verdict about 14:10) -> ours seed 2 -> copy seed 2 + fit (about 17:20).  The unblurred copy seed 1 was
removed.  Then: the confirmation set once (`remote/confirm.py`) after the dev verdict is written; after that edge/shape
screens and `--zoom-max 1.6` with blur, per the checkpoint-6 reviews.

### %H:%M: checkpoint 8 (two seeds in; three reviewers: `reviews/SWING_*.md`)
Two-seed reading: level, not proven; seed 1 already excludes "matches" for this recipe.  Registered before any seed-2 or
averaged-weight result (overnight PREREG, checkpoint 8): confirmation set HELD; averaged weights (screen, side copy, no
change to training); ours 16,000 steps x2 (screen).  Queue: copy seed 2 + fits (live, averaged) -> ours 3 -> copy 3 ->
ours 16k seeds 0, 1 -> ours 4; ends about 01:30 on 12-30, then the paused study resumes by itself.
`train.py --ema-run` checked on the 4080: with one thread, weights with and without it are bit-identical.

### 15:12: speed check (owner asked why the end time moves)
Card 64-79 % busy, processor 1.2 of 32 cores.  Preparing one batch takes 0.11 s (files 0.03, augmentation 0.07) against
0.46 (ours) and 0.86 s (copy) a step, prepared ahead: loading is not the limit.  Anything that would fill the card
(mixed precision, larger micro-batches, compiling) changes the numbers slightly: decide before a round, not inside one.
The end moved because checkpoint 8 added 10 jobs; a `./progress -w` left running since before shows the old estimate.

### 15:45: owner asked to fix the scene size; reviewers at maximum reasoning, Opus may run locally
Mac working set in `.scratch/size_20261229` (ledger `manifests/size_copy_20261229.json`; delete when the round closes;
no confirmation photos).  Running: Opus (effort max, up to about 2 h of Mac compute), gpt-6.3-astra#max and
gpt-6.2-sol-pro#max (read only).  Next: compare, decide, register, queue ahead of the less useful queued runs.

### 17:35: size round decided and queued (PREREG stage 8)
Opus's cause (grey border from zooming out; our focal guess 5-6 % long on untouched photos) and its centring gain
(0.208 -> 0.194 over seeds 0-2) checked by the lead on the Mac copy.  Code: `train.py --still`, `remote/centre.py`,
`remote/gate_still.py` (applies 8b and rewrites the queue).  Dropped: our seed 4, the copy's seed 3.  Reading it:
`experiments/gate_still/result.json`, and the "size corrected (both)" line of `./progress`.

### 21:49: owner said "switch": untouched photos carried forward (PREREG stage 9)
8b itself: not adopted (margin test).  Queue: copy with still views seeds 0-2, then ours 16,000 steps with them; about
08:30 on 12-30.  The paused study still resumes by itself after the queue.

## Night of 12-29, 23:05
The owner went to sleep asking to keep monitoring and "do what you can to get an improvement" (read as the yes to the
tilted-lens download asked just before; they were told so).  Done: queue reordered (copy still s0, lr 3e-5, lr 1e-4, 16k
still s0 s1, copy still s1 s2); `remote/tilt_data.py` verified and fetching 159 scenes on the 4080 (about 4 GB, log
`.scratch/tilt_data_20261230/fetch.log`); stage 11 registered in PREREG.
Next, in order:
1. When fetch.log says "done": on the 4080 run `python -m research_reset.match.remote.train_tilt --make`, then add to
   jobs.json, right after the lr1e4 job: module `remote.train_tilt`, run `detail12_moge5_blur_all_still_rooms__long`, args
   `--model detail12_moge5_blur --sources arkit,hypersim --steps 8000 --seed 0 --still 0.5 --ema-run
   detail12_moge5_blur_all_still_rooms_ema__long`.
2. Judge stage 10 (lr) and stage 11 by PREREG; queue seeds 1 and 2 for whatever passes; if both pass, register a run
   with both before queueing it.
3. After the runs that use them: delete tilt_data_20261230 and merged_train_20261230 (ledger manifests/tilt_data.json).

00:00: rooms fetched and listed; `detail12_moge5_blur_all_still_rooms__long` queued after lr 1e-4 (step 1 above done).

01:03 on 12-30: lr 3e-5 failed (shape 10 % worse); lr 1e-4 stopped, lr 3e-6 queued after the rooms run.  Rooms run started
01:02 (about 1 h).  When it finishes: judge by PREREG stage 11; a pass queues seeds 1 and 2 ahead of the 16k runs.

02:06 on 12-30: rooms passed the one-seed screen (stage 11).  Running lr 3e-6; then rooms s1, s2, copy rooms s0 (+scoring).
When rooms s2 finishes (about 05:10): apply the stage 11 adoption rule on three-seed means.  If adopted: before the 16k
runs start (or stop them early), replace the two 16k still runs (old list) with 16k on the rooms list (register first),
add copy rooms s1, s2, and move the old-list copy s1, s2 to the end.  If lr 3e-6 passes, queue its seeds 1 and 2.

03:07: lr 3e-6 failed (no change); stage 10 closed.  Rooms s1 running; the decision at rooms s2 is unchanged.

05:13 on 12-30: rooms ADOPTED (shape -4.6 %, raw unchanged).  Queue: copy rooms s0 (running), 16k rooms s0 s1 (stage 12),
ViT-B ours (stage 13, `remote/vitb.py`), copy rooms s1 s2, old-list copy s1 s2; then the paused study resumes.  Ask the
owner: drop the old-list copy s1 s2 (4 h, superseded), and whether the paused study should still resume.

09:13 on 12-30 (owner): old-list copy s1 s2 dropped; study ON HOLD (its processes stay stopped on the 4080; the wrapper
that would have continued them was stopped; to resume: `kill -CONT 6736 7265 32551`, valid until that machine restarts).
Queue now: 16k rooms s1, ViT-B ours, copy rooms s1 s2; ends about 16:00, then the machine is free.
16k s0 (one seed): shape 0.0957 against 8k's 0.1022 (ARKit -6 %, Hypersim -6 %), raw unchanged; bar is 8 % on seed means.

10:46 on 12-30: audit done (overnight_20261229/AUDIT_20261230.md).  Stage 14 (finest patch loss, ours and copy) is queued
after the copy's repeats; read it, and stages 12 and 13, with and without the shared buildings (remote/clean_dev.py).
After the queue: fix geometry_probe.scale_rho.  The owner wants agents on Claude Opus 5.5 (subagent type opus-5-5).

11:16 on 12-30: stage 12 read (ANALYSIS.md): 16k is 5-7 % better on shape in both seeds, under the 8 % bar; not adopted.
Queue: ViT-B ours, copy rooms s1 s2, then the stage-14 screen.

13:06 on 12-30: stage 13 passes on seed 0 (ViT-B: shape -17 %, raw -12 %; clean -13 %, -8 %).  Seeds 1, 2 queued at the end.
Asked the owner: a ViT-B-size MoGe-2 copy next (fair opponent), or distil into the small model?  Not built yet.

13:34 on 12-30: ViT-B MoGe-2 copy built (remote/copyb.py, 104.7 M, peak 7.3 GB, no checkpointing) and queued, 3 seeds (stage
15), after ours ViT-B seeds 1, 2; queue ends about Thu morning.  Owner: "get a winner, consult everyone": GPT and Opus
advice being collected.  Judge stages 11 and 15 with remote/verdict.py --margin-share 0.05, with and without
--without ai_008_003,ai_037_008.  Sealed photos only on the owner's word.

13:51 on 12-30: four reviewers consulted (two GPT, Opus 5.6, Opus 5.5).  Stage 16 registered before the copy's seeds 1, 2.
Queued before the ViT-B copy: ours-S 16k seed 2, taught-by-ViT-B screen, 1,600-token screen, mirrored scoring of the six
primary runs.  Primary: stage 11's S against S on the rooms, raw, remote/verdict.py --margin-share 0.05 (now also needs a
t-interval below zero), with and without --without ai_008_003,ai_037_008.  Due: copy-S seeds 1, 2 about 17:30.
To do before any sealed-photo run: confirm.py must average seeds and pair them (today it compares to the first run).

15:12 on 12-30: copy-S rooms seed 1 in (fitted read-out lower): raw 0.2113 against ours 0.2019 (clean 0.2205 / 0.2003),
shape 0.0980 against 0.1027 (clean 0.1000 / 0.1045).  Interim only: the registered verdict waits for seed 2 (about 17:25).

17:25 on 12-30 (Mac restarted about 17:00; queue unaffected, watcher and hourly check running again): stage 11 primary
verdict is "matches" on both readings (raw 0.1936 against 0.2097; clean 0.1935 against 0.2190; t-interval stops "beats"),
shape 3 % behind.  Sealed photos unopened; advised waiting for tonight's screens, since they open once.

18:30 on 12-30: stage 14 fails for our design (shape 0.1035 against 0.1022; no repeats).  Copy's version running; if it
passes, repeat its seeds and redo stage 11 with the fuller copy.

20:45 on 12-30: stage 14 fails for the copy too (shape unchanged; raw -2.6 % on one seed).  Fuller copy seeds 1, 2 queued
last; then run verdict.py against moge_s_blur_fine / reference_fit_blur_fine all_still_rooms, seeds 0,1,2, both readings.

00:20 on 12-31: stage 13 complete (ViT-B three seeds: shape 0.0870, raw 0.1777; ViT-S 0.1021, 0.1936).  Running: ours-S
16k seed 2, then taught and 1,600-token screens, mirrored scoring, ViT-B copy, fuller copy seeds.

02:30 on 12-31: stage 16 reading A in: ours-S 16k ahead of copy-S 8k on raw, shape, size in every seed pair; "matches" on all
photos, "beats" without shared scenes, so "matches".  Running: taught screen.

03:45 on 12-31: taught screen fails (shape 0.1049 against 0.1021).  Running: 1,600-token screen.

05:05 on 12-31: 1,600-token screen fails.  All three ViT-S screens failed; recipe unchanged.  Running: mirrored scoring
(reading B), then the ViT-B copy (about 9 h), fuller copy seeds; queue ends about 19:00.

05:35 on 12-31: reading B (mirrored) is "matches" too.  Running: ViT-B copy (three seeds, about 9 h), then fuller copy seeds.

07:55 on 12-31: ViT-B copy seed 0: shape 0.0801 (clean 0.0844), raw 0.1799 (clean 0.1886), against ours ViT-B three-seed
0.0870 / 0.1777.  Interim; seeds 1, 2 running.

08:50 on 12-31: stage 17 (second doubling of real rooms, about 8.2 GB, 389 rooms) drafted in PREREG and waiting for the owner's
word on the download.  Rendered scenes are used up (7 left).

08:29 on 12-31 (written as 10:25 by mistake): owner's new brief saved (overnight_20261229/BRIEF_20261231.md).  Download of unused ARKit rooms approved and
running on the 4080 (more_rooms_20261231, cap 9.5 GB).  Three read-only write-ups with agents (ARCHITECTURE.md, PRIOR_ART.md,
DEPTHPRO_AUDIT.md).  geometry.py (stage 18) and the paired-seed confirm.py are written and tested on the Mac; stage 18 and
19 registered before any result.  Sealed photos untouched.

about 08:35 on 12-31: stage 17 prepared and queued (376 new rooms, 8.09 GB, verified, lists built, preflight passed).  Reports from
three agents are in: ARCHITECTURE.md, PRIOR_ART.md, DEPTHPRO_AUDIT.md.  Stage 18 geometry measurement is running on the 4080.
Next on the GPU: ViT-B copy seed 1 (about 1 h 40 min left), then its seed 2, then profile, then stage 17.


about 08:45 on 12-31: stage 18 done: the shape-energy gap is not reproduced (rule 1) -> no challenger; edges carry 12 % of the real-room AbsRel gap and 50 % of the rendered one.
Stage 20 registered (decoder transplantation on frozen trunks, 2 x 2, 4,000 steps).  Queue: copy-B seed 1 (running) -> copy-B seed 2 -> profile -> stage 17 (ours,
copy) -> stage 20 (to be built) -> old fuller-copy seeds.

about 08:48 on 12-31: stage 20 queued after stage 17 (`remote/transplant.py`; trunk files made, hashes ours 284631d9..., copy ea9530ba...; four cells at 4,000 steps plus two rescorings).
Queue on the 4080 is now: copy-B seed 1 (running) -> rescoring -> copy-B seed 2 -> rescoring -> profile -> stage 17 (ours, copy, two rescorings) -> stage 20 -> old fuller-copy seeds.

09:19 on 12-31: briefs B and C received and saved.  Stage 21 (camera-aware RoPE in the last four blocks: p3, cc, p1, p4, then p2, p5) and stage 22 (talking-heads a1, differential a2) are registered
in PREREG and queued behind the running ViT-B copy job (before its seed 2): code `remote/camrope.py` (32 tests: every variant starts as the baseline), consistency tool `remote/consistency.py` (3 tests),
CPU preflights of p3, a2, p5 ran end to end (training, checkpoint, scoring) and were deleted.  Oracle-focal gate answered from stage 18 (no potential for our model).  Two agent reviews are in
(PRIOR_ART_PE.md, PRIOR_ART_ATTENTION.md).  Next: stage 21 results as they arrive; then dual-resolution and linear-attention registrations (brief B), JetViT-style conversion for the latter.

09:42 on 12-31: stage 23 (brief B: a local ViT-S 6 blocks at twice the token grid next to the MoGe-2 copy's global one; B tiles, C tiles with shared weights, D whole photo with linear attention) is
registered in PREREG before any run, built in `remote/dualres.py` (10 tests), preflighted on the 4080 CPU (loss, backward, predict, every parameter learns; preflight outputs deleted) and queued after
the stage 22 screens: three alignment jobs (plain linear, hybrid, exact class row; about 15 min each), then D, B, C.  Costs on the Mac CPU counters: B 46.6 M / 535 GFLOP, C 35.2 M / 535, D 46.6 M / 459
(copy 35.1 M / 351).  Stated before results: expected no screen pass (stage 18: fine band 7 % of shape energy; photos are 480 x 640, so the 2x grid is an upsampling).  The rooms lists
(merged_train_20261230, tilt_data_20261230) must stay on the 4080 until stages 21-23 have run.  A slip while editing PREREG replaced it by the new text only; restored from the last commit with the new section
appended (no line lost, checked: 563 + 31 lines, none deleted).

09:48 on 12-31: stage 24 (brief B phase 3, how the scale is found) registered before any run and queued between stage 22 and stage 23: the copy's seed-0 network is frozen except a new scale head
(h_cls control, h_pool, h_pool_k), `remote/scalehead.py` with 6 tests.  Motivation, observed on existing runs and written into ANALYSIS ("Scale or shape"): our scale error is lower than the copy's (real rooms,
camera guessed, +0.033 [+0.017, +0.048] in the copy's disfavour), the copy's shape is better (0.0880 against 0.0914 on real rooms), raw is level.  Also written: `scripts/screen_decision.py` (applies the registered rules of
stages 21-23), `scripts/camrope_gates.py` (final size of the zero-started gates), `scripts/size_decomposition.py`.  Queue now 117 jobs; the ViT-B copy seed 1 ends about 10:25, then stage 21 starts.

23:48 on 2027-01-01 (close of the 12-31 brief): the queue on the 4080 finished (126 of 126 jobs). Since the 09:48 entry above: stage 23 (B, C, D: none passes), stage 24 and 25 (no scale head explains our scale advantage), the ViT-B verdict (matches: raw -0.0116 [-0.0262, +0.0017], shape +0.0049, size -0.0223), stage 17 (more real rooms help neither design), stage 20 (frozen-trunk 2 x 2: the scale advantage needs our trunk and our decoder), stage 26 (ten times the copy's scale term: size 0.1613, shape 10.6 % worse; does not help), and the older fuller-copy seeds (ours matches the fuller copy too: raw -0.0176 [-0.0322, -0.0041]). Deliverables are in `../overnight_20261229/FINAL_REPORT.md`; figures refreshed. Cleanup: 4080 `tilt_data_20261230` and the Mac `size_20261229` working set deleted (ledger); kept on purpose: `merged_train_20261229/30` and `more_data_20261228` (the sealed ARKit photos; never opened). Nothing queued; the old study is still paused (processes 6736, 7265, 32551 untouched). The sealed confirmation set was not scored and stays unscored unless the owner says so.

09:45 on 2027-01-02 (brief D: loops, experts, coupled estimation; `../overnight_20261229/BRIEF_20270102_D_loops_experts_coupled.md`): same campaign folder as the 12-31 brief (no parallel source of truth).  Done: three literature files (`LIT_LOOPS.md`, `LIT_MOE.md`, `LIT_COUPLED.md`; each row says how much was read), stage 27 (looped and untied blocks, `remote/loops.py`, 28 tests) and stage 28 (coupled geometry, scale and camera, `remote/coupled.py`, 23 tests) registered in PREREG before any run, 34 jobs queued behind the 126 old ones (nine loop arms and eight coupled arms, each followed by its iteration scan), `remote/advance.py` (runs on the 4080, reads `advance_rules.json`, appends seeds 1 and 2 for a screen pass and ViT-B arms for a verified one, decisions in `rtx4080/advance/decisions.jsonl`), the queue now diagnoses a failed job and tries it once more when that can help, `remote/verify_rooms.py` gates the queue start.  Mistake of mine at the last close: I deleted `tilt_data_20261230` although the rooms lists every "rooms" run trains on name its frames; fetched again from the same public archive (3.59 GB, 9,240 frames; `manifests/tilt_refetch_20270102.json`), verified by `verify_rooms` (40,119 photos, counts and id hash equal the recorded ones), to be deleted after the last job of this brief that reads the lists.  The queue started at 09:36 with stage 27 arm lt2; watcher and an hourly check are running; the old study stays paused; the sealed sets are untouched.  Stage 29 (experts) is being written by an agent (`remote/experts.py`, not committed until reviewed).  Measured on the GPU machine (synthetic photos, contended): micro-batch 8 gives 62 ms per photo against 80 ms at micro-batch 2, two jobs at once give no gain; both left alone (one training at a time; the micro-batch enters the loss weighting).

