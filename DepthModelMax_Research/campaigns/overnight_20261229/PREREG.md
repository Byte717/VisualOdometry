# Overnight runs, 2026-12-29 (written 2026-12-28 about 23:30, before any of them started)

Owner's instruction: decide at each checkpoint, consulting the Opus agent and OpenCode.  Their plans:
`../why_20261228/reviews/PLAN_opus.md`, `PLAN_gpt63astra.md`, `PLAN_gpt62sol.md`.  All three: train the 12-layer design on
old and new photos first, then the MoGe-2 copy on the same photos; do not resume the 8-block study as it stands.

## Data
"all" = old training photos plus the new downloads, minus the confirmation set (`remote/train_more.py`).
ARKit 24,099 photos / 407 rooms; Hypersim 6,780 / 113 scenes.  Confirmation: 40 new ARKit rooms (2,000 photos) and 20
Hypersim scenes (1,200 photos) from buildings no earlier split used.  It may veto a finding, never rank candidates.
Every run: fresh DINOv2-S, batch 6 ARKit + 2 Hypersim, train.py defaults, seed 0 unless said.

## Stage 1 (queued now, starts when the diagnosis set ends)
| run | compared with | hypothesis | 
|---|---|---|
| detail12_all (8k) | detail12, old photos (0.234) | more rooms lower the error, mostly its size part |
| moge_s_all (8k) | moge_s, old photos (0.227); and detail12_all | the MoGe-2 copy gains too; the comparison on equal data |
| detail12_all16k | detail12_all | four times the photos need more than 8,000 steps |

## Rules (fixed before results)
- Score: mean of arkit_dev and hypersim_dev raw AbsRel, camera unknown.  Report raw, shape and size error, with a
  scene-paired bootstrap interval.  NYU, iBims, DIODE never choose.
- A change "helps": raw 5 % better with both sets better; "shape gain": shape 8 % better on both with raw not worse.
- Which photos later runs train on (a choice of pool, not a claim): all, unless raw is not better overall or either set is
  more than 2 % worse.
- Ours against the MoGe-2 copy on equal photos: "beats" if the raw difference (ours minus copy) has its 95 % interval
  below zero; "matches" if the interval's upper end is below +0.011 (5 % of 0.227); otherwise behind or not told apart.
  Either verdict needs seeds 1 of both, and the confirmation set agreeing in direction.
- One seed is a screen, not a result.

## Stage 2 (added 2026-12-28 23:50, after `detail_patches`, before stage 1 had started)
| run | compared with | hypothesis |
|---|---|---|
| detail12_patches_all (8k) | detail12_all | the MoGe-like loss keeps its gain on 12 blocks: shape about 5 % better, raw about 3 % |

Why: on 8 blocks it gave raw -4 % and shape -7 % on both sets (a signal under the bars); all three plans port it on such a
signal.  Runs after `moge_s_all`, before the 16,000-step run.  If stage 1 says to train on the old photos, it uses those.

## Amendment (2026-12-29 00:17, before `moge_s_all` had started): the bar is the copy read its best way
The copy's own weights, read through the fitted camera readout (`reference_fit`), score 0.217 against 0.227 with its own
readout (no ground truth used by either).  Ours is therefore compared with whichever readout scores lower for the copy,
for the old photos and for all photos (`reference_fit_all`, added after `moge_s_all`).

## Stage 3 (written 2026-12-29 01:28, before any overnight run had started)
W5: MoGe-2's own network with our simple loss scores 0.239 against 0.217 with its loss, and our design (0.234) is at least
as good as that network under the same loss.  Advice: `../why_20261228/reviews/ADVICE_*.md`.

`detail12_moge5` = detail12's network and loss, plus 5 x MoGe-2's global, patch and (rendered only) edge terms, called as
the copy calls them, one photo at a time, on the predicted relative depth unprojected with the TRUE camera.  No normal
term (from points it pulled 6.5 x as hard as our terms per pixel).  Measured pull of the global term at weight 5 on
16 x 16 blocks: 1.6 x our terms (trained detail12, real photos).
`detail12_moge5_split` = the same with our own size and shape apart (shape 0.5, size 1 estimated + 0.5 true camera).

Order (replaces stages 1 and 2; `detail12_patches_all` dropped: its terms are a subset of these):
| # | run | photos | compared with | hypothesis |
|---|---|---|---|---|
| 1 | detail12_moge5 | old | detail12 0.234; reference_fit 0.217 | the loss closes most of the gap: shape 10 % better |
| 2 | detail12_all | all | detail12 0.234 | more rooms lower the error |
| 3 | detail12_moge5_split | old | detail12_moge5 | size apart adds shape or size accuracy |
| 4 | moge_s_all, reference_fit_all | all | moge_s / reference_fit, old | the bar on equal photos |
| 5 | detail12_moge5_all | all | reference_fit_all, detail12_all | the best loss, on the pool rule 2 chooses |
| 6 | detail12_all16k | all | detail12_all | 8,000 steps are too few for this much data |

Rules as above.  "Beats" the copy: ours minus the copy (lower readout), raw, 95 % scene interval below zero; "matches":
its upper end below +0.011.  Seeds 1 of both, and the confirmation set, are needed for either claim.

## Test A (written 03:36, before it ran): one size constant per model
On 2 photos of each newly downloaded ARKit room (unseen by the old-photo models, confirmation rooms excluded), for
detail12_moge5, detail12, detail_vitb and the copy (better readout): mean signed log size offset per room, and the
constant that minimises raw AbsRel there, applied unchanged to development.  Report every model with and without it.
Our design's offset is "real" at 0.04 or more, "chance" under 0.02 (Opus).  A calibrated score is a separate protocol:
compare calibrated with calibrated only.  The confirmation set may veto.
## Test B: the grey border
Development photos at 0.8 on the grey canvas.  If the size offset moves by 0.04 or more, train the chosen loss with no
zoom-out padding (`--zoom-min 1.0`); otherwise drop the idea.

## Stage 4 (written 03:47, after `detail12_moge5` and Tests A and B; before `detail12_all` had a result)
Advice: `../why_20261228/reviews/NEXT_*.md`.  Dropped: `detail12_moge5_split` (2 of 3 reviewers), `detail12_all16k`
(all three, as an unconditional run), training without grey borders (Test B: our size moves by -0.01 on real photos).
Queue: detail12_moge5_all, moge_s_all, reference_fit_all, detail12_moge5_rel, moge_s_all seed 1 and its rescore.  Our
seed 1 goes in once the leading recipe is known.  If the data rule says old photos, `rel` runs on old photos and the
copy's seed runs are dropped or moved to old photos.

`detail12_moge5_rel`: the field's mean takes the gradient of |predicted / true - 1| (the score) in place of the metric
term's log error.  Hypothesis: the size offset on close real photos falls.  Control `detail12_moge5` on the same photos.
Adopt if dev raw improves by 0.003 or more, the signed size bias under 1 m moves 0.05 or more towards zero, and neither
ARKit photos over 1 m nor Hypersim get more than 2 % worse.

## Finding (04:14), and Test C written before it ran
On NYU (diagnostic only) our focal guess is 0.24-0.27 too long in log terms (copy 0.10-0.12); on DIODE (narrow lens)
every model, the copy included, is about 0.33-0.36 too short.  With the camera given, NYU raw is level with the copy.
Development uses the training cameras, so it cannot see this.
Test C (inference only, development photos, `remote/camera.py`): guessed focal length after blurring, after a 1.3x
centre cut, and at 0.8 on the grey canvas.  Hypothesis (H-blur): our focal head reads resampling blur as a long lens,
so blur alone raises our guess.  Supported if blur raises it by 0.05 or more.  NYU is never used to choose a fix.

## Stage 5 (written 04:27, after Test C; before either run below started)
Cause found in the data preparation (`frames.fit`): upright ARKit photos (57 % of real training photos, fx/W 1.11
against 0.83) were cut to landscape and enlarged 1.33x, so in training a soft photo is a long lens.
Advice: `../why_20261228/reviews/CAMERA_*.md`.
Screens, plain loss, all photos, 8,000 steps, control `detail12_all` (same photos and augmentation draws):
`detail12_blur` (75 % of training photos shrunk to 0.35-0.9 and enlarged, random filters; `variants_twelve.soften`) and
`detail12_metric` (depth not multiplied by the guessed focal).
Adopt either if on development: raw and shape are each no more than 2 % worse than the control; Gaussian blur, never
trained on, changes predicted size by less than 0.03 (log, mean of the two sets); and raw on Gaussian-blurred photos is
lower than the control's.  If both pass, the lower raw on blurred photos.  An adopted augmentation is given to the
MoGe-2 copy as well before any comparison with it.  NYU and DIODE are reported, never used to choose.
Dropped: `detail12_moge5_rel` (the size offset it was for has nearly gone, and it tunes only our model to the score).

## Stage 5, amendment (written 05:18; `detail12_moge5_all` is in, no camera run has started)
The recipe rule picks MoGe-2's terms (shape 10 % better than the plain loss on the same photos, raw 6.6 % better).  So the
blur screen is run on the recipe, `detail12_moge5_blur` against `detail12_moge5_all`, with the same three conditions.  The
`detail12_metric` screen stays on the plain loss against `detail12_all`.  If blur passes, the copy is trained with the
same blur (`moge_s_blur`) before any verdict, and both get seed 1.

## Stage 6: how the verdict is reached (written 07:22; before the blur result and before any seed-1 run)
Reviews: `../why_20261228/reviews/VERDICT_*.md`.
1. Recipe: with blur if `detail12_moge5_blur` passes the stage-5 gate, otherwise without (metric depth only if its screen
   passes and then also passes with MoGe-2's terms).  The copy is trained with the same augmentation.
2. Paired runs, same seed = same photos and augmentation draws: seeds 0 and 1 of both, then seed 2.
3. Copy readout per seed: whichever of its own and the fitted one has the lower development raw.
4. Difference = raw AbsRel, ours minus copy, camera guessed, averaged over seeds photo by photo (rooms are not counted
   once per seed); interval by resampling rooms and scenes within each set.  "Beats": upper end below 0.  "Matches":
   upper end below +0.011, and each seed's own difference below that bound too.  The limit does not move; if the interval
   crosses it the result is "level, not proven within 5 %".  Shape and size are reported next to it.
5. The confirmation set is scored once, after the development verdict is written down, as a veto only
   (`remote/confirm.py`); no retuning or second candidate after it.  NYU, iBims and DIODE are reported beside every
   verdict and never used to choose.
Not building: the copy's point-map-then-solve camera (all three reviewers).  Edge or shape changes are screened after the
repeat runs, one at a time against the chosen recipe.

## Checkpoint 8 (written %H:%M; seeds 0 and 1 known, no seed-2 result, no averaged weights yet)
Reviews: `../why_20261228/reviews/SWING_*.md` (all three agreed on the first three points).

**Amendments to stage 6**
1. The confirmation set is held, not scored after this verdict: there is no positive claim for it to veto, and it is the
   only untouched set.  It is scored once, for the first recipe that earns "matches" or "beats" under a rule registered
   before its runs.  (Stage 6 said to score it once the verdict was written; this needs the owner's agreement to undo.)
2. Seed 1's difference (+0.025) already rules out "matches" and "beats" for this recipe.  The seed-2 pair still runs and
   the verdict is written as registered; the difference under each fixed copy readout is reported beside it.
3. Correction: photos, crops and zoom are matched between the two models by seed; the random blur draws are not (they
   come from the global generator, which building the model advances differently).

**Stage 7: averaged weights** (screen; changes no earlier verdict)
Each run trains once and is scored twice: its last weights (control) and a running average of them
(decay min(0.999, (1+step)/(10+step))).  Runs: ours seeds 3, 4; copy seeds 2, 3 (both readouts, lower per seed).
Adopt the averaged weights for both models in later protocols only if, for each model over its runs, mean development raw
is not higher than with the last weights and mean shape is not more than 2 % worse.  The spread over seeds of raw and of
signed size is reported for both, with no threshold: two runs cannot establish it.

**Stage 7b: longer training** (screen, our model only)
`detail12_moge5_blur` for 16,000 steps, seeds 0 and 1, against its 8,000-step seeds 0 and 1 (last weights).  "Longer
helps" if shape is at least 8 % better on both development sets (seed means) with mean raw not worse.  No verdict against
the copy comes from this (the copy trained 8,000 steps); if it helps, the copy gets the same length first.

**Ranking later candidates** (from all three reviews): shape on paired seeds; raw only as a guard, and a raw or size claim
needs at least three paired seeds, shown with their range.

The paused recurrent-depth study is left as arranged: it resumes when this queue ends.  Two reviewers would keep it
paused (old photo set, 8-block base); it is the only test queued of looping and JEPA.

## Stage 8: the size round (written %H:%M; seeds 0-2 known and explored; no seed-3 and no still-view result)
Reviews: `../why_20261228/reviews/SIZE_*.md`.  Measured (Opus, checked by the lead on a Mac copy): the lean to "too
big" is mostly our focal head guessing 5-6 % long on photos as they are (with the camera given the size is unbiased on
training photos).  Training zooms 0.8-1.25, so no photo is ever exactly as it is and every zoom-out has a grey border; a
3-pixel grey margin on a test photo moves our size by -0.06 to -0.07 (log).

**8a. Centring** (`remote/centre.py`, after training, both models): size and focal constants from 2 photos per training
room, as they are.  A separate protocol, "centred", reported beside the stage-6 verdict and never in place of it.
Keep it as a standard step if on runs not yet seen (ours seed 3, then every later run) centred raw is lower than
uncentred and camera-given raw is no more than 2 % worse.  The copy gets the same, both readouts, lower per seed.

**8b. Still views** (`--still 0.5`: half of the training photos are taken as they are, so without zoom or border; same
photos, crops and colour draws otherwise).  Ours seeds 0-2 against the same seeds without it, both uncentred.  Adopt if
the 3-pixel margin moves size by less than 0.02 in every seed, mean raw is at least 5 % lower with both sets better,
and shape and camera-given raw are each no more than 2 % worse.  If adopted, the copy gets the same photos (seeds 0-2)
before any comparison with it.

**Amendments** (before any result they affect)
- Stage 7 (averaged weights): its pairs are every later run that keeps the average; our seed 4 and the copy's seed 3 are
  dropped from the queue.
- Stage 7b (16,000 steps): the two runs use whichever recipe 8b picks, against 8,000-step runs of that recipe.
Not run: a per-photo size loss (two reviewers) and other size heads; Opus measured that the log-symmetric loss is not a
cause and that attention, spatial and multi-layer readouts on frozen features give no consistent gain.

**How 8b is applied** (17:35, before any still-view result): `remote/gate_still.py` measures the margin on every third
development photo (both sets pooled) and takes raw, shape and camera-given raw as means over seeds 0-2.  The queue:
centring of our seed 3 and of seeds 0-2 of both models; ours with still views, seeds 0-2, each also centred; the check;
then, if adopted, the copy with still views (seeds 0-2, both readouts, averaged and centred) and ours at 16,000 steps
with still views (seeds 0 and 1), otherwise ours at 16,000 steps as before.

## Stage 9: untouched photos carried forward (written 21:49, after 8b's result; before any copy run with them and any 16,000-step run with them)
8b stands: **not adopted** (margin 0.021 / 0.019 / 0.022 against 0.020).  The owner decided, on the lead's advice, to
carry `--still 0.5` forward anyway.  It is a choice made after seeing the result and is reported as such; both OpenCode
reviewers had advised keeping the old recipe on a failed check.
- Runs: the MoGe-2 copy with still views, seeds 0-2 (own and fitted readout, averaged weights, centred); then ours at
  16,000 steps with still views, seeds 0 and 1.  The old-recipe 16,000-step run started at 21:31 is stopped unscored.
- Ours (still views, seeds 0-2, already seen) against the copy (still views, fresh): the rules of stage 6, lower copy
  readout per seed.  Because ours was seen before this comparison was fixed, its verdict cannot open the confirmation set.
- 16,000 steps: stage 7b's rule, against our 8,000-step still-view seeds 0 and 1.

## Stage 10: the encoder's learning rate (written 22:00, before either run)
Never varied so far (1e-5).  `detail12_moge5_blur --still 0.5`, seed 0, 8,000 steps, at 3e-5 and at 1e-4; queued after
stage 9's runs.  Reference: our seven 8,000-step all-photo runs, shape 0.1070 (ARKit 0.0912, Hypersim 0.1228; spread 0.0010).
A rate passes this one-seed screen if development shape is at least 4 % lower (at most 0.1027), neither set's shape is
more than 2 % worse than its reference, and raw is at most 0.200.  A rate that passes is run on seeds 1 and 2 before it
is used; it is then used for the copy too.

## Stage 11: more rendered rooms (written 23:05 on 12-29, before the run; the download is under way)
The 93 rooms added earlier used up every rendered scene with an ordinary camera.  Scenes with tilted lenses are now
converted to ordinary views (`remote/tilt_data.py`; checked against the renderer's 3-D points on five scenes, one with a
sheared pose: under 0.45 px, depth 0.02 %).  159 scenes are eligible (none shares a building with a development or
confirmation scene; views narrower than focal 900 at 640 wide are dropped).  Both sources keep their share of a batch
(6 ARKit + 2 Hypersim) and runs keep 8,000 steps, so only the rendered rooms' variety changes.
Run: `detail12_moge5_blur --still 0.5`, seed 0, on the combined list (`remote/train_tilt.py`).
Reference (our still-view seeds 0-2): ARKit shape 0.0913, Hypersim shape 0.1227, raw 0.1911.
One-seed screen: passes if Hypersim development shape is at most 0.1178 (4 % lower), ARKit shape at most 0.0931 (2 %
worse) and raw at most 0.1949 (2 % worse).  If it passes, seeds 1 and 2 are run; it is adopted if their three-seed means
meet the same limits, and then the MoGe-2 copy is trained on the same list before any comparison between the two.
Scene size on rendered rooms (reference 0.115, spread 0.011) is reported, and alone cannot pass or fail it.

Queue order changed tonight to put the quick tests first: stage 10, stage 11, 16,000 steps, then the copy's seeds 1 and
2.  No rule of stages 9 or 10 changes with the order.

Stage 11, as prepared (written before the run): 154 scenes and 9,240 frames arrived (five skipped for a frame with no
depth within 20 m), so the rendered list is 16,020 photos in 267 rooms, up from 6,780 in 113.  Views: scene median focal
556-743 at 640 wide; one frame at 305 (a strongly sheared pose, verified to 0.1 px).

## Stage 10, result and amendment (written 01:02 on 12-30, before the 3e-6 run)
3e-5, seed 0: shape 0.1178 (ARKit 0.0990, Hypersim 0.1366), raw 0.2052.  Fails: shape 10 % worse than the reference 0.1070,
both sets, raw over 0.200.
Amendment: the 1e-4 run was stopped after about half a minute, before any score, because the step upward already fails by
ten times the seed spread.  In its place 3e-6 (a third of the usual rate) runs, seed 0, after the stage 11 run, under the
same pass rule (shape at most 0.1027, neither set 2 % worse, raw at most 0.200; a pass is repeated on seeds 1 and 2).

## Stage 11, one-seed result (written 02:06 on 12-30, before seeds 1 and 2 and before any MoGe-2 run on these rooms)
Seed 0 passes: Hypersim shape 0.1118 (limit 0.1178; reference 0.1227), ARKit shape 0.0925 (limit 0.0931), raw 0.1868
(limit 0.1949).  Both sources' scene size barely moved.  Diagnostic only: NYU rose from 0.132 to 0.142.
Seeds 1 and 2 are queued; the adoption rule is as registered.  The MoGe-2 copy on the same list, seed 0, is queued after
them whatever they show (it cannot affect adoption).  If the rooms are adopted, the copy's seeds 1 and 2 follow, and the
two are compared by stage 6's rules with the copy's lower readout in each seed; until then one seed is provisional.

## Stage 10, closed (03:07 on 12-30)
3e-6, seed 0: shape 0.1074 (ARKit 0.0930, Hypersim 0.1217), raw 0.1891.  Fails (shape at most 0.1027 needed; no change).
The usual 1e-5 stays: faster is clearly worse, slower changes nothing.

## Stage 11, result (written 05:13 on 12-30): the rooms are adopted
Three-seed means: Hypersim shape 0.1128 (limit 0.1178; before 0.1227), ARKit shape 0.0914 (limit 0.0931; before 0.0913),
raw 0.1936 (limit 0.1949; before 0.1911).  All three met.  The gain is in shape, on rendered rooms; raw and scene size
did not improve.

## Stage 12: 16,000 steps, on the rooms list (written 05:13, before either run)
The two 16,000-step runs registered in stages 7b and 9 use the adopted list (`remote/train_tilt.py`), still views, seeds
0 and 1, and are compared with the rooms' 8,000-step seeds 0 and 1 by stage 7b's rule (shape at least 8 % better on both
development sets, mean raw not worse).  Their centred re-scorings are dropped: with still views centring changed nothing
(seed 0: 0.1878 against 0.1866).

## Stage 13: how much a bigger encoder buys (written 05:13, before the run)
`detail12_moge5_blur_vitb` (`remote/vitb.py`): our model on DINOv2-B, 87.8 M parameters against 22.9 M; decoder, losses,
data, steps and learning rates unchanged.  Rooms list, still views, seed 0, 8,000 steps.  Weights already on the machine.
Reference (rooms seeds 0-2): shape 0.1021 (ARKit 0.0914, Hypersim 0.1128), raw 0.1936.  One-seed screen: the encoder is
taken to be a real limit if shape is at most 0.0980 (4 % lower), neither set 2 % worse, raw at most 0.1975; a pass is
repeated on seeds 1 and 2.  This is not a candidate for the smaller-than-MoGe-2 goal (the copy has 35.1 M): it measures
what a bigger model would buy, which the owner asked about.

Queue order after the MoGe-2 copy's seed 0 on the rooms: stage 12, stage 13, the copy's rooms seeds 1 and 2 (stage 11),
then the old-list copy's seeds 1 and 2 (stage 9).

## Owner's decision (09:13 on 12-30)
The old-list copy's seeds 1 and 2 (stage 9) are dropped from the queue: the rooms list has replaced that recipe.  Stage
9's three-seed comparison is therefore not completed; its seed 0 stands as one seed.  The paused recurrent-depth study is
kept paused and no longer resumes by itself when this queue ends.

## Amendment (10:27 on 12-30, after seeing stage 12 seed 0): the rendered development set
Two of its five scenes (ai_008_003, ai_037_008; 120 of its 300 photos) are in buildings that also give training scenes:
the first Hypersim split chose by scene, not by building.  The ARKit set is clean (30 visits, none trained on).  From now
on a two-set or rendered verdict must hold on every photo AND without those two scenes (`remote/clean_dev.py`), so the
change can only make a pass harder.  No Hypersim building is left unused, so a new clean set cannot be downloaded.
Read without the two scenes: old list, the copy's shape lead over ours disappears (0.104 vs 0.107 -> 0.110 vs 0.111);
stage 11 (more rooms) still holds (ours 0.111 -> 0.104).

## Stage 14: MoGe-2's finest patch loss (registered before any result)
Defect, found in an audit: both designs take the shape losses on every second pixel, where a level-64 patch holds at most
29 points of a surface facing the camera and the loss needs 32.  On smooth wrong surfaces the term is 0.00000-0.00002
there and 0.00002-0.0006 on every pixel.  It was silent in our design and in the MoGe-2 copy alike, so neither had it,
and the copy did not have all of MoGe-2's losses.
Change: `detail12_moge5_blur_fine` and `moge_s_blur_fine` (`remote/fine.py`) add that one level on every pixel for
rendered photos.  Everything else is the rooms recipe, 8,000 steps, seed 0.
Expected: a small effect or none; the term is a few percent of the coarser patch terms.
Screen, one seed, each against its own design's rooms seed 0 (ours 0.1022, copy 0.0995 shape; the copy's read-out is the
lower one): passes if shape, the mean of the two sets, is at least 3 % lower, neither set's shape is 2 % worse, and raw is
not more than 3 % worse, on every photo and without the two scenes.  Pass: seeds 1 and 2.  Fail: recorded as no effect we
can detect, and the recipe stays as it is.

## Stage 15: the same comparison one size up (registered before any copy run at that size)
Owner on 12-30: "Make a same-encoder-size MoGe-2 copy and queue it after the repeats", "get a winner, consult everyone".
`moge_b_blur` (`remote/copyb.py`): the released ViT-B settings, 104.7 M, from DINOv2-B; losses, loss grid, data, steps and
learning rates as the ViT-S copy; seeds 0-2, read through its own and the fitted read-out.  Against
`detail12_moge5_blur_vitb` seeds 0-2 (87.8 M, 84 % of it).
Judged by stage 6's rules (`remote/verdict.py --margin-share 0.05`): the copy's lower read-out per seed; "beats" if the raw
interval by room and scene lies wholly below zero and every seed is below zero; "matches" if its upper end and every seed
are below 5 % of the copy's mean raw.  The word must hold on every development photo AND without the two scenes that share
a building with training.  Shape is reported the same way.
The same two readings, by the same rule, apply to stage 11's ViT-S comparison (ours on the rooms against the copy's rooms
seeds 0-2), written before the copy's seeds 1 and 2 have finished.
A win is only announced after the sealed confirmation photos, opened once and only on the owner's word, agree.
Not equal between the two designs, and to be said with any win: our recipe was chosen on these development photos and the
copy's was not tuned; on real photos the copy has MoGe-2's LiDAR term set.

## Stage 16: advice from four reviewers (written 13:48 on 12-30; copy-S seed 1 still training, its seeds 1 and 2 unseen)
Owner: "get a winner, consult everyone".  Reviewers, independently: GPT-6.3-astra, GPT-6.2-sol-pro, Claude Opus (5.6),
Claude Opus 5.5.

**Primary comparison (unchanged, now named):** our ViT-S on the rooms list, seeds 0-2, against the ViT-S copy on the rooms
list, seeds 0-2: 8,000 steps, last weights, camera guessed, raw, the copy's lower read-out per seed, on every development
photo AND without the two scenes that share a building with training.

**"beats" is made stricter** (stages 11 and 15): besides the registered interval and every seed below zero, a t-interval
over rooms and scenes (Welch, the real and rendered sets weighted equally) must lie wholly below zero.  An interval that
also resamples seeds is reported beside.  Shape and size are quoted next to every raw figure; "better" without a
qualifier needs shape to be no more than 2 % worse as well, otherwise the claim is "lower raw error".

**Secondary readings** (reported beside; chosen after seeing some of our results; cannot open the sealed photos):
- A, equal training time: ours at 16,000 steps, seeds 0-2 (0 and 1 already seen), against the copy at 8,000 steps, seeds
  0-2.  A run of ours takes 7,048 and 7,085 s, the copy's 6,986 s: equal within 2 %.  Same rules.
- B, mirrored scoring (`remote/flip.py`): every run of both designs scored with each photo and its mirror image, log
  depths averaged; the copy takes its better of mirrored or plain per seed.  Chosen after a check on 120 development
  photos with older runs (ours raw -2.5 % and -2.9 %, copy 0 %).  Ours then costs 178 GFLOP against the copy's 351.

**Screens of our ViT-S** (seed 0, rooms list, still views, 8,000 steps), each against the three-seed means of ours on the
rooms (shape 0.1021, ARKit 0.0914, Hypersim 0.1128, raw 0.1936; without the shared scenes Hypersim 0.1172, raw 0.1935),
on both readings.  A pass runs seeds 1 and 2 and is then judged against the copy by the primary rules, labelled as
screened on development photos.
- `detail12_moge5_blur_taught` (`remote/distil.py`): taught by our ViT-B run (seed 0), shape only, weight 0.5.  Pass: shape
  at least 4 % lower, neither set 2 % worse, raw at most 3 % worse.  Any win from it is stated as "taught by our larger
  model"; a claim about the design needs the copy taught the same way.
- `detail12_moge5_blur_1600` (`remote/tokens.py`): 1,600 image tokens instead of 1,200.  Pass: shape at least 3 % lower,
  neither set 2 % worse, raw at most 3 % worse.
Not taken up: a wider decoder (a different 24.3 M decoder gave nothing), taps 2,6,9,12, room cycling, loss and camera-head
changes, training-photo size calibration, the copy at 16,000 steps (only if reading A wins and the owner wants it).

**Before the sealed photos are opened:** all six runs of the primary comparison in one command, seeds averaged photo by
photo; the win is vetoed if the mean raw difference (ours minus copy) is zero or above.

**Queue:** these run after our ViT-B seeds 1 and 2 and before the ViT-B copy, which still follows the repeats.

## Stage 14, addendum (20:45 on 12-30: both screens seen; no seed 1 or 2 with the loss has run)
Both screens fail on shape, so no recipe changes.  The copy's raw error did fall, 0.2096 to 0.2042 on seed 0 (the copy's
three rooms seeds span 0.208-0.211), and the loss is one of MoGe-2's own, so for fairness `moge_s_blur_fine` seeds 1 and 2
are run at the END of the queue and stage 11's comparison is also reported against that fuller copy, by the same rules.
The registered verdict is not replaced; if this reading is worse than "matches", that is said with every claim.

## Stage 17 (PROPOSED 08:50 on 12-31; nothing downloaded or queued; waits for the owner's word on the download)
Question: does a second doubling of real rooms help, for both designs?  It is the data slope the full-scale decision needs.
What the records say: 47 -> 407 ARKit rooms (stage 1, run 2) took ARKit shape error 0.272 -> 0.221 and was the largest single
gain of the campaign; 113 -> 267 rendered scenes (stage 11) moved rendered shape 0.1227 -> 0.1128 and left ARKit at 0.0913
-> 0.0914.  Rendered scenes are used up: 7 eligible scenes remain (1 ordinary camera, 5 tilted, 1 other), so only real
rooms can grow.
Supply (counted from the listings already on the 4080, no network): 389 unused ARKit visits (947 videos; the same
rule as before, one video per visit), outside the 150 visits another study holds out, outside every development and
confirmation room.  Cost, from the measured fetch of 400 visits (8.45 GB, 19,450 photos, 6 failures, 11 minutes): about
8.2 GB and about 19,000 photos; rooms 407 -> about 790, ARKit photos 24,099 -> about 43,000.  Disk free 891 GB; the new
folder is deleted after the last run that reads it (ledger entry in manifests).
Change to code: `remote/more_data.py` reads the "already used" list only from the first download, so run again it would
pick the same 400; a new `--skip` option (or a copy named for this round) must also exclude `more_data_20261228`.  Under
`remote/`, so the training runs' code fingerprint is unchanged.
Run 1: `detail12_moge5_blur --still 0.5`, seed 0, rooms list plus the new ARKit rooms, 8,000 steps, same batch (6 ARKit + 2
rendered).  Reference (our rooms seeds 0-2): ARKit shape 0.0914, Hypersim shape 0.1128, raw 0.1936.  One-seed screen: passes
if ARKit development shape is at most 0.0877 (4 % lower), Hypersim shape at most 0.1151 (2 % worse) and raw at most 0.1975
(2 % worse).  A pass runs seeds 1 and 2; the list is adopted if their three-seed means meet the same limits.  Then the
MoGe-2 copy trains on the same list, seeds 0-2, and the two are compared by stage 6's rules (margin 5 % of the copy's raw,
all photos and without the two shared rendered scenes; "beats" needs the bootstrap and t-intervals below zero and every
seed below zero).  A fail is reported as a fail, with no repeat.
Cost after the current queue ends (about 17:25): ours 3 h at three seeds, copy 6 h at three seeds, so about 02:30 on 1-1
if all pass; one hour if the screen fails.
Not tested by this round: scene size on the rooms (reported, cannot pass or fail), the confirmation photos (stay sealed).

## Stage 17, amendments from the owner's brief of 12-31 (`BRIEF_20261231.md`; written 10:25, the download is running, no run on it started)
The owner approved the download.  Added: (a) the MoGe-2 copy's seed 0 on the larger list runs whatever our screen shows, so
that "does more scene variety help both designs" has a copy reading at all; seeds 1 and 2 of both follow only on a pass
(rules above unchanged); (b) the primary comparison keeps the sampling protocol (batch 6 real + 2 rendered, still views
0.5) and 8,000 steps, so the number of photos shown (64,000) is equal across lists; reported next to it: the share of the
list that is shown at least once (64,000 draws from about 43,000 real + 16,000 rendered photos instead of 24,000 + 16,000),
wall-clock minutes per run, and the steps/minute; (c) equal steps and equal training time coincide here (same network,
same steps), so no second reading.  The fetch yields fewer rooms than listed if videos fail; the count that arrives is
what is reported.

## Stage 18: where does our relative geometry lose? (written 10:25 on 12-31, before any run of `remote/geometry.py`)
Question.  Our model ties or beats the MoGe-2 copy on raw error but the copy is about 3 % ahead on scale-aligned error
("shape", stage 11), and about 8 % ahead at ViT-B (0.0801 against 0.0870; copy seed 0 only so far).  Which part of the
error carries that gap?  Measurement only; no training.  Runs scored (development photos, last weights, inference):
ours rooms seeds 0-2 (`detail12_moge5_blur_all_still_rooms[_s1,_s2]__long`), the copy's fitted readout
(`reference_fit_blur_all_still_rooms[_s1,_s2]__long`) and its own readout (`moge_s_blur_all_still_rooms[_s1,_s2]__long`),
the per-seed readout being the one with the lower raw error, as in the verdict; later the ViT-B pair.  Photos matched by id.
Quantities (definitions in the file's docstring): log error e = log(prediction) - log(truth); its energy mean(e^2) split
exactly into global (the size of the whole scene), coarse (80 x 80 px cells), mid (20 x 20 px) and fine (below 20 px);
scale-aligned error on true-depth jumps (|log depth step| > 0.1, grown 2 px) and on smooth pixels; jump F1 within 2 px;
five distance strata; scale-aligned error after averaging to 20 px cells; the camera-given reading (oracle focal) next to
the camera-guessed one; the oracle global scale is the scale-aligned reading.
Gap.  For each set (real, rendered): T = energy(ours) - energy(copy) summed over coarse + mid + fine, camera guessed, seeds
averaged per photo, scenes resampled for a 95 % interval (`geometry --compare`).  Fine share f = (fine part of T) / T,
with the two sets' T and fine parts added.
Decision, fixed now:
 1. The gap is "reproduced" if T > 0 in both sets with each interval above zero.  If not, the shape gap in scale-aligned
    AbsRel is not visible in log-error energy, the challenger is not trained, and the single next experiment is chosen and
    registered separately before it runs.
 2. If reproduced and f >= 0.5 and the relative excess of ours over the copy in scale-aligned AbsRel on boundary pixels
    exceeds that on smooth pixels by at least 3 points (e.g. +9 % against +6 %): fine detail is "demonstrably missing":
    the constrained-detail challenger (stage 19) is built and screened.
 3. If reproduced and f < 0.5, or f >= 0.5 without the boundary excess: the gap is mostly coarse or non-edge: the
    challenger is not trained.  The single experiment is the decoder transplantation (our decoder on the copy's trunk
    features and the copy's decoder on ours, through a trained linear adapter, short runs), unless the numbers point
    elsewhere; then it is registered before it runs.
 4. Reading the rest (stated now, not a test): if the share of the gap that survives at 20 px cells is at least 70 % of
    the full-resolution gap, the loss is in coarse geometry.  If the ViT-B pair shows the same band shares as the ViT-S pair,
    a larger encoder does not remove the cause (so it is not encoder capacity).  If the camera-given gap equals the
    camera-guessed gap, focal guessing is not the cause.  Supervision effects are read from runs already made (ours with
    MoGe-style losses against ours with the plain loss, the copy with our simple loss against its own: stage 3 to 5 records),
    not repeated.

## Stage 19 (conditional on Stage 18, point 2): constrained hierarchical detail decoding (thresholds fixed now)
Arms, same seed 0, rooms list (or the larger list if stage 17 adopted it first, all three on the same one), 8,000 steps,
same batch, losses and photos: A = `detail12_moge5_blur` (the baseline, already run: three-seed means ARKit shape 0.0914,
Hypersim 0.1128, raw 0.1936); B = A plus a fine branch, unconstrained residual R; C = B with R made zero-mean inside every
coarse cell.  log depth = s + G + R.  B and C must have identical parameter counts and inputs (checked in a test); the
constraint is a parameter-free subtraction.  Screen for C, against A's three-seed means: shape at least 5 % lower, raw at
most 2 % worse (<= 0.1975), neither set's shape more than 2 % worse; and the constraint is credited only if C's shape is at
least 2 % lower than B's.  Size limits: at most 25 M parameters and 110 GFLOP at 640 x 480 by `remote/cost.py`'s protocol.
A pass runs seeds 1 and 2 of C (and of B if B passes the A comparison), then the copy comparison uses the stage 6 verdict
unchanged.  Numerical checks before any run: zero cell means to 1e-6, the sum rebuilds log depth, the gradient is finite and
reaches the fine branch.  A fail is reported as a fail, with no repeat.

GPU hours, whole brief beyond the queue: stage 17 about 3 h (ours seed 0, copy seed 0 about 2 h) up to 9 h with repeats;
stage 18 well under 1 h; stage 19 about 2 h for the screen, up to about 6 h with repeats; the transplantation (if chosen)
about 4 h; latency and memory profile about 0.5 h at an idle GPU.  Budget: about 24 h.

Stage 18, clarification (10:50, before the full run; written after a six-photo smoke test of `geometry.py` on two models, which
only showed that it runs: the first six real photos have no true depth jump above 0.1, so the boundary measures are empty
for them, and on six rendered photos the jump F1 was 0.07 for ours and 0.35 for the copy, which I take as a reason to measure
it properly, not as a result).  Point 2's boundary condition is evaluated on the photos that have true jumps.  If fewer than
5 % of the real development photos have any, it is evaluated on the rendered set alone, and the report says so.

Erratum (08:35 on 12-31): the clock times I wrote in the stage 17 header (08:50), its amendments (10:25), stages 18 and 19 (10:25)
and the stage 18 clarification (10:50) were wrong.  The commits (git log) are stage 17 at 08:14, stages 18 and 19 and the
amendments at 08:29; the clarification was appended at about 08:27, before the full run's first output (08:30).  Nothing
else in them changes.  Every one of them was written before the result it covers.

Stage 17, as prepared (about 08:35 on 12-31; before any run on the larger list).  Download finished at 8.09 GB (estimate 8.2, cap 9.5):
376 rooms and 18,497 photos arrived, 13 videos failed ("no stamp has both the photo and the depth"; the first round had 6 of 400).
`rooms2.py --verify` passed (nothing shared with development, test, confirmation, first-round or earlier training visits; median
depth 1.30 m against 1.25 m; mean valid-depth fraction 0.999 against 0.999; intrinsics inside the training range; one sampled
photo under 10 % valid against none in the older sample).  Lists: ARKit 42,596 photos in 783 rooms (from 24,099 in 407),
rendered unchanged (16,020 in 267).  A 12-step preflight read these lists (config digest recorded) and scored finite.
Queued after the ViT-B copy's seed 2 and before the old fuller-copy seeds (they ask less): `profile_designs` (parameters,
active parameters, FLOPs, latency and memory of four designs, run with the GPU otherwise idle), ours seed 0, the copy's
seed 0 and its two rescorings.  Reference for the screen unchanged: rooms three-seed means.


## Stage 18, result (about 08:44): rule 1 not met -> no challenger (see ANALYSIS.md)
The shape-energy gap of ours over the copy is +0.00041 (real, interval -0.00088 to +0.00168) and -0.00039 (rendered, -0.00229 to +0.00156).
By the registered rule the constrained-detail challenger is not built or trained now.  Stage 19 stays on file with its thresholds,
unrun.  The ViT-B pair (ours-B against the ViT-B copy) is measured when the copy's seeds exist (`stage18_decision.py`, same rules).

## Stage 20: decoder transplantation on frozen trunks (written about 08:45 on 12-31, before any cell ran)
Why: the decoder and the trunk differ together between the two designs, and so do their losses.  A 2 x 2 of frozen trunks and fresh
decoders separates the trunk (ViT features as trained by each recipe) from the decoder (and its own loss) at one schedule.
Cells (all fresh decoders; trunk = `encoder.backbone` of the rooms seed-0 run, weights frozen, no gradient through the ViT):
  O-on-O  our decoder on our trunk (`detail12_moge5_blur_all_still_rooms__long`)     O-on-C  our decoder on the copy's trunk (`moge_s_blur_all_still_rooms__long`)
  C-on-O  the copy's decoder on our trunk                                             C-on-C  the copy's decoder on the copy's trunk
"Our decoder" = project, rgb skip, mid skip, decoder, head and scene MLP of `detail12_moge5_blur`, trained with its own loss; "the copy's decoder" =
neck, heads, output projections and scale head of `moge_s_blur`, with its own loss and the fitted-reference readout.  Seed 0, 4,000
steps (half the usual), same photos and sampling as the rooms runs (batch 6 + 2, still 0.5), learning rate 2e-4 for the new parts, warm-up as usual.
Each cell is scored as always (development sets, camera guessed).  S(d, t) = shape (mean of the two sets' scale-aligned AbsRel).
Noise reference: three-seed spread of shape for the usual recipe is about 0.0006 (0.1015-0.1027).
Rules, fixed now:
  decoder matters   if S(O,t) - S(C,t) >= 0.003 on both trunks t (copy's decoder better by 3 %)
  trunk matters     if S(d,O) - S(d,C) >= 0.003 for both decoders d (the copy's trunk better by 3 %)
  our decoder is not limiting   if |S(O,t) - S(C,t)| < 0.0015 on both trunks
  none of the above: the split does not explain the gap (reported as such; single seed, so a pass is repeated on a second trunk seed if cheap)
Reading the controls: the diagonal cells show what a decoder trained on a frozen trunk reaches at this schedule; they are not comparable with the
full 8,000-step runs (the trunk is not adapted).  Confound stated now: each decoder keeps its own loss, so "decoder" means decoder + its loss; the
loss effect alone is read from the earlier pairs (ours with plain and MoGe-style losses; the copy with our simple loss), not repeated.
Cost: our cells about 15 min each, the copy's about 35 min each, scoring included: about 1.7 h.  Queue order: after stage 17's four jobs.

Stage 20, amendments before any cell ran (08:47): (1) the copy's decoder is scored with both read-outs (its own, and the fitted reference
through `rescore_fit`) and the lower raw AbsRel of the two is S's source, as in every verdict; (2) code: `remote/transplant.py`
(trunk files made once by `--make`, models `detail12_moge5_blur_frozen` and `moge_s_blur_frozen`, backbone frozen and kept in evaluation
mode; tests `test_transplant.py`), decision script `scripts/stage20_decision.py` (applies the four rules above unchanged); (3) run names
`xplant_<decoder>_on_<trunk>__long`, `--steps 4000 --seed 0 --still 0.5 --sources arkit,hypersim`, the same lists as the rooms runs; trunk files
`transplant_trunks/ours.pt` and `copy.pt` hold the backbone of the rooms seed-0 runs (hashes recorded when made).

Erratum 2 (12-31, about 08:50): the clock times I typed into the stage 17 preparation note, the stage 18 result, stage 20 and its amendment were hours
ahead of the real time (I wrote them from memory instead of reading the clock; this is the second such mistake, see the first erratum).  They are
corrected above to the commit times (`git log`: stage 17 prepared 08:37, stage 18 result and stage 20 registered 08:45, amendment and queueing
08:48).  The order of events is unchanged and checkable: stage 20's cells had not started when the commit was made (the GPU was training the
ViT-B copy), and the rules were written before any stage 20 number existed.

## Stage 21: camera-aware positional encoding in the last four blocks (written 09:05 on 12-31, before any arm ran or any number of it existed)
Owner briefs B and C of 12-31 (BRIEF_20261231_B_*.md, BRIEF_20261231_C_*.md) ask first whether camera geometry placed directly in attention helps
metric depth while keeping the pretrained features.  Order of work set by the briefs: positional encoding first, attention changes second, then the
dual-resolution design, linear attention and the metric-reconstruction comparison, each registered before it runs.  Running jobs are not interrupted;
the new jobs are placed after the running ViT-B copy job's rescoring and before the rest of the queue.
Baseline and protocol: `detail12_moge5_blur` on the rooms lists, 8,000 steps, batch 6 + 2, still 0.5, learning rates 1e-5 (pretrained) and 2e-4
(new), seed 0 for every screen.  Reference = the three-seed means of the same recipe (development, camera guessed): shape S = 0.1021
(arkit 0.0914, hypersim 0.1128), raw 0.1936.  Seed spread of one run: shape about 0.0006, raw about 0.007 (three seeds 0.187-0.202), so a single-seed raw
difference under 0.01 is not evidence; the screen only decides what to repeat.
Arms (code `remote/camrope.py`, tests `tests/test_camrope.py`; every arm reproduces the baseline's output at step 0, tested; new parameters train at
the decoder's rate; the pretrained weights keep theirs; CLS never rotates; patch coordinates are those of the 30 x 40 grid):
  P0  baseline (existing runs, not repeated)
  p1  absolute embeddings + gated axial 2D RoPE (x pairs, then y pairs, geometric frequencies 1 to 0.06 rad per patch; angle gate per head and pair, zero start)
  p2  as p1 with learned mixed frequencies per head (RoPE-Mixed, random initial directions, fixed seed)
  p3  as p1 on camera-normalised coordinates x = (u - cx) / fx, y = (v - cy) / fy, scaled by 0.9 x grid width so that the model's own camera prior gives patch units
  p4  as p3 on atan(x), atan(y);   p4s  spherical ray angles (azimuth atan x, elevation atan2(y, sqrt(1 + x^2)))   [p4s only if p3 or p4 passes]
  p5  2D ALiBi: bias = -(4 g_h) m_h |patch distance|, slopes m = 1/2, 1/4, 1/8, 1/16 and two heads with none (global), gate g_h zero start
  cc  control: the same camera rays as p3 reach the tokens at the input of block 9 through a zero-initialised linear layer of Fourier features (no rotation)
  p3e, p4e  as p3, p4 trained on the camera the model estimates itself (never sees the true K in the encoder): run only if the known-camera result passes
Camera in the encoder: the model has no K input, so a small head on the block-8 tokens estimates the camera (trained with the existing camera loss, weight 0.4);
known-camera arms (p3, p4, cc) are trained with the true K in the coordinates (teacher forcing; per-micro-batch K already follows zoom, crop and border
changes of the data pipeline) and scored twice: protocol K (true K in the encoder and the read-out) and protocol U (the block-8 estimate in the encoder, the
final head's estimate in the read-out).  p1, p2, p5 never use K in the encoder.  Probe afterwards on every camera arm: the true K replaced by the nominal camera or by
one with focal x 1.3 (does the model use the camera it is given).
Screen rule (the owner's): promote to three seeds if, on the development photos with the camera guessed (U), (a) shape S <= 0.0970 (5 % under 0.1021) with raw <= 0.1975
(2 % over 0.1936), or (b) raw <= 0.1839 (5 % under) with S <= 0.1041 (2 % over).  Camera-aware claim: p3 or p4 must beat BOTH p1 (the same rotation without the camera) and cc (the same camera
by features) by at least 2 % relative in S on protocol K and not lose on U; otherwise the benefit, if any, is not the camera geometry in attention.
Retention for robustness (owner's second criterion): a camera arm whose consistency (below) is at least 25 % lower than the baseline's under zoom, crop, resolution
and aspect changes on both development sets, with scene-resampled intervals excluding zero, and S not worse than +2 %, is kept even if the accuracy screen fails.
Consistency (`remote/consistency.py`, written while the arms train; definition fixed here): for the same photo under a pixel-exact change (centre zoom x 1.3; crop of
the central 16:9 band; central 1:1 square; resolution x 0.5), the mean absolute log ratio of the predicted depth to the unchanged photo's prediction at the corresponding
pixels, camera guessed in both (U) and with the true cameras given (K); plus the change of the guessed log focal against the ideal.  Lower is better.
Expected failure modes (stated before results): the gates stay near zero (reported: final mean |gate|, so "no effect" is not mistaken for "no benefit"); the early camera estimate
is poor, so U lags K; rotation of pretrained keys damages the features (shape worse than baseline); camera arms help only because of the extra information (cc equals p3);
eight thousand steps are too few for a zero-started gate at the decoder's rate (then p1-p5 equal the baseline within seed noise).
Costs measured with `remote/profile.py` for any arm that is promoted: parameters, FLOPs (the counter sees only matmuls: rotation and bias are element-wise), latency and VRAM;
the loss of fused attention kernels is measured for p5 (explicit bias) and the stage 22 arms.
Queue order (information first): p3, cc, p1, p4, p2, p5; each about 1 h.  Run names `<model>_all_still_rooms__long` for seed 0 of `detail12_moge5_blur_<key>`.

## Stage 22: attention changes in the last four blocks (written 09:06; arms start only after the stage 21 screens above)
Same baseline, protocol, thresholds and one-seed screen.  Code in the same module, tested to start at the baseline's output.
  a1  talking-heads: learned head mixing before and after the softmax, identity start (needs the explicit logits, so no fused kernel)
  a2  differential attention: A1 v - lambda_h A2 v with a second query and key projection (copied from the pretrained q, k plus 1 % noise), lambda_h zero start
      (no per-head normalisation: it would break the identity start; the paper's rescaling is therefore omitted, stated as a difference); kernels stay fused (two calls)
  a5  a2 in heads 0-2 only                  [a5 only if a2 shows a gain]
  a3 (V2 style), a4 (decoder-side), a6 (hybrid with linear attention) are not built until a1 or a2 passes the screen.
Measure for a1, a2: shape and raw as above, boundary accuracy and band energies with `remote/geometry.py` (does the differential change help edges, as the brief hopes, while the
coarse band stays level?), parameters (+1.2 M for a2), latency and VRAM with the fused kernel lost where it is.  Super attention: no experiment (see ANALYSIS: the dense N x N matrix
is 1,201 x 1,201 = 1.4 M parameters per layer per head at this resolution and is resolution-bound; a low-rank or shared version is registered only if a1 shows that learned token
mixing helps at all).

## Oracle-focal gate (owner brief B, phase 3), answered from existing measurements (09:07)
The brief says no independent focal ViT until an oracle-focal experiment shows potential.  Stage 18's camera-given scores of our model (same weights, true K in the read-out):
raw AbsRel real rooms 0.2127 -> 0.2171 (+0.0044), rendered 0.1745 -> 0.1722 (-0.0023): the mean change is +0.001 (nothing).  The MoGe-2 copy gains 0.0028 and 0.0133.
So for our model the focal estimate is not what limits raw accuracy; an independent focal network has no demonstrated potential and is not built.

Stage 21/22, amendment 1 (09:02, before any arm ran): two agent reviews are in (PRIOR_ART_PE.md, PRIOR_ART_ATTENTION.md; agent-written, I have not re-opened every source).  What changes in the plan:
(a) Pairwise, the rotation depends on coordinate differences, x_q - x_k = (u_q - u_k) / fx, so the principal point cancels: p3 is pixel RoPE with its frequencies scaled by 1 / fx (it carries the focal length only).
    Only the nonlinear coordinates (p4 atan, p4s sphere) and the feature control cc carry the principal point and the position in the frame.  Predictions written now: p3 differs from p1 only through the focal
    dependence; if p3 beats p1 the camera's focal is what helps; if p4 beats p3 the principal point or the nonlinearity helps; cc tells whether any of it needs attention at all.
(b) No published monocular metric depth model with pinhole ray or angular RoPE inside the encoder was found by the agent (closest: UniDAC's latitude RoPE for equirectangular images; FishRoPE; multi-view RayRoPE and X-Lens);
    novelty of p3/p4 for pinhole monocular depth is therefore possible but an incremental combination of RoPE (RoFormer, RoPE-ViT, DINOv3) and camera coordinates (UniDepth, PRoPE); no claim is made before ablations.
(c) Differential attention: V1 cannot start as an exact copy of a pretrained model unless the per-head normalisation and (1 - lambda_init) are dropped, as a2 does; V2 (shared keys and values, paired query heads, one fused call)
    with a zero gate does start exactly and is the safe form: a3 is therefore built as V2 with a zero gate if a2 or the talking-heads arm shows a gain.
(d) JetViT (arXiv 2605.26636, per the agent) linearises pretrained Depth Anything V2 and DINOv3 keeping two full-attention blocks and reports depth about equal to the original: the linear-attention stage (D, phase 2 of brief B) follows that recipe
    (normalised linear attention in all but two or three blocks, exact softmax row for CLS, per-block then feature alignment against the frozen original) and is registered before it runs.

## Stage 23: a local ViT-S next to the global one, and linear attention (owner brief B; written 09:28 on 12-31, before any arm ran or any number of it existed)
Question (brief B): does adding Depth Pro-style local features to the MoGe-2 copy, whose explicit metric scale (class token -> MLP) is kept, improve metric depth, and can the local
pass be made cheap with attention that is linear in the number of tokens?  Code `remote/dualres.py`, tests `tests/test_dualres.py` (10, pass on the Mac CPU), costs counted on the Mac CPU with
`remote/profile.py`'s counters (640 x 480, camera not given, fp32), not measured on the 4080.
Base: the MoGe-2 copy `moge_s_blur` (35.10 M parameters, 351 GFLOP, the global ViT-S read at 1,200 tokens, scale MLP on its class token, five-level decoder whose finer levels see only the uv grid).
Local branch: the photo at twice the token grid (60 x 80 tokens for the usual 30 x 40), a second ViT-S of **6 blocks** (the first six of DINOv2-S; features after blocks 3 and 6, summed after 1 x 1 projections to 64 channels)
whose output joins the decoder's level 1 (also 60 x 80) next to the uv grid.  Six blocks, not twelve, because twelve cost about 4.5 times the global encoder per photo and the 8,000-step protocol would then take
several hours per arm; the brief itself lists a shallower local encoder as a phase 4 step.  This is a deviation from "ViT-S", stated here.
Arms (one seed each, seed 0, same recipe, rooms lists, 8,000 steps, batch 6 + 2, still 0.5, learning rates 1e-5 pretrained / 2e-4 new; the copy's loss and its own scale read-out, no fitted read-out):
  A  = the existing copy `moge_s_blur_all_still_rooms` (global ViT-S + scale MLP): three seeds exist, no new run
  B  `dual_b_blur`: separate local ViT-S, four overlapping tiles (2 patches overlap) of the 2x photo, each 30 x 40 tokens, softmax attention        46.58 M, 535 GFLOP
  C  `dual_c_blur`: B with the local pass using the global encoder's own first six blocks (shared weights)                                        35.17 M, 535 GFLOP
  D  `dual_d_blur`: separate local ViT-S, the whole 2x photo in one pass (4,800 tokens), linear attention phi = elu + 1, no crops                  46.58 M, 459 GFLOP
     D starts from a linear-attention ViT aligned to the softmax one (`dualres --align`: per-block normalised MSE to the frozen softmax blocks at the 60 x 80 grid, 1,500 steps, batch 2, training photos, no labels;
     ViT-AdaLA's first stage without its second and third); an unaligned D is not run unless the aligned one shows promise.
  Phase 2 fidelity (cheap, no depth labels, three alignment jobs): final per-block alignment error of plain linear, hybrid (blocks 3 and 6 stay softmax), and exact-class-row + linear.  Training of the hybrid or
  exact-class variants only if D passes its screen.
Controls: A (above), and our model `detail12_moge5_blur` (22.94 M, 88.85 GFLOP), existing seeds.  GFLOP numbers are those of the counters; latency and VRAM only after a screen is passed.
Reference (development, camera guessed U, own read-out, three seeds): copy S 0.0991 (arkit 0.0879, hypersim 0.1103), raw 0.2110; single copy runs S 0.0979-0.1000, raw 0.2082-0.2127.  Ours S 0.1021, raw 0.1936.
Screen rule (brief C's, applied to the copy as the control): promote an arm to three seeds if (a) S <= 0.0941 (5 % under 0.0991) with raw <= 0.2152 (2 % over 0.2110), or (b) raw <= 0.2005 (5 % under) with S <= 0.1011 (2 % over).
Equal-step comparisons only; an equal-compute copy (12,000 steps, the arms' 1.5x inference cost) is run only for an arm that passes, since an arm that loses at equal steps cannot win at equal compute.
Measured for every arm: raw AbsRel, shape AbsRel, size error, boundary accuracy and band energies (`geometry.py`), camera/resolution consistency (`consistency.py`), parameters, GFLOP.
What I expect before seeing anything (to be held against the result): scale and raw accuracy come from the global class token and are unaffected (raw within seed noise of the copy); stage 18 found that the finest band is 7 % (real) and 19 % (rendered) of the
shape energy and that boundary pixels carry 12 % / 50 % of our gap to the copy, so even a branch that removed the whole fine-detail error would change S by about 1-2 %; and the photos are 480 x 640, so the 2x grid reads an
upsampled photo (factor 1.75: no new information, only finer patches).  Predicted: B and C lower the fine band and the boundary error by a visible margin, S moves by less than 2 %, no arm passes the screen.
D's linear attention loses some feature fidelity (reported by the alignment error) and is expected to trail B on S.
Failure modes to check, not assume: the branch is ignored by the decoder (its projections' gradient and the neck's input weight norm are reported); tile seams (consistency of boundary error along tile borders is compared with its interior);
D unstable in training without alignment; batch and step time doubling makes 8,000 steps expensive (time per arm recorded).
Queue: after the stage 21 and 22 screens: align (plain, hybrid, exact-class), then D (needs the aligned file), B, C.  Run names `dual_align_<kind>__long`, `<model>_all_still_rooms__long`.  The metric-reconstruction comparison (phase 3) and the optimisation phase (phase 4)
of the brief are registered separately and only after these results; phase 3's oracle-focal gate is already answered above (nothing to gain for our model).

## Stage 24: how the scale is found (owner brief B, phase 3; written 09:47 on 12-31, before any head ran or any number of it existed)
Observed first (ANALYSIS.md, "Scale or shape", existing three-seed runs, development photos, own read-outs): our model's scale error (|median log(pred/true)| per photo) is lower than the copy's, camera guessed 0.1397
against 0.1686 (copy minus ours +0.033 [+0.017, +0.048] over 30 real-room scenes; +0.025 [-0.001, +0.052] over the 5 rendered scenes), camera given 0.1402 against 0.1559 (+0.012 [+0.003, +0.022]; rendered +0.019 [+0.005, +0.033]);
the copy's shape (scale-aligned AbsRel) is lower, 0.0991 against 0.1021.  Raw AbsRel mixes the two and its difference does not exclude zero.  So the copy's scale mechanism (class token -> MLP) looks like its weaker half.
Question: is that the head's input and form, or the trunk?  Test (code `remote/scalehead.py`, tests `tests/test_scalehead.py`, 6 pass): the copy's seed-0 rooms run (`moge_s_blur_all_still_rooms__long`, step 8,000) is frozen completely, its scale head dropped, a new head
trained 1,500 steps (batch 8, rooms lists, still 0.5, learning rate 2e-4 for the head only, seed 0, the copy's own scale loss; every other term has no trainable input), so the shape prediction is identical across heads:
  h_cls     the copy's head (same layers, class token), retrained from random weights: the control
  h_pool    LayerNorm + MLP on [class token, mean of the last block's patch tokens] (768 inputs), the inputs of our scene head
  h_pool_k  h_pool plus log(fx / width) of the true camera and a flag, the camera hidden from half the training photos; flag 1 at test only when K is given (brief: "scale MLP with focal-conditioned camera information")
Not tested here (stated): Depth Pro's canonical-inverse-depth/focal conversion as a head (it needs the focal estimate in the loop; our model's own scene head is that mechanism and is the reference), and per-pixel ray inputs (a per-photo scale does not need them;
rays would matter for a per-pixel scale, which is the brief's phase 4 residual decoder, not built).
Reference numbers (the same trunk, seed 0, original head): size U 0.1722, K 0.1556; ours seed 0: U 0.1370, K 0.1370; ours three-seed means U 0.1397, K 0.1402.
Checks and rules, fixed now:
  validity  h_cls must return a size error (protocol U, dev mean of both sets) within 10 % of 0.1722 (0.155 to 0.189); outside, retraining a head on the frozen trunk does not reproduce the original and no conclusion about heads is drawn.
  shape     scale-aligned AbsRel must be the same for all heads within 0.0005 (U protocol; the shape does not depend on the head) - a sanity check of the freezing, not a result.
  pooled input matters if size error of h_pool <= 0.85 x that of h_cls (protocol U);  camera input matters if size error of h_pool_k <= 0.90 x that of h_pool on protocol K (camera given);
  "explains our scale advantage" only if the best head reaches size error <= 0.150 (protocol U), i.e. closes at least 80 % of the 0.1722 - 0.1370 gap; otherwise the advantage lies elsewhere (the trunk's features from four taps and twelve blocks, the canonical field with an
  explicit focal, or the loss) and the next test is a transplant in the other direction (our scale mechanism on the copy's trunk with its decoder), which stage 20's cells do not contain.
Expectation before seeing anything: mean patch tokens add layout information, so h_pool should help somewhat (5-15 %), h_pool_k help little (the focal is a small part of the scale error: our own model gains nothing from the true K); I would not be surprised if
no head reaches 0.150.  Single seed of one trunk: a difference under about 0.01 in size error is not evidence (seed spread of the original runs 0.164-0.172).
Cost: three jobs of about 20 minutes (train + score), after the stage 22 screens and before stage 23.  `--make` writes `scalehead_trunks/copy_full.pt` (the trunk's weights without its head, about 140 MB) on the 4080 only; deleted at the end of the stage with a ledger line.

## Stage 21, p5 passes the screen: seeds 1 and 2 (written 17:01 on 12-31, after the seed-0 result and before either extra seed ran)
p5 (2D ALiBi in blocks 9-12, no camera) seed 0, development photos, camera guessed: S 0.1026, raw 0.1837; rule (b) of the screen (raw <= 0.1839 with S <= 0.1041) is met, by 0.0002 in raw.  The screen only decides what to repeat.  Caveats written now: the baseline's own seed 0 had raw 0.1868
(seeds 1 and 2: 0.2019, 0.1921), so against its own seed p5 is 0.003 better in raw and 0.0004 worse in shape, a difference far inside the seed spread of raw (0.007); the three-seed mean the rule refers to is the high one.
Verification (fixed now): p5 seeds 1 and 2 on the same recipe, same data lists, the baseline's seeds 1 and 2 as pairs (their EMA side runs are not repeated).  The screen rule is applied to the three-seed means of p5 against the unchanged references (S 0.1021, raw 0.1936);
in addition the per-seed paired differences p5 minus baseline are reported for all three seeds, in raw and in S.  A claim of improvement needs: the mean paired difference in raw negative, no more than one of the three pairs positive, and shape not worse than +2 % on average.
Anything less is reported as no demonstrated effect.  Costs of p5 (explicit bias, no fused attention) to be measured with profile.py if the claim stands.  Jobs: `detail12_moge5_blur_p5_all_still_rooms_s1__long`, `..._s2__long` after the stage 22 arms, and `consistency_stage21b__long` (baseline seeds and p5 seeds, probe off) after them.

## Stage 22, a1 passes the screen: seeds 1 and 2 (written 18:14 on 12-31, after the seed-0 result and before either extra seed ran)
a1 (talking-heads, identity start, blocks 9-12) seed 0, development photos, camera guessed: S 0.1030, raw 0.1823; rule (b) is met (raw <= 0.1839 with S <= 0.1041), by 0.0016 in raw.  Same caveats as for p5, written again: the baseline's own seed 0 had raw 0.1868, so against it a1 is 0.0045 better in raw and 0.0008 worse in shape,
inside the seed spread of raw (0.007); the three-seed mean the rule refers to is the high one.  Two arms (p5, a1) passing with raw about 0.003-0.005 under the baseline's own seed, both with tiny new parameters (a1's mixing matrices moved by 0.012 and 0.021 on average) invites the question
whether this is an effect of the arms or a property of seed 0 and the longer-than-baseline arrangement of new parameters; the three-seed pairs answer it.  Verification rule: exactly that of p5 (mean paired difference in raw negative, at most one of three pairs positive, shape not worse than +2 % on average).
Jobs: `detail12_moge5_blur_a1_all_still_rooms_s1__long`, `..._s2__long`, after `consistency_stage21b__long`.  a2 (differential attention) is training and is read by the same screen; a5 is built only if a2 gains.

## Stage 22, closing note and amendment (written 00:02 on 2027-01-01, after a1's three seeds, before any further arm of stages 21-22)
a1's three-seed verification did not meet its registered rule (two of three pairs positive; see ANALYSIS).  Stage 22's text says a3, a4 and a6 are "not built until a1 or a2 passes the screen"; read literally, a1's seed-0 pass opens them.
Amendment, written before any of them is built: they are **not built**.  Reason: the screen only selects what to repeat, a1's pass did not repeat (and p5's did not either), and the arms they would extend (V2-style, decoder-side and hybrid linear + differential attention) rest on a benefit of the talking-heads or
differential mechanism that three seeds of a1 and one of a2 do not show.  This is a departure from the literal text in the direction of spending less, stated here so it is not read as a result.  Super Attention, a5 and the combinations of brief C are not run for the same reason.
Remaining registered work is unchanged: stage 24 (scale head), stage 23 (alignment, D, B, C), the copy ViT-B seed 2 and verdict, profile, stage 17, stage 20, the older fuller-copy seeds.

## Stage 25: our way of finding the scale, on the copy's frozen network (the reverse transplant named by stage 24; written 09:23 on 2027-01-01, before the job was queued and before any number of it existed; owner: "Queue it")
Stage 24 result (ANALYSIS.md): no head on the copy's frozen trunk reached our size error; the best, a head reading [class token, mean patch token], gave 0.1730 (protocol U) against 0.1722 for the original head and 0.1370 for our model, so the head's input is not what makes our scale better.
Stage 24's rule named this as the next test: our scale mechanism on the copy's trunk with its decoder.  Stage 20 (queued, not run) swaps whole decoders; this swaps only the scale path.
Test (code `remote/scalehead.py::OursHead`, tests `tests/test_scalehead.py`, 9 pass): the same frozen copy seed-0 trunk and shape as stage 24 (regenerated by `--make`, run `scalehead_make_b__long`, the file deleted after the stage with a ledger line), one new head `h_ours` with the layers and the input of `h_pool` (LayerNorm + MLP on [class token, mean patch token]), trained 1,500 steps (batch 8, rooms lists, still 0.5, seed 0, learning rate 2e-4 for the head only, as stage 24).  It differs from `h_pool` in two things, both parts of our model:
  form   depth = (z + shift) x exp(head) x focal, the focal in half-diagonals: the focal length is multiplied into the depth (Depth Pro's canonical form, as our `_log_z`), instead of being left to the head to learn
  loss   our depth terms instead of the copy's scale loss: the robust log error of the depth over the labelled pixels with the camera the copy's points imply (recovered from the points, as at test, no gradient), plus 0.5 x the same with the true camera (our `metric` and `calibrated`); no camera or edge term (nothing trainable reaches them)
The shape is identical across heads (frozen), and a per-photo factor does not change the scale-aligned error, so the shape check of stage 24 applies unchanged (U protocol, within 0.0005 of the other heads).
Confound stated now: form and loss change together in one arm, so a result cannot say which of the two did it (two cross cells would, see below).  One seed of one trunk: the original runs of the copy span 0.164-0.172 in size error, so a difference under about 0.01 is not evidence.
Reference numbers (size error = |median log(pred / true)| per photo, mean of the two development sets; protocol U / K): copy's original head 0.1722 / 0.1556; h_cls 0.1833 / 0.1666; h_pool 0.1730 / 0.1577; h_pool_k 0.1795 / 0.1627; ours seed 0: 0.1370 / 0.1370 (three-seed means 0.1397 / 0.1402).
Rules, fixed now (protocol U, size error of `h_ours`):
  explains our advantage     <= 0.150 (closes at least 80 % of the 0.1722 - 0.1370 gap, as stage 24): then the advantage is in the scale path (form, loss or both), and the two cross cells are queued next: form only (focal multiplied, the copy's scale loss) and loss only (no focal factor, our depth terms)
  helps, does not explain    > 0.150 and <= 0.1557 (at least 10 % below h_pool's 0.1730, 0.017 or more, above the noise): the cross cells are optional, run if a GPU slot is free
  does not help              > 0.1557: the advantage is not in the scale path either; what is left is the trunk's features (four taps of twelve blocks, the recipe), which stage 20's cells test with a size reading (read from the same result files; not a registered rule of stage 20, which uses shape)
  invalid                    if the shape differs by more than 0.0005 from the other heads, or the head's training loss does not fall, or a step is skipped: no conclusion
Protocol K is reported next to it (with the true camera the focal factor is exact); no rule uses it.
Expectation before seeing anything: little change (h_ours between 0.155 and 0.175).  Reasons: the true camera as an input did not help in stage 24 and our own model gains nothing from the true camera, so the focal is not what limits the scale; what is left in this arm is the loss, and the copy's scale loss is already a log-scale error against the optimally aligned scale.  I would not be surprised by a modest gain from the loss.
Cost: two jobs, about 2 minutes (`--make`) and about 12 minutes (training and scoring); queued after the ViT-B copy's seed-2 chain, before the profile job.  The trunk file (about 140 MB) stays on the 4080 only and is deleted when the result is recorded.

## Stage 26: the MoGe-2 copy trained with a heavier scale term (written 18:05 on 2027-01-01, before the job was queued and before any number of it existed; owner: "Queue it")
Observed first (ANALYSIS, stage 20): with frozen trunks, only our decoder on our trunk reaches our scale error (size error 0.137 with the true camera; the other three cells 0.155-0.160); stages 24 and 25 showed that new scale heads on the copy's trunk, including our form and our loss, do not.  So what our trunk has is in its features.
Hypothesis (not shown): our trunk carries absolute scale because our loss acts on it with full weight during its training, while the copy's scale term is weighted 0.1 and is a squared log error (`metric_scale_loss`: (log pred - log target)^2), whose gradient is small when the error is small (2 x 0.1 x 0.2 = 0.04 per photo for an error of 0.2), against a robust L1-like term of our own (gradient about 1 per photo).
Test (code `remote/scaleweight.py`, tests `tests/test_scaleweight.py`, 3 pass): the copy (`moge_s_blur`, the blur recipe, 35.10 M, own read-out) trained as in every rooms run - 8,000 steps, batch 6 + 2, rooms lists, still 0.5, seed 0, lr 1e-5 / 2e-4, warm-up 200, fp32 - with one change: the metric-scale term is multiplied by 10 on its way into the total (weight 1.0, equal to the global shape term).  Model `moge_s_blur_scale10`, run `moge_s_blur_scale10_all_still_rooms__long`, with its averaged-weights run and the fitted rescoring of the last weights.  Nothing else differs (the scale head, its class-token input, the trunk, the data, the seed).
Reference (the same recipe, copy seed 0, own read-out, camera guessed / given): size error 0.1722 / 0.1556, shape 0.0995, raw 0.2122; the copy's three seeds: size 0.164-0.172, shape 0.0979-0.1000, raw 0.2082-0.2127; ours seed 0: size 0.1370 / 0.1370, three-seed mean 0.1397 / 0.1402.
Rules, fixed now (size error = |median log(pred / true)| per photo, mean of the two development sets, protocol U, the copy's own read-out):
  explains our scale advantage   <= 0.150 (closes at least 80 % of the 0.1722 - 0.1370 gap, as in stages 24 and 25): the scale term's weight during training is what gives our trunk its scale
  helps                          > 0.150 and <= 0.155 (at least 10 % below the copy's seed-0 value and below its lowest seed, 0.164)
  does not help                  > 0.155: the term's weight alone (in the copy's squared-log form) does not do it
  shape guard                    shape (scale-aligned AbsRel, mean of both sets) must stay <= 0.1025 (no more than 3 % worse than the copy's seed 0); if it does not, a size gain is reported as a trade, not a gain
  invalid                        any skipped step, a non-finite value, or the scale term not falling: no conclusion
Raw AbsRel and protocol K are reported next to it; no rule uses them.
Confounds stated now: (a) the form of the term is the copy's squared log error, so a negative result does not exclude an effect of our L1-like form (a second arm would need our form on the class-token scale; not built, not queued); (b) ten times the weight also changes the balance with the shape terms (the shape guard reads that); (c) one seed: the copy's own seeds span 0.164-0.172 in size error, so a difference under about 0.01 is not evidence, and the bar of 0.155 is 0.009 below its lowest seed.
Expectation before seeing anything: a partial effect at best, size between 0.150 and 0.172 (most likely near 0.165), shape level.  Reasons: stage 25 showed that the form and the loss of the scale path alone do not move the scale on a frozen trunk; the class token has to carry the scale and stage 24's pooled input did not help; the gradient of the squared term stays small even at weight 1.0 (0.4 per photo for an error of 0.2).  I give about a third to "helps" or better.
Cost: about 2 hours of training and scoring (the copy's runs took 7,000-7,150 s) plus about 2 minutes for the rescoring; queued after the fuller-copy seed 1 and before its seed 2.  This uses the remaining GPU hours of the owner's budget; nothing else is added.

## Stage 27: looped and untied blocks on the pretrained ViT (brief D, direction 1; written 09:14 on 2027-01-02, before any run of it)
Brief: `BRIEF_20270102_D_loops_experts_coupled.md`.  Literature written for it: `LIT_LOOPS.md`, `LIT_MOE.md`, `LIT_COUPLED.md` (agent files; each row says how much was read; none of their numbers is mine).  Old record read first: `recurrent_depth_20261228/` (older 8-block reference, plain loss, older photos): its tied recurrent core (`detail_shared`, hidden state plus log depth and log scale, 4 passes) scored raw 0.2729 / shape 0.1553 against 0.2688 / 0.1571 for the single pass (`detail_depth__long`), one seed each: not distinguished; its untied control, its once-control and its loop arm never finished (the study is paused on the GPU machine and stays paused).  So nothing on the current design is known.
Baseline B0 (kept unchanged): `detail12_moge5_blur`, ViT-S, 22.94 M parameters, 88.85 GFLOP, rooms recipe, 8,000 steps, batch 8 (6 + 2), still 0.5, lr 1e-5 / 2e-4, warm-up 200; seeds 0, 1, 2 exist.  Development photos, camera guessed (U): seed 0 raw 0.1868, shape 0.1022 (ARKit 0.0925, Hypersim 0.1118), size 0.1370; seeds 1, 2 raw 0.2019 / 0.1921, shape 0.1027 / 0.1015, size 0.1423 / 0.1398; means raw 0.1936, shape 0.1021, size 0.1397.  Train time 3,518 s (seed 0).  Compute by other means, for reference: B0 with twice the steps (stage 12, two seeds) shape -5.4 to -7.1 %, raw -1.5 %.
Design (`remote/loops.py`, 27 tests, all pass): a group of the pretrained blocks runs k times.  Pass 1 is the pretrained network; a later pass j starts from the previous tokens x and moves them by a gated step x + g_j (G(x + e_j + a_j (x_1 - x)) - x), with g_j = tanh(4 gate_j), the embedding e_j (later passes only) and the blend a_j (`anchor` only) starting at zero, so every arm outputs exactly B0's output at step 0 whatever k is.  `tied` = the same blocks every pass; `untied` = each later pass has its own copy of the group, initialised from the pretrained blocks, at the encoder learning rate.  So tied and untied compute the same function at step 0 and have the same cost; they differ only in whether the extra passes share weights.  Taps 2, 4, 6, 12 are read from the last pass.  `vary`: training draws the pass count 1..k per micro-batch.  `inter`: an extra robust log-depth loss on the decoded tokens of every earlier pass (weight 0.3 on their mean).
Arms (ViT-S, seed 0, everything else as B0; run names `<model>_all_still_rooms__long`):
| key | change | what it separates |
|---|---|---|
| lt2 | blocks 9-12 run twice, tied | compute of +4 blocks, no new weights (+1,155 parameters) |
| lu2 | the same, the second pass with its own copy (+7.1 M) | lt2 against lu2 = recurrence (sharing) alone, equal compute |
| lt4, lu4 | four passes, tied / untied (+12 block passes; lu4 +21 M) | more compute; sharing at the larger budget |
| lt4v | lt4 with k drawn 1-4 in training | inference-time scaling; effect of random counts |
| lt4i | lt4 with intermediate supervision | final-only against every pass supervised |
| lt4a | lt4 with the blend to the first pass's tokens | global residual to the original encoder features |
| lm2, lmu2 | blocks 5-8 run twice, tied / untied | intermediate placement |
Not in this round (registered as later work, stage 28 carries the decoder-side recurrence with hidden state): recurrent refinement in the decoder; iteration conditioning other than the embedding; 8 passes.
Every loop arm also gets `loopscan`: the trained last weights scored with 1, 2, 3, 4, 6, 8, 12, 16 passes (passes beyond k reuse the last gate and embedding) on the development photos (U and K) and NYU (U, diagnostic); plus profile rows (latency, inference and training-step memory, GFLOP, parameters) after the last arm.
Rules, fixed now (development photos, camera guessed, mean of the two sets, paired with B0 seed 0; thresholds are 5 % of B0's three-seed means for shape and raw and 8 % for size, which is what the noise of stages 21-22 allows):
  screen passes        shape <= 0.0971 and raw <= 0.1905; or raw <= 0.1775 and shape <= 0.1042 and size <= 0.1397; or size <= 0.1260 and shape <= 0.1042
  not worse guard      a pass needs no metric (shape, raw, size) worse than B0 seed 0 by more than 2 %; a run worse than B0 by more than 3 % in shape or raw is "hurt"
  advance              a screen pass runs seeds 1 and 2 (paired with B0's); otherwise nothing more is run for that arm except its loopscan
  verified             three-seed mean meets the screen's own threshold against B0's three-seed means (shape <= 0.0970, raw <= 0.1839, size <= 0.1285), at most one of the three paired differences on the wrong side, no metric worse than +2 % on average; a verified arm advances to ViT-B (three seeds, against the ViT-B B0 seeds that exist)
  attribution          (a) lt2 vs lu2 and lt4 vs lu4, paired, shape / raw / size: a difference under half the screen threshold = "sharing does not matter here"; the tied arm better = sharing helps; the untied better = the gain is weights, not recurrence.  (b) an arm against B0: any pass is compute or weights, never recurrence by itself until (a) says so.  (c) extrapolation: "keeps improving" if raw or shape at 2k passes is at least 1 % below the value at k; "degrades" if more than 2 % above.
  invalid              a skipped step, a non-finite value, or every gate staying under 0.05 in absolute value at the end (the loop unused): reported, and the arm is read as "not used", not as "recurrence does not help"
Expectation written before any result: most likely no pass (a few percent at most; I give about a fifth to any arm passing).  Reasons: the old tied core showed no difference; RAPTOR and bViT find looped blocks behind untied ones at equal compute; nothing in the literature file shows iteration lowering global scale error; the encoder-output loop has no new evidence to read on the second pass (single image).  What would surprise me: a tied arm passing while its untied twin does not.
Cost: about 14 h of training (K = 2 arms about 1.2 h, K = 4 arms 1.4-2.2 h) plus about 15 min of scanning each; order: lt2, lu2, lt4, lu4, lt4v, lm2, lt4i, lt4a, lmu2.  Data: the rooms lists need the tilted-lens Hypersim frames that were deleted at the close of the last brief; they are re-fetched from the same public archive by the same script (3.6 GB; ledger entry) because every arm trains on that list: without it the runs would not be comparable with B0.
Mechanics (added at queueing, before the first stage 27 run; no rule above changed): the 18 jobs (nine arms, each followed by its pass scan) are appended to `rtx4080/manifests/jobs.json`; `remote/advance.py` reads `advance_rules.json` (the same numbers as above, computed as 0.95 x / 0.92 x / 1.02 x the baseline, checked against the figures written here by `tests/test_advance.py`) every five minutes, decides each arm once (`rtx4080/advance/decisions.jsonl`), and appends seeds 1 and 2 for a screen pass and the ViT-B arms (`detail12_moge5_blur_vitb_<key>`, built by the same module, blocks recomputed in the backward pass as the ViT-B baseline) for a verified arm; it waits for an arm's scan, so that an unused loop (every gate under 0.05) is not advanced.  `remote/nightqueue.py` now diagnoses a failed job from its log (out of memory, killed, file or device error, unknown: tried once more under the same name, so training resumes from its last checkpoint; non-finite loss, failed assertion, import error: not retried).  The queue starts only after `remote/verify_rooms.py` finds every photo the rooms lists name, with the recorded count and id hash.  Measured on the GPU machine with synthetic photos (not training time): baseline step about 0.13 s at micro-batch 2; the looped arms 1.08-1.3 x that; two jobs at once give each job twice the step time (no gain), four at once about 20 % more in total; micro-batch 8 gives 62 ms per photo against 80 ms at micro-batch 2.  Both are left alone: one training at a time (owner's rule), and the micro-batch enters the loss weighting, so changing it would break the pairing with the baselines.

## Stage 28: coupled, iterated estimation of geometry, scale and camera (brief D, direction 3; written 09:44 on 2027-01-02, before any run of it)
Literature written for it: `LIT_COUPLED.md` (nothing in it is my result).  It found no single-image method that iterates focal, scale and geometry together; the nearest pieces are GeoCalib (iterative camera solve), Metric3D v2 and IEBins (iterative geometry only), LeReS (shift, then focal) and CoL3D (one pass; naive joint heads hurt NYU depth).  It also states that metric scale is identifiable only through learned priors and that in our parametrisation the scale s and log fx are redundant under a metric-only loss, which is why the camera and known-camera terms stay.  Our own record: stage 24 (a richer head on the pooled tokens only) and stage 20 (no scale head, our form or loss on the copy's trunk: the scale advantage does not transfer); the scale error barely moves when the true camera is given (0.1634 against 0.1659), so the focal estimate is not the in-distribution bottleneck, and I expect coupling to change size little unless it improves s itself.
Baseline B0 and its paired numbers are those of stage 27.  Design (`remote/coupled.py`, 23 tests pass): iteration 0 is B0's own read-out; iterations 1..K refine the decoder's log-depth logits z (a conv net on the 64-channel decoder map, z, the camera's rays and s), the log scale s (an MLP on the pooled tokens, a 2-head attention summary of the decoder map and z, s and the camera) and the four raw camera numbers (same inputs, then the new s), each a bounded residual (0.5 tanh, 0.5 tanh, 0.25 tanh) whose last layer starts at zero, so every arm gives exactly B0's output at step 0.  `seq` order: G, then S reading the new G, then C reading the new G and S (as in the brief); `sim`: all read the state k.  Loss: B0's own terms on every iteration, weighted 0.8^(K-k) and normalised to sum to 1 (the gradient scale is B0's); MoGe-2's shape terms, which cost most, only on the last iteration at B0's weight.  Known cameras: the rays and the scale update read the true camera for a random half of the photos in training (teacher forcing, with its own random stream), the given camera under protocol K at prediction, the current estimate under protocol U; the camera update never reads the true camera (it could copy it).
Arms (ViT-S, seed 0; `detail12_moge5_blur_<key>`) and what each separates:
| key | change | separates |
|---|---|---|
| cp1 | all three updates, once | the new modules (0.28 M parameters, about +1 % FLOPs) against the iteration |
| cp3 | K = 3, tied | the owner's hypothesis |
| cp3x | K = 3, links cut: nominal rays, no s into the geometry, no geometry summary, no camera into the scale, no scale into the camera | iteration without coupling: cp3 against cp3x is the coupling effect (control X1 of the literature file) |
| cp3u | K = 3, own modules per step (+0.56 M) | sharing against capacity |
| cp3s | K = 3, simultaneous update | update order |
| cp3v | K = 3, k drawn 1..3 in training | inference-time scaling |
| cpg | geometry update only (rays and s in), once | camera and scale into geometry |
| cpsc | scale and camera update only (geometry summary in), once | geometry into scale and camera |
Not built in this round, and said so: the parameter- and FLOP-matched one-pass decoder (control X3), the loss-only variant in which the predicted camera unprojects the shape terms (X4), a point-map output with a confidence-weighted focal solve, and per-pixel confidence.  They are later work if an arm passes.  Checks for an arm that is verified (queued with it by `advance.py`): `remote/consistency.py` on its three seeds and B0's (zoom, wide, square, half-size and off-centre consistency with the camera guessed and given, the guessed focal's response to a crop, signed bias); scaling the given camera by 0.8-1.25 needs a small new script, written only if an arm gets that far.  Every arm also gets `loopscan` (1, 2, 3, 4, 6, 8, 12, 16 iterations, camera guessed and given, NYU as a diagnostic; an untied arm only up to its K).
Rules: those of stage 27 (screen, 2 % guard, three-seed verification, ViT-B; `advance.py`, `advance_rules.json`), with the camera-specific reading: size and shape under protocol U are primary, the same under protocol K are reported beside; a gain under U with a loss under K is read as compensation (the scale cancelling the camera's error) and reported as such even if the rule passes.  "Unused" here means the largest weight of every update's last layer stayed under 0.005 (it starts at exactly 0), a weak test: the iteration's usefulness is read from the scan.
Expectation written before any result: most likely no arm passes (about a fifth to any arm).  The control cp3x, not B0, carries the claim: if cp3 and cp3x both pass, the gain is compute or iteration, not coupling.  What would surprise me: cpsc passing (geometry into scale and camera), or the scan improving past K = 3.
Cost: measured on the GPU machine while a training job shared the card (so only the ratios mean anything): B0 0.23-0.25 s per micro-step, cp1 0.23, cp3 0.30-0.31, about 1.0 x and 1.25 x; 8 arms about 10 h plus the scans.

## Stage 29: experts in three places (brief D, direction 2; written about 12:10 on 2027-01-02, before any run of it)
Literature written for it: `LIT_MOE.md` (nothing in it is my result).  Small-data evidence cuts both ways (V-MoE and ST-MoE report
routing that barely specialises or collapses at small scale; GMoE and ViMoE report gains for domain-mixed data; ZoeDepth's labelled
router beat a learned one), so a null result here is **inconclusive, not a rejection**: the training data is small and nearly
homogeneous (indoor ARKit plus rendered Hypersim rooms).  No arm is rejected on a failure to specialise alone.
Code: `remote/experts.py` (70 tests pass on the Mac, plus a synthetic 24-arm check on the 4080: every arm builds, trains one step
finite, every parameter has a gradient except the experts the router did not pick in one step), `routing_report.py` (evaluation only,
smoke-tested on the 4080 with random-weight checkpoints, which were deleted afterwards), `experts_profile.py` (measurement only, run
later at an idle GPU).  Keys carry an `x` (`detail12_moge5_blur_xc2`) so that they cannot collide with the stage 21-22 arms a1, a2.
Every expert starts as a copy of the part it replaces, so step 0 is B0's function (zero-sum perturbation of the copies' output
weights for uniform mixtures; a straight-through weight 1 + p - stopgrad(p) for top-1); B0's recipe is otherwise unchanged
(8,000 steps, batch 6 + 2, still 0.5, blur, learning rates 1e-5 / 2e-4, copied experts at the encoder rate except c5).
Arms, first round (ViT-S, seed 0), with the control each is read against:
| key | change | total / active params (M), GFLOP formula | control |
|---|---|---|---|
| a1 xa1 | A: four scene-MLP copies, soft mixture, image-level router | 23.34 / 23.34 | xa_ens (no router), xa_wide (same parameters, one wider MLP) |
| a2 xa2 | A: top-1 of four, balance 1e-2, z-loss 1e-3 | 23.34 / 22.95 | xa_ens, xa_wide |
| b1, b2 xb1, xb2 | B: four depth-branch copies of the head, image-level (b1) or per-pixel (b2) soft gate | about 23.01 | xb_ens, xb_randgate (frozen random router), xb_wide |
| c1 xc1 | C: FFN of blocks 11-12 as four experts, top-1, expert 0 the pretrained FFN | 30.03 / 22.94, 1.0 x | xc_hash (fixed hash routing), xc_widen, xc_widen2 |
| c2 xc2 | C: half shared pretrained FFN, half routed (top-1 of four copies) | 32.39 / 25.30, 1.06 x | same |
| c3 xc3 | C: top-2 of four plus the shared FFN | 32.39 | same |
| c4 xc4 | C: Soft MoE (256 slots, gated by tanh(4g), zero at start) | 32.59 | same |
| c5 xc5 | C: as c2, experts at the new-part learning rate 2e-4 | 32.39 | same |
Controls: `xa_ens`/`xb_ens` (the same copies averaged uniformly, no router), `xb_randgate` (a frozen random router), `xa_wide`/`xb_wide` (one
wider part with the same parameter count), `xc_hash` (a fixed hash of the token position chooses the expert, so any gain cannot come from learned
routing), `xc_widen` (FFN of block 11-12 four times wider: same total parameters, all active) and `xc_widen2`.  Controls of an arm run when the arm
passes its screen (`on_advance` in `advance_rules.json`), with seeds 1 and 2 of the controls, so that routing is compared with more parameters and with more compute
at three seeds.  Later arms, queued only on a pass of a1 or c2: xa_rand, xa3 (router cross-entropy to the data source, a labelled router), xa1f (scale and both focals mixed), xb_wide, xc2e2, xc2e8, xc2img (image-level routing) and xc1hash.
Rules: those of stage 27 (screen against B0 seed 0; three-seed verification against B0's three-seed means; verified arm to ViT-B, three seeds; `advance.py`).
Attribution on a pass: the arm against its control (routing against extra parameters, against extra compute, against no routing); a pass whose control passes equally
is credited to parameters or compute, not to routing.  On a non-pass the result is recorded with its routing report and is not read as a rejection of the design
(brief: "do not conclusively reject a promising configuration solely because it fails to specialize on a small, homogeneous dataset").
Routing report (`routing_<key>__long`, after every routed arm's seed 0): usage and collapse (largest expert share, effective number of experts), per-token entropy,
divergence of each expert from its initial copy, and usage by dataset, true focal / width, median true depth, edge density (terciles over the development photos) and image region,
each with mutual information and a label-permutation null.  Routing that separates the two datasets alone is not evidence of a useful specialisation.
Measured cost (not formulas) comes from `experts_profile.py` at an idle GPU; the formula GFLOP above are the code's own accounting and are reported as such.
Not built, and said so: decoder-expert arm b3 and a dense-matched B3, ViT-B memory of the unchecked MoE blocks (they are not activation-checkpointed; measured first on the ViT-B arm), and token-dropping capacity limits (none are used).
Expectation written before any result: each arm about a fifth to pass; most likely that the top-1 arms mostly follow their copy-averaged controls.  What would surprise me: xc2 or xc1 passing while xc_hash fails (learned routing earning its keep on indoor rooms), or any arm with a routing collapse that still passes.
Cost: each arm 1.0-1.3 x B0 (0.22-0.25 s per micro-step against 0.22 measured on the same machine while another job ran): 16 first-round arms about 17 h plus 10 routing reports (a few minutes each).
