# Run plan, 03:45 onward, about 20 h on one RTX 4080

[M] measured from the CSVs (an5.py); [E] from the error model in FIXES.md (reads about 3 % high; use differences); [H] hypothesis.

## 0. What detail12 changes in my diagnosis
**I was wrong.**  I said missing encoder blocks were not the cause and predicted .262; it measured .234.  I had leaned on the Depth Pro
copies, which differ from ours in everything else too and whose code I had not seen.
- Four blocks closed 65 % of the shape gap (.157 -> .128; copy .112) and 84 % of the raw gap [M].
- "No design change moves size" looks wrong too: ARKit size error .235 -> .201 (copy .216); interval over both sets includes zero [M].
- detail12 now matches the copy on size overall; what is left is shape: its size with the copy's shape scores .234, against .243 [E].
- The pyramid added nothing (shape +.002), so my wide-decoder fix (F3) drops to a conditional run.
- Still standing: size is the largest error.  For detail12 [E], size x.8 gives .243 -> .209, shape x.8 gives .226.
- Parity on development is not parity everywhere: NYU is .228 against .151.  Report-only, so it chooses nothing, but tell the owner.

## 1. Before 03:45 (no GPU)
1. **Hold the paused study**, or it restarts by itself at 03:45 and competes for the GPU.
2. **Do not edit data.py, train.py or variants*.py while the current set runs**: each queued job imports them when it starts.
3. Hold out a confirmation set, "dev2": about 20 new Hypersim scenes (whole `ai_XXX` volumes, none shared with old or new training)
   and 40 new ARKit rooms.  It may veto a result, never rank.  With it the standard error of detail12 - copy falls from about .013
   to .007 [E].  Score it with diagnose.py on saved weights, including detail_depth, detail12 and moge_s.
4. Write `remote/train_more.py`: replace `data.rows` with a function returning old + new training rows (each row already carries
   its own `root`), dropping dev2 groups and asserting unique ids; then call the chosen module's main.  Photo-uniform sampling as
   now.  Check that the logged manifest shows the new counts and that the development rows are unchanged.
5. Write `variants_twelve.py`, registered in `BUILDERS`, in `variants.BUILD` and in diagnose.py's module list:
   `class Detail12Patches(variants_loss.DetailPatches, variants.Detail12)` and
   `class Detail12Split(variants_loss.DetailSplit, variants.Detail12)`, each with only a new `name`.
   By reading, the inheritance order gives the 12-block constructor and loader with the new loss; confirm with check.py.

## 2. Ordered runs ("all" = old + new minus dev2; seed 0 and 8,000 steps unless said)
| # | run | control | asks | min |
|---|---|---|---|---:|
| 1 | detail12, all | detail12 (.234) | do more rooms help at equal cost | 31 |
| 2 | detail12, all, 16k | run 1 | does the new data need more steps | 62 |
| 3 | detail12 + best loss (rule C0) | run 1, or detail12 if C1 keeps old data | is the remaining shape gap the loss | ~40 |
| 4 | second loss, or wide decoder (rule C0) | same | same | ~40 |
| 5 | moge_s on the data chosen at C1 | OURS at 8k | the honest bar | 118 |
| 6 | OURS, 16k | OURS 8k | learning curve | ~80 |
| 7 | detail12, old, 16k | runs 1, 2 | separates data from steps | 62 |
| 8, 9 | OURS seeds 1, 2 | run 10 | seed noise | ~80 |
| 10 | moge_s, same data, seed 1 | run 8 | the bar's noise | 118 |
| 11, 12 | detail12_s1, detail_depth_s1 (from the study) | each other | does the block effect repeat | 53 |
| 13 | OURS, 32k | run 5 | equal GPU time with the copy at 8k | ~160 |
| 14 | moge_s, 16k, same data | run 6 | equal steps at 16k | 236 |
C1 falls after run 2, C2 after run 4, C3 after run 10.  Total about 1,080 min; 120 min reserve.  "~" = my guess from similar runs.  If time runs short, drop 14, then 13.
Reserve, in order: `detail12 --zoom-min 1.0` (31; the grey-border handicap, FIXES F4), then detail_loop_s1 (31; can replayed
blocks stand in for blocks 9-12, and so save 7 M weights).  If C1 keeps old data, run 5 already exists: skip it, use the time here.

**Decision rule for every comparison:** adopt if raw dev is 5 % better, or shape is 5 % better on both sets with raw not worse; and
dev2 agrees in direction.  Always report raw, shape and size error with a scene-paired interval.  One seed is a screen, not a result.

## 3. Checkpoints
**C0, 03:45, from the running set.**  Judge shape, each against its own control.
- detail_patches at least 5 % better than detail_depth: run 3 = Detail12Patches, run 4 = Detail12Split.
- Otherwise, detail12_affine at least 4 % better than detail12: run 3 = detail12_affine; run 4 = Detail12Split.
- Neither: skip run 3.
- reference_simple within 5 % of reference_fit on shape: the loss is not the difference, the network is.  Then run 4 = wide decoder:
  Detail12 with each tap projected to 384 and summed, two residual convolutions at 30x40 (384) and two at 60x80 (192), then the
  present upsampler; about 27 M weights [E].
- reference_simple over 10 % worse: the loss matters even on their network; keep both loss runs whatever detail_patches did.
- detail_vitb: do not build on it (88 M weights breaks "smaller").  If at least 5 % better than detail12, record encoder size as
  worth full-scale training.  It changes nothing tonight.

**C1, after run 2.**
- Run 1 at least 3 % better raw, or ARKit size error at least 8 % lower: all later runs use all data.
- Only run 2 better: use all data, but make 16k the standard length for runs 3-4 and drop run 14 to pay for it.
  Run 7 then moves up to directly after run 4, because without it extra steps alone could explain the gain.
- Neither better: keep old data; more rooms at this scale are not the lever.  A real finding for the full-scale question.

**C2, after run 4.**  OURS = the best adopted variant.  If none passes, OURS = plain detail12 on the chosen data: go on, do not
invent more variants.  If both loss runs pass, take the better one on development, not their combination.

**C3, after run 10.**  Compare OURS and moge_s on the same data, steps and seeds (0 and 1).
- Difference below zero, interval excluding zero, dev2 agreeing: "beats".
- Interval's upper end below +.011 (5 % of .227): "matches".  Development alone cannot show this (its interval is about +-.024),
  so dev2 is needed.
- Otherwise "not distinguished"; say so, and give shape separately, where the test is sharp.
- If OURS is behind by more than 5 %, replace run 14 by its seed-2 partner, moge_s seed 2 (118).
- Any run that fails: save the log and go to the next one; do not retry blindly.

## 4. What not to run
- **The other 45 or so study runs.**  They compare variants on the 8-block base, now known to be handicapped; small gains there may
  just stand in for the missing blocks.  Keep only detail12_s1, detail_depth_s1, detail_loop_s1.  If an idea still matters (shared
  core, JEPA), test it later on detail12.  detail_shared_s1 is finished and gave no raw gain.
- **Focal and ray variants** (our focal error is no worse than the copy's), **more pyramid variants** (measured: no gain),
  **Depth Pro copies or tile_depth on new data** (far behind), **two jobs at once** (measured slower in total).

## 5. Unsure about
- Seed noise is unknown; a 3 % single-seed gain at C1 may be chance.  Runs 8-12 are there to find out.
- My guesses, given that the last one missed: run 1 .224, run 2 .216, moge_s on all data .214.  The copy may gain as much as we do.
## 6. The single most valuable run: detail12 on old + new rooms (run 1): 31 minutes, attacks the largest error, and decides the data for everything after it.
