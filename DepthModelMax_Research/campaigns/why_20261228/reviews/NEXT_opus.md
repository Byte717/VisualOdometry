# Checkpoint 3: what next   ([M] measured, `loss_test/an6.py`; [E] error model of FIXES.md; [H] hypothesis)

## 1. The close-up error is mostly not a close-up defect
- **We guess a little large on all real photos.**  Sorted by PREDICTED size, which avoids regression to the mean, moge5's median error is
  +.08 / +.04 / +.05 / +.03 from near to far; the copy's is -.07 / -.06 / -.03 / +.03 [M].  Raw AbsRel punishes too-large hardest up close.
- **Our size evidence is not worse than the copy's:** true against predicted size, leftover spread .27 ours, .29 copy, .24 ViT-B [M].
  ViT-B gains by seeing size better.  What we lack against the copy is an offset, not information.
- **Close-ups are not rare:** ARKit training and development have nearly the same distances (10th percentile .68 and .56 m, DATA.md).
- **Three photos decide the ranking:** true median .12, .25, .26 m, near the LiDAR's limit.  Every model fails on two of them.  Without the
  three, dev is moge5 .211, copy (own readout) .219; with them .224 and .227 [M].  Look at those labels.  Keep them in the
  score, but report both numbers; the better readout must be recomputed the same way.
- Most likely cause [H]: an offset learned from 47 rooms, plus a pull towards the much larger rendered rooms (ours reads high on ARKit,
  low on Hypersim; the copy neither).  The offset itself is uncertain: +.075, standard error .031 over 30 rooms [M].

**Test 1: is the offset real?  No training, about 15 min.**  Score the OLD-photo weights of moge5, detail12, the copy (better readout) and ViT-B
on the new ARKit rooms they never saw (about 350 rooms, 2 photos each, not the confirmation rooms).  Standard error falls to about .01.
- moge5's mean offset at least .04 above zero: real.  Fit ONE constant per model on these rooms, apply it to development, and report
  raw with and without it, for the copy too.  Expected for ours: .224 -> about .216 [E].  It uses training rooms' labels, never
  the test photo's, so it is allowed at inference.
- Under .02: development chance.  Change nothing for it, and trust the larger room set over development for size questions.
**Test 2: is it the grey border?  No training, about 5 min.**  Run moge5 on development photos shrunk to .8 on the grey canvas, K adjusted.
Labelled depth should not change.  If the size bias moves by .04 or more, train the winner with `--zoom-min 1.0` (60 min, control moge5).
Otherwise drop the idea.
No close-up oversampling, zoom changes or new size head before these two answers.

## 2. Queue after detail12_all
| # | run | min | rule |
|---|---|---:|---|
| 1 | tests 1 and 2, on the old-photo weights | 20 | above |
| 2 | detail12_moge5_split, old | 60 | keep if shape or size error is 4 % better than moge5 and the other not worse |
| 3 | winner's loss, all photos (moved up) | 60 | keep all photos if raw is 3 % better or ARKit size error 8 % lower than on old |
| 4 | moge_s_all + reference_fit_all | 120 | the bar on all photos |
| 5 | winner, seeds 1 and 2 | 120 | with 6: the verdict |
| 6 | moge_s + fit, seeds 1 and 2, same photos | 240 | three-seed paired interval; the confirmation set may veto |
| 7 | winner, all, 16k; then old, 16k | 240 | separates photos from steps |
| 8 | ViT-B with the winner's loss, all photos | ~150 | what a bigger encoder is worth at full scale; not our candidate |
| 9 | winner 32k; then moge_s 16k if time remains | 240 + 236 | equal GPU time; equal steps |
- **Drop** detail12_all16k: runs 7 answer it on the better loss.
- If all photos do not help at run 3, do run 4 only if detail12_all did help; else the bar stays .217 and seeds use old photos.
- If the winner trails the bar by over 5 % after run 4, put run 7 before the seeds: more training first, verdict later.
- ViT-B's .209 beats the bar but at 88 M.  Its lesson is that the encoder limits size.  If more photos do not close that, the next idea is
  teaching the 12-block model with ViT-B's predictions on the new photos; do not queue it tonight.

## 3. Least sure of
Whether the offset survives on the larger room set.  If it does not, only more rooms or a stronger encoder will reduce size error.
