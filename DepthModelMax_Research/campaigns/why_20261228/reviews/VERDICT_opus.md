# Checkpoint 6   ([M] = checked here, `loss_test/an7.py`; other numbers from C6.md; [H] = hypothesis)

## 1. Verdict runs, in order: fix the recipe at 08:35, then only paired runs on that recipe
| # | run | min |
|---|---|---:|
| 1 | blur (running), then detail12_metric_all | 32 |
| 2 | copy, seed 0, same augmentation as ours, + fit (skip if blur fails: it exists) | 125 |
| 3 | OURS seed 1; copy seed 1 + fit | 75 + 122 |
| 4 | OURS seed 2; copy seed 2 + fit | 75 + 122 |
| 5 | OURS 24k; copy 24k + fit | 225 + 360 |
- If blur passes, replace the queued moge_s_all seed 1 with the blur version: a seed on a dropped recipe is wasted.
- Score the confirmation set once, after run 4, all seeds averaged, same +.011 limit.
- **Say now what the test can show.**  The interval's half-width (.012) comes mostly from scenes, so seeds barely shrink it: at the present
  difference we pass or fail by about .001.  Do not move the limit.  If the upper end stays between +.011 and +.015, write "level, not proven within 5 %".
- "Beats" needs about 6 % lower raw.  Seeds cannot supply that; only a better design (section 2) or longer training can.

## 2. The shape gap: do this after run 3, not before
**It is not mostly edges.**  Edge pixels are 2.3 % of ARKit and 6.7 % of Hypersim.  Of the .0031 gap, edges carry about .0010 and flat areas .0024
(rounded inputs) [M].  A sharpening trick alone could close a third.  Two hints that the decoder now limits us at edges [M, old photos]: ViT-B with
our decoder has better flat areas than the copy but worse edges (.183/.211 against .173/.198); and ours is the plain-loss decoder, tested only there.
- **E1, `detail12_wide`** (24.6 M by my count): in DetailDepth `_decoder` width 64 -> 128, `project` output 128 -> 256, head input 128.  Nothing else.
  It adds capacity at every level, so it can help flat areas as well.  W5 found no gain from a wide decoder, but under the weak loss.
- **E2, `detail12_normal`** (training only, nothing added at inference): one 3x3 + 1x1 convolution on the decoder features predicting normals, with
  the copy's target and squared-angle loss, weight .1 x 5, rendered photos only.  It is the one part of the copy's supervision we lack.
  Never apply it to normals of our own points.
- Control: the chosen recipe, seed 0, 8k.  Adopt if shape is 3 % better on both sets and raw is not worse.  About 80-95 min each (guess).
  If both pass, combine and repeat the seeds; if neither does, stop on shape.  3 % behind at 65 % of the weights is a reportable result.
## 3. Camera
- **Blur passes:** adopt it for both models; next, blur + `--zoom-max 1.6` on ours (~75) for unseen lenses, after run 3.
- **Blur fails, metric passes** (raw within 2 %, size under blur stable): port metric output to the MoGe-loss recipe; the copy stays unblurred.
- **Both pass:** use blur, keep metric as the fallback.  **Both fail:** keep the recipe and limit the claim to lenses like the training ones.
- **Do not build points-then-solve.**  The copy's solved focal hardly responds to the lens; its NYU strength is that size never passes through the
  focal [H].  Metric output gives that with no new solver.  Camera guessing costs ours only .003 on development, so this is about transfer.
## 4. Biggest weakness left
"Level" rests on one seed, two training sources that also supply development, and 8,000 steps; on NYU with the camera guessed we are still at .234 against .122.
