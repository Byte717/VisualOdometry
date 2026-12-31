# Advice at checkpoint 2

## 1. Is `detail12_moge` the right next experiment?  Yes, after three fixes
W5 settles the question I left open: with our loss MoGe-2's big decoder buys nothing, so drop the wide decoder.  The copy's lead is its
training signal.  That still bundles several things (losses, normal head, mask head, freely predicted x/y), on one seed.

I ran MoGe's loss code on a synthetic room on the CPU (`loss_test/t_loss.py`; utils3d is not installed, so its three helpers are
stand-ins).  Error: 12 % smooth + 0.5 % medium-scale.  "Pull" = gradient on the log-depth field, averaged over 16x16 blocks.

| term, at MoGe's weight | value | pull, size right | pull, size off by .25 (log) | perfect shape, focal 6 % off |
|---|---:|---:|---:|---:|
| our pixel terms (weight 1.5) | .131 | 351 | **104** | 0 |
| our pixel terms, size removed by a median | .129 | 346 | 346 | 0 |
| global | .046 | 112 | 112 | **72** (24 with the right focal: solver jitter) |
| patch_4 / patch_16 | .009 / .002 | 37 / 17 | same | 17 / 6 |
| edge | .004 | 15 (large per pixel) | same | 2 |
| normals from our points, squared angle x 0.1 | .044 | **241** | same | 2 |

- **Mistake 1: normals from points.**  In the copy this term trains a separate head and never touches its depth.  On our points it
  pulls twice as hard as `global` at L=1; at L=5 it would swamp everything.  Leave it out.  `edge` already compares surface directions.
- **Mistake 2: estimated rays.**  A wrong focal bends a perfect shape: at 6 % error (our ARKit average) the false pull is most of the
  size of the real one.  Use the TRUE rays for both maps: `points = c._rays(image, K) * exp(field - scene)`.  The camera keeps its own term.
- **Mistake 3: leaving our loss unchanged.**  A size error of .25 (log; our ARKit average is .20) removes 70 % of our terms' pull on shape.  L=5 dilutes this; S5 below cures it.
- **The z-shift is not a problem.**  Our x/y are tied to z by the rays, so a shift cannot hide: a 20 % shift costs .020 in `global` against
  .051 in our size-free term.  It is anchored, though more weakly, so keep a term without shift.
- **Do not judge weights by logged values**: `edge` logs .004 yet has 40 % of our per-pixel gradient.
- Port details: import moge_s before calling `losses` (it installs the fast solvers; the exact ones took 76 s a photo and ran out of
  memory on the Mac); build both maps with `c._rays` (utils3d's pixel centres differ by half a pixel); take pixels 1::2 of both;
  skip photos with under 32 valid pixels; pass `scale` detached to the local terms.
## 2. Weight and exact loss: L = 5, not 1
At L=1 `global` has a third of our terms' pull, the regime of detail_patches and detail12_affine (shape 7 % and 4 % better, against
16 % between reference_simple and reference_fit).  L=5 makes it 1.6 times ours.
- **M5** = detail12's loss unchanged + 5 x (global + patch_4 [+ patch_16 + patch_64 + edge on rendered photos]), true rays, no normals.
- **S5** = M5 with `metric` and `calibrated` replaced by: a = median over valid pixels of (log z - field), detached;
  0.5 x robust(field + a - log z) for shape, plus size terms robust(log(f_est/W) - a) + 0.5 x robust(log(f_true/W) - a), where the
  gradient of the size terms must reach the scene output: write them as (scene - scene.detach()) + log(f/W) - a.
  This keeps absolute depth anchored without a shift, and a wrong size can no longer cancel the shape signal.
- Before training, log each term's gradient norm on one real batch.  If 5 x global is not 1-3 times our terms, change L to make it so.

## 3. Order from 03:20
| # | run | min | rule |
|---|---|---:|---|
| 1 | detail12_all | 31 | at least 3 % better raw, or ARKit size error 8 % lower: all photos from here on; else old photos |
| 2 | M5 | 50 | control = detail12 on the same photos; keep if shape is 8 % better and raw not worse |
| 3 | S5 | 50 | control = M5; keep if shape or size error is 4 % better and the other not worse |
| 4 | moge_s + reference_fit, chosen photos | 120 | the bar (exists already, .217, if old photos are kept) |
| 5 | winner, 16k | 100 | learning curve |
| 6 | detail12_all16k, then detail12 old 16k | 124 | separates photos from steps |
| 7 | winner seeds 1, 2; moge_s + fit seeds 1, 2 | 340 | the verdict |
| 8 | winner 32k; moge_s 16k | 436 | equal GPU time; equal steps |
| 9 | winner's loss on 8 blocks | ~40 | how small can it go |

About 21 h; the rest is reserve.
- M5 shape gains only 4-8 %: still run S5.  Under 4 %: suspect the port; check gradients, then train moge_s without its normal head (118) to
  see whether that head carries the gain.  M5's size error over 5 % worse: rerun at L=2.
- **Drop:** detail12_patches_all (a weaker version of M5), M at L=1, detail12_moge with normals, any wide decoder or pyramid.
- My guesses (earlier ones were off by up to .028): M5 on old photos .225 raw, shape .117; detail12_all .224.
## 4. What would convince me
Ours beats MoGe-2 if, on the same photos and steps over three seeds, raw is lower than reference_fit's with the scene-paired interval below
zero, shape is no worse, and the held-out confirmation scenes agree; it is refuted if that interval lies wholly above zero.
