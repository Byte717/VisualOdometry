# D and E: does shared refinement buy useful depth accuracy?

- **D (`DetailLoop`):** run blocks 1–8, then reapply the same blocks 5–8 in order
  to all tokens. Keep first-pass patch taps 2/4/6 for spatial detail; give the
  decoder's fourth tap and the pooled scale/focal/centre head the refined tokens.
  This tests whether later contextual features benefit from another pass while
  leaving the early spatial evidence available to the decoder.
- With `h` the block-8 output and `F` the shared four-block stack, use
  `h + tanh(g) * (F(h) - h)` before final normalization. One scalar gates the
  whole update, including CLS. Initialize `g = 0`: with the same weights D
  starts at the baseline prediction. The gate can learn on step one because
  `tanh'(0) = 1`; shared weights already receive first-pass gradients.
  Use 2e-4 for the gate and heads, 1e-5 for the pretrained backbone.
- **E (`Detail12`):** use the actual pretrained blocks 9–12 after block 8.
  Tap 2/4/6/12 and pool at 12. Both variants spend twelve block evaluations on
  the same tokens; D adds one parameter to the baseline, E adds four blocks.
  E also gets deeper pretrained features, as it would in a deployment comparison.
- **First-pass loss:** omit it. At initialization the ordinary final loss already
  supervises the first pass. A second decode costs memory and trains for an
  early exit we do not use. Keep the baseline canonical depth and camera losses.
- **Decision:** compare against `detail_depth` and E at 8,000 steps on paired
  seeds/batches, original zoom 0.8–1.25, identical token budget and heads.
  Keep D if its unknown-camera mean dev AbsRel beats the baseline beyond seed
  variation and is competitive with E at fewer stored parameters. Check each
  dev set, sharp-depth edges, crop focal ratios (targets 1.25/1.60), and NYU
  focal error for regressions. Report measured MPS latency and peak memory:
  shared weights save storage but do not remove second-pass computation.
  Zero the trained gate at evaluation to verify that refinement contributes.
  A nonzero gate alone, or a one-seed win at 2,000 steps, is insufficient.
