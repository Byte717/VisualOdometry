# Why do our designs trail the MoGe-2 copy?  (written 2026-12-28 21:35, before any of these runs)

Seen before writing: development raw AbsRel .269 for our base design against .227 for the MoGe-2 copy (shape, scale fixed
per image: .157 against .112).  Found on review: the base design loads only 8 of the encoder's 12 pretrained blocks
(candidates.py), the copy all 12; and the two train with different losses.

Runs: RTX 4080, seed 0, 8,000 steps, the same 9,049 photos as the level field's long pass, whose `detail_depth__long` and
`moge_s__long` are the matched controls.

| id | A | B | asks | A refuted if |
|---|---|---|---|---|
| W1 | detail12 | detail_depth__long | do the four unused encoder blocks matter | not 5 % better |
| W2 | detail_pyramid | detail12 | does a multi-level decoder add detail ours cannot | not 5 % better, or shape not better |
| W3 | detail12_affine | detail12 | does a shape-only auxiliary loss help | not 5 % better |
| W4 | detail_patches | detail_depth__long | does MoGe-like global + local supervision transfer | not 5 % better |
| W5 | reference_simple | reference_fit | is our simple loss enough on MoGe-2's own network | (B 5 % better: the loss matters) |
| W6 | detail_vitb | detail12 | does a bigger encoder (ViT-B, 88 M weights in all) help | not 5 % better |

`reference_fit` is not trained: it scores `moge_s__long`'s weights through the differentiable camera readout that
`reference_simple` uses, so W5 compares losses and not readouts.

Primary measure and screen as in ../recurrent_depth_20261228/PREREG.md: development raw AbsRel, camera unknown, mean of
ARKit and Hypersim; at least 5 % and better on both before seeds 1 and 2.  NYU, iBims-1, DIODE are report-only.
The design proposals and reviews came from three outside models; one of their bug reports (a constructor in variants.py)
was checked and is wrong.

## Amendment 2026-12-28 22:47: extra measures (proposed by the outside Opus review)

Added while `detail12` was being scored; none of the seven runs' scores had been read.  The primary measure and the 5 %
screen above are unchanged and still decide.

Reported beside it for every comparison: size-fixed AbsRel (shape) and mean |log size error| on each development set, and
where per-photo files allow, a scene-paired bootstrap interval of the difference.  A run whose shape is at least 8 %
better on both sets with raw error not worse is reported as a **shape gain**, so that it is not filed as "no difference":
most of the raw error is overall size, which these designs do not target.  Hypersim development has only 5 scenes.
