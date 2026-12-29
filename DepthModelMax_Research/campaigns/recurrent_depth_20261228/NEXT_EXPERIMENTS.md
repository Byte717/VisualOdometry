# Next experiments (written 2026-12-28 ~21:15, after the owner's review)

Owner's direction: they expect the designs not to beat MoGe-2; study why before iterating; then mix design changes with
more data on the RTX 4080; try a bigger model; take the best parts of the reference designs without copying them.
Watch progress with `./progress` (or `./progress -w`) from the repository root.

## What the finished runs say (8,000 steps, one seed each, RTX 4080; development = ARKit + Hypersim; raw AbsRel, camera unknown unless said)

| design | dev | dev, true camera | dev, per-image scale fixed | NYU | NYU, true camera | weights | inference GFLOP |
|---|---|---|---|---|---|---|---|
| MoGe-2 copy | .227 | .216 | .112 | .151 | .137 | 35.1 M | 351 |
| base design | .269 | .272 | .157 | .274 | .213 | 15.8 M | 63 |
| looped x4 (seed 1) | .270 | .273 | .152 | .259 | .225 | 17.5 M | 68 |
| Depth Pro copy without focal net | .271 | .270 | .165 | .175 | .175 | 46.0 M | - |
| ray range | .278 | .278 | .159 | .262 | .240 | 16.0 M | - |
| Depth Pro copy | .310 | .277 | .168 | .238 | .173 | 67.7 M | 146 |

Observations (not yet causes):
- The comparison is not like for like. The MoGe-2 copy has 2.2 times the weights and 5.6 times the computation of the base design, and
  trains with MoGe-2's losses (global plus local scale-free patch terms); our designs use per-pixel log error, edges and camera.
- The base design trails most in shape (.157 against .112), by more than in total error.
- The Depth Pro copy is the largest model here, so its size is not what holds it back. Hypothesis: its views are only 128 px.
- Knowing the camera barely changes development error; it matters on NYU. A better focal estimate helps unfamiliar cameras,
  not the development gap.

## Order of work once the current runs are in
1. **Diagnose, no new designs yet.**
   - D1 loss swap: base design with MoGe-2's losses, and MoGe-2 copy with our simple loss (2 runs). Separates loss from network.
     `detail_local` in the study queue is a partial version (local shape term only).
   - D2 size match: base design grown to the MoGe-2 copy's computation (all 12 encoder blocks, finer features; then a ViT-B
     encoder for both). `detail12` in the study queue is the first step. The card has about 12 GB free at batch 8.
   - D3 where the error sits, from saved predictions and `extras.py`: depth range, edges against flat areas, per scene.
2. **Combine what D1-D3 support** (for example: affine-invariant shape with a separate size head, MoGe-like losses, a focal
   branch). More looped passes only if 4 passes beat 1 (study comparison R2).
3. **More data.** Now 9,049 indoor photos (6,649 ARKit, 2,400 Hypersim), each seen about 7 times in 8,000 steps. Proposed:
   about 4 times as many, about 16 GB of downloading (ARKit cap in `frames.py` must be raised), stored beside the current set
   so queued runs keep their data. Needs the owner's yes. Then a 1x against 4x run of the two best designs.

Every design will have run once (seed 1) by early 2026-12-29: a point to decide whether to finish seeds 2 and 0.
