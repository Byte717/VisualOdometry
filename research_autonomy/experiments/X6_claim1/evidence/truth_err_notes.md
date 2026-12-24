# Notes on truth_err.py (second measure, dataset session)
2026-12-23. Not reviewed yet. Only `sim` has run on real files; `truck` and `wander` have never run on any scene.

## Hidden-point filter
- A cloud point is put into the photo. Cells are 8 x 8 pixels, and each cell keeps its nearest depth.
- Around the point's cell there are four corner blocks of 4 x 4 cells (its own row and column are left out).
- The point is called hidden if at least 3 of the 4 blocks hold a depth more than 3% nearer than the point.
- In the code: `(s, r, tol, need) = (8, 4, .03, 3)`, saved in logs/truth_filter.json on ilab3.

## How the setting was chosen
- 40 synthetic rooms of Infinigen2 (training data) with exact depth, 1280 x 720 pixels, focal length 600 pixels.
- 36 settings were tried. Rule fixed before the run: keep at least half of the visible points, then take the lowest 95th percentile of the depth error.
- The same rooms chose the setting and gave the shares below, so the shares are slightly too good.

## Result (median over the 40 rooms)
| Cloud from | Points over 5% off, no filter | With the filter |
|---|---:|---:|
| the whole path (7 views) | 12.6% | 5.0% |
| one other viewpoint | 8.1% | 6.3% |

- Visible points kept: 72%. Hidden points kept: 27%.
- Half of all points are under 0.05% off in every distance band, with and without the filter. The rest is a tail from surfaces behind.
- So a median hardly moves, and a mean or a root mean square does.
- These rooms are not laser clouds: no noise, no moving people. They show only the see-through error.
