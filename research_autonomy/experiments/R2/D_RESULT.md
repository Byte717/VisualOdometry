# R2 Block D result: the control fails, by overfitting (2026-12-23)
**What it is:** a copy of MoGe-2's encoder and scale head, trained on real metric depth; the geometry stays frozen MoGe-2. In the style of MAGE. 16,540 training views from 849 sites and **two camera types** (ARKitScenes, Argoverse 2). 3 seeds. Protocol: raw, no intrinsics, exposed benchmark panels, scene bootstrap.

| | MoGe-2 \|e\| | control | gain, % |
|---|---:|---:|---:|
| Seven benchmark sets, equal weight | .145 | .203 (seeds .206, .202, .200) | **-40.1 [-58.1, -22.6]** |

Per set, %: NYUv2 -48.5, KITTI +63.1, ETH3D -253.9, iBims-1 -70.1, DDAD +3.8, DIODE -123.4, HAMMER +29.5.

## Is it a bug?
I had said a correct implementation must win on unseen scenes of its own two training datasets. **It wins on one and loses on the other.**

| Unseen scenes, 3 seeds | Images / scenes | MoGe-2 | control | gain, % |
|---|---|---:|---:|---:|
| Argoverse 2 | 799 / 20 | .098 | .084 | 13.7 [1.1, 23.5] |
| ARKit, same frame type as training | 391 / 20 | .082 | .097 | -17.8 [-34.3, -4.0] |
| ARKit video frames | 800 / 20 | .076 | .106 | -40.6 [-61.1, -21.8] |

So I compared the training and scoring code paths directly (`code/d_diag.py`, seed 0, 120 random images per group, `block_d_diag.json`):

| Group | MoGe-2 | control, training path | control, scoring path |
|---|---:|---:|---:|
| training images, ARKit full / crops | .076 / .149 | .051 / .050 | .053 / .051 |
| training images, Argoverse full / crops | .081 / .253 | .021 / .028 | .021 / .031 |
| unseen ARKit | .081 | .091 | .091 |
| unseen Argoverse | .098 | .077 | .093 |

- **No path bug:** the two paths differ by .006 to .013 for the trained model, and training images improve through both.
- **Overfitting:** the correction works on training sites and does not carry to new sites of the same dataset.
- Three quarters of the training views are random zooms, where frozen MoGe-2 reads far too near (mean -.25 on Argoverse, -.13 on ARKit). Much of what was learned is a correction for zoomed crops, not for ordinary photos.

## What this does and does not show
- It shows that **this recipe at 849 sites and two cameras** is not a usable control.
- It does **not** show that a separate scale backbone fails. MAGE uses far more data. A weak recipe (crop mix, learning rate, no early stopping on held-out sites) is not excluded.
- MoGe-2 probably trained on both datasets, so its baseline on their "unseen" scenes may be flattered.
- Queue item 3 (sites, not frames) required Block D to work. It did not, so that item is not triggered.
