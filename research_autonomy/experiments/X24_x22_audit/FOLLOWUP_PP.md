# X24 follow-up: does the principal-point convention explain the KITTI cell? Written 2026-12-25 00:05 EST, before the rerun

**Question.** X24's one KITTI cell that missed "same" is UniK3D-L with the true camera: middle |d| .00200, mean d -.00148. Does it come from the half pixel in the principal point given to the model?
- X22 gives `K = intrinsics x (W, H)` (`code/x22/run.py` l. 96).
- X24 gives `cx = uW - .5`, `cy = vH - .5` (`code/x24_io.py`, `K_pixels`).

**Approved by** the team lead, 2026-12-25 about 00:00 EST: at most .02 GPU h, in Slurm or on an idle lab desktop (the owner said "Yes, idle desktops OK").

**What is known before the rerun.** I read the two Uni models' own code on iLab before writing this note. It is CPU-only reading, not a test:
- **UniK3D.**
  - `unik3d/utils/coordinate.py` l. 5-6: `coords_grid` puts pixel centres at `linspace(0.5, w - 0.5, w)`.
  - `unik3d/utils/camera.py` l. 101-105: `get_rays` unprojects that grid with K.
  - `camera.py` l. 91-94: `resize` multiplies cx by the factor with no half-pixel offset.
  - `unik3d/models/unik3d.py` l. 346: inference builds the rays with `get_rays`.
- **UniDepth** has the same convention: `unidepth/utils/coordinate.py` l. 5-6, and `utils/camera.py` l. 88-92.
- So both packages place the centre of pixel i at i + .5, and the principal point they expect is `u W`, X22's convention. X24's `- .5` moves it by half a pixel from what the makers intended.

**Rerun (`code/pp_check.py`).**
- Model: UniK3D-L with the true camera, on X24's 56 KITTI photos (frame W, the main sample).
- Arm **A**: X22's convention, `K = intrinsics x (W, H)`.
- Arm **B**: X24's convention, the control.
- The arms alternate photo by photo in one process on one GPU.
- Reading, truth and score are X24's own (`x24_io`). The weights and wrapper are `models.load('unik3d')`, as in X24.

**Marks, fixed now.**
- **Control (needed for any mark):** B against X24's stored UniK3D-L K errors (`records/x24_unik3d.jsonl`): middle |d| at most .0005. That is X24's measured noise floor for this model and camera across runs (.00037).
- **PASS, the convention explains the cell.** Both of these hold:
  1. A against X22's errors is "same" by X24's frozen cell rule: middle |d| at most .002, largest |d| at most .02, and fewer than two photos above .02.
  2. The paired mean of e_A - e_B on the 56 photos, on the same GPU, lies within .0005 of +.00148, X24's mean shift with the sign turned: [+.00098, +.00198].
- **KILL:** the control holds, and condition 1 or condition 2 fails.
- **No mark:** the control fails, or a map is lost.

**Limits.**
- At most .02 GPU h, enforced by a 70 s `timeout` on the whole process, imports and loading included. If the timeout cuts it, the mark is given on the photos done (at least 40 of 56 needed), alternating A and B. Otherwise no mark.
- One run. Nothing else is rerun. HAMMER's photo `scene5_traj1_naked_1/000240` stays unexplained (the team lead: no more GPU for one photo).

**What it would change.**
- If PASS: X24's KITTI CLOSE comes from X24's own half pixel, and X22's convention is the one the makers intended. The paper's Uni-with-K cells (Table 5 K and K+, X25) then carry no bias from this. X24's mark stays CLOSE as frozen, with the cause named.
- If KILL: the cause is not the convention, and the KITTI cell stays unexplained.
