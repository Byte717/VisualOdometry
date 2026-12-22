# Reserved indoor confirmation: paired defocus

**Reservation:** 2026-12-22, before any model output in these rooms. This family is for confirmation only; no optimizer inputs, rankings, threshold tuning or reuse as final. The existing S12 development groups remain the development panel. A final indoor and a final outdoor family independent of this confirmation and historical cohorts have not yet been acquired.

**Source and groups.** [Pinned revision](https://huggingface.co/datasets/ToferFish/RealX3D/tree/64e24d43fcb8cc7ee5ebdb8d5ecf2980c36b431f). The [paper](https://doi.org/10.1007/s11263-026-02963-4) reports 18 physical rooms; the [geometry index](https://huggingface.co/api/datasets/ToferFish/RealX3D/tree/64e24d43fcb8cc7ee5ebdb8d5ecf2980c36b431f/pointclouds) has 18 named room meshes. Join the names of the [mild](https://huggingface.co/api/datasets/ToferFish/RealX3D/tree/64e24d43fcb8cc7ee5ebdb8d5ecf2980c36b431f/raw_4/defocus_mild) and [strong](https://huggingface.co/api/datasets/ToferFish/RealX3D/tree/64e24d43fcb8cc7ee5ebdb8d5ecf2980c36b431f/raw_4/defocus_strong) public indexes to the geometry index. Building-level grouping and upstream foundation-model exposure are unknown; no claim of their independence.

| Reserved room ID | Planned common RGB pair | Planned label |
|---|---|---|
| Chocolate | `train/0001.JPG`, mild and strong | `depth/0001.png` |
| Cupcake | `train/0001.JPG`, mild and strong | `depth/0001.png` |
| GearWorks | `train/0001.JPG`, mild and strong | `depth/0001.png` |
| Laboratory | `train/0001.JPG`, mild and strong | `depth/0001.png` |
| Limon | `train/0001.JPG`, mild and strong | `depth/0001.png` |
| MilkCookie | `train/0001.JPG`, mild and strong | `depth/0001.png` |
| Popcorn | `train/0001.JPG`, mild and strong | `depth/0001.png` |

`Ujikintoki` is excluded in every condition and at every resolution. Repeated scene names outside defocus stay reserved; relationship to any newly discovered alias of these rooms must be checked before assigning other roles. Publisher-owned split names select camera views only and do not affect this campaign's roles.

**Eligibility, before scoring:** Require exact image and depth membership, matching pose and intrinsics under both conditions, decoding at the documented raster sizes, and nonempty common measured depth support. Apply the verified E018 track-coordinate convention only where reproduction checks pass. Require at least 64 shared laser/track observations, median quarter-grid reprojection below one pixel, and at most 1% median relative discrepancy with the declared axial format after independently fitting the COLMAP scalar in the codec audit. The fitted scalar is not a scoring input. Record failed rooms as failures with their source/transfer status. Do not replace missing views with favorable ones. Compute on the quarter JPEG grid with a single declared pixel-center mapping and 16-bit millimetres converted to axial metres. Depth maps are rendered from scanned meshes; report this provenance. Credit the authors and their paper; the card and article list MIT and CC BY 4.0 respectively.

**Reserved scoring scope:** Once an independently developed candidate is frozen, compare it against untouched official ViT-L and ordinary R158 at the same U/1,728-token input budget on exactly the same images and valid GT pixels. Report each room's two conditions, paired coverage and failures, raw and median-log-aligned AbsRel, RMSE, jump/boundary metrics, normals with label-grid calibration, wide ratios, and room-level paired uncertainty. Report complete room counts and label coverage. A confirmation can gate only an already frozen candidate; it cannot select one.

**Staging completed:** All seven rooms and both conditions passed the predeclared codec eligibility, recorded before scoring in the [E019 receipt](../experiments/E019/done.json). Selected source assets are in the campaign's `E019/members/` scratch subdirectory; no model predictions exist.
