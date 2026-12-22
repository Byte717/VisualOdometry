# E015 — Trace a localized appearance nuisance through frozen MoGe-2

**Question:** When a local radiometric change leaves the scene and camera fixed, do corrupted predictions elsewhere travel through the global scale token, the spatial features associated with the altered pixels, or the remaining spatial stream? Cross-resolution token transplants confound the camera/RGB grid; this same-image, fixed-grid intervention does not. The known unmodified view is used only to diagnose causal leverage; it is not available to a deployed method.

On the eight frozen S12 development groups, apply a smooth local color/exposure transform to the existing RGB, with fixed window center at normalized `(x=.28,y=.52)`, raised-cosine support halfwidth `.14` and halfheight `.22`. Use `(.60 * R^1.35, .82 * G^1.35, .98 * B^1.35)` inside the window with continuous blending. No geometric warps, changed pixels outside this window, camera inputs, or model training. Same checkpoint and common RGB raster, unknown intrinsics at 1,200 tokens. Replay both official ViT-L and the ordinary R158@384. Freeze the following readouts:

1. Clean anchor and transformed RGB.
2. Restore only the clean image's CLS token in the transformed feature tensor.
3. Replace the transformed spatial features with the clean ones at the same locations inside the window, weighted by the projected cosine mask; keep transformed CLS.
4. Add the identical masked spatial activation difference shifted horizontally by half the patch grid (exact norm, wrong location).
5. Use clean spatial features everywhere but retain transformed CLS, an upper-bound diagnostic for spatial influence.
6. On the exact same transformed depth output blend the clean log-depth into just that window, with the same fractional mask (stock U inference before score). This is the output-space and zero-outside-change control. Keep invalid pixels on the same common support.

Score raw and aligned AbsRel, RMSE, long-range log ratios, dense boundary scores and normals and paired valid support. Also quantify clean-anchor log-depth drift separately in the patch core (`mask ≥ .5`) and remote support (`x≥.55`, outside any perturbed image pixels). Retain scale multiplier, focal and axial shift to distinguish gauge from dynamic shape. Record full-scene global-patch and spatial-residual norms, not just the corrected sites. A localized feature rescue requires same-location over wrong-location improvement in remote anchor agreement and compatible GT shape results on both development families; these scenes were previously scored and cannot qualify transfer. Full-feature and clean RGB controls provide an upper bound and a branch identity check. At most 450 seconds under the shared lock, one model at a time with atomic per-scene/checkpoint receipts.

Preflight confirmed that S12 encodes the full staged RGB raster and decodes on a smaller known label raster. Preserve this existing input convention for all arms; resample only the scoring-window weights. Verify the exposed decoder against stock model forward on the full RGB raster before overriding output size.

The first MPS pass failed before scoring because MPS area pooling does not accept the non-divisible RGB and token grids. Run the same area pooling on CPU for the small weight map and return the weights to MPS; use the same readout comparisons and preserve the failed log.
