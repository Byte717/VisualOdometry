# Depth guard: no wrong map gets a number
**What it does** (`depth_guard.py`, used by `models.py` and `predict.py`)
- Every map from `models.load(name).predict(...)` must have the photo's size and at least one usable value (finite, above zero). Otherwise the run stops with `BadDepth`. The error names model, photo, both shapes and the share of usable values. `predict.py` writes no line for that photo.
- Nothing is resized to fit. The one exception is a model listed in `OUTPUT_SIZE` with its known output size. The list is empty: no model needs it.
- UniDepthV2's padding fault (D79) is repaired when the model is loaded, in memory. All other photo sizes give the same maps as before.
- `predict.score(d, g)` wants equal shapes. If the truth is kept at another size than the photo, pass the photo's size: `score(d, g, (h, w), model, photo)`.

**In a new script**
- `o = m.predict(rgb, K, where=photo_id)`. No check and no resize of your own.
- If you call the inner net (`m.m.infer`): `d = depth_guard.check(d, rgb.shape[:2], model, photo_id)`, with `d` a numpy array.
- Reading a saved map: `require_saved(np.load(p), (h, w), model, p)` with the size of the photo or of its truth. It stops if the proportions differ by more than rounding. `arms.py` and `b_panel.py` do this. Three scripts of closed tests still stretch saved maps without a check (`b1_ruler.py`, `b3_objects.py`, `prep_ms.py`): do not reuse them without adding it.
- **One photo with a bad map stops the whole run, and a restart stops there again.** Each protocol must say beforehand what happens to such a photo.
- Use `models.load`, not `models.build`: only `load` repairs UniDepthV2.
- A new model: run it on several sizes. Add it to `OUTPUT_SIZE` only if its code gives another size on purpose.

**Tests:** `python test_depth_guard.py` (no weights). With a GPU, old code against new: `python test_depth_guard.py gpu <old code dir> <out json>`.

**Merged on 2026-12-23** (D93), when no test that uses these files was running
1. `depth_guard.py`, `models.py`, `predict.py`, `arms.py`, `b_panel.py` and `test_depth_guard.py` belong together on the cluster too. `models.py` does not start without `depth_guard.py`.
2. Use new output folders for UniDepthV2. `predict.py` skips photos that already have a line, also a wrong one from the old code.
3. `lens_repair.py` compares the old padding with the new one. To repeat it, use the code before the merge (e36ee45).
4. K53 and K1b wrote the checksum of the old `models.py` into their results. To repeat them exactly, use their commits.
5. Stopped tests (K11, K18) would use the new files when they go on. K11's frozen script does not change; its members' maps are then checked by themselves.
