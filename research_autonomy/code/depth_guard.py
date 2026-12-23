"""Guard for the depth maps of the models. models.py and predict.py use it, so every run that goes through them has it. Use and merging: DEPTH_GUARD.md

A map of the wrong shape, or without any usable value, stops the run with BadDepth. Nothing is stretched to fit, except for a model listed in OUTPUT_SIZE."""
import functools
import sys

import cv2
import numpy as np

# The only models whose map may be resized: load() name -> rule (photo height, photo width) -> (map height, map width) of the raw output.
# Empty on purpose: all seven models of models.py return the photo's size. Read in their code; seen in real runs too, except for moge3, which cannot be loaded in our environment (flex_gemm is missing).
OUTPUT_SIZE = {}


class BadDepth(RuntimeError):
    """`where` (the photo) may be filled in later by whoever knows it."""
    def __init__(self, model, where, found, expected, usable, size):
        super().__init__(model, where, found, expected, usable, size); self.model, self.where, self.found, self.expected, self.usable, self.size = model, where, found, expected, usable, size

    def __str__(self):
        return (f"{'wrong shape' if self.found != self.expected else 'no usable value'} of a depth map. Model: {self.model}. Photo: {self.where or 'not named by the caller'}. Found: {self.found}. Expected: {self.expected}. "
                f"Usable values: {self.usable} of {self.size} ({100*self.usable/max(self.size, 1):.1f}%). The map was neither resized nor scored; see code/DEPTH_GUARD.md")


def require(depth, hw, model, where=None):
    """Return the map untouched if its shape is hw = (height, width) and it has a usable value (finite and above zero). Otherwise stop."""
    hw = tuple(int(v) for v in hw); n = int(np.count_nonzero(np.isfinite(depth) & (depth > 0)))
    if depth.shape != hw or n == 0:
        raise BadDepth(model, where, tuple(depth.shape), hw, n, int(np.prod(depth.shape)))
    return depth


def check(depth, hw, model, where=None):
    """For a model's raw map; hw is the photo's size. Returns the map at the photo's size, or stops. Only a model in OUTPUT_SIZE is resized, and only from exactly its declared size."""
    if model not in OUTPUT_SIZE:
        return require(depth, hw, model, where)
    return cv2.resize(require(depth, OUTPUT_SIZE[model](*hw), model, where).astype(np.float32), (int(hw[1]), int(hw[0])), interpolation=cv2.INTER_NEAREST)


def saved_hw(hw, side):
    """Size of the maps that predict.py --maps --mapsize=<side> saves for a photo of size hw. For reading one: require(np.load(p), saved_hw(photo size, side), model, p)."""
    k = min(1, side/max(hw)); return round(hw[0]*k), round(hw[1]*k)


def require_saved(depth, hw, model, where=None):
    """For a map read from disk before it is stretched to hw = (height, width) of the photo or of its truth. A saved map may be smaller, but it must have the same proportions up to rounding. Otherwise stop."""
    k = max(depth.shape)/max(hw); want = tuple(round(v*k) for v in hw)
    if depth.ndim != 2 or max(abs(a-b) for a, b in zip(depth.shape, want)) > 1.5+k/2:         # rounding of the saved map, of this size and of a coarse truth
        raise BadDepth(model, where, tuple(depth.shape), want, int(np.count_nonzero(np.isfinite(depth) & (depth > 0))), int(np.prod(depth.shape)))
    return require(depth, depth.shape, model, where)


def no_needless_padding(old):
    """UniDepthV2's get_paddings without its fault (DECISIONS.md D79). It asks for a width of int(H*(W/H)). For about 5% of the sizes inside the allowed aspect ratios this is W-1, and the model returns a map one pixel wide.
    Inside these ratios no padding is meant; the makers' later UniK3D code has it that way. Every other size still goes through the makers' own function."""
    @functools.wraps(old)
    def get_paddings(original_shape, aspect_ratio_range):
        h, w = original_shape; lo, hi = aspect_ratio_range
        return ((0, 0, 0, 0), (h, w)) if lo <= w/h <= hi else old(original_shape, aspect_ratio_range)
    return get_paddings


def repair_unidepth(net):
    """Put the repair into the loaded UniDepthV2 module: in memory only, once per process. The makers' files stay as they are."""
    u = sys.modules[type(net).__module__]
    if not hasattr(u.get_paddings, '__wrapped__'):
        u.get_paddings = no_needless_padding(u.get_paddings)
