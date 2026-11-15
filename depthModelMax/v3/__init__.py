"""DepthModelMax V3: Scale-Geometry Token Transformer (SGTT) for monocular metric depth.

Three controlled architectures on one shared DINOv2-L feature pyramid:

* DirectDepth     (``arch='direct'``):   direct metric log-depth decoder + high-resolution refinement
* ScaleDepth      (``arch='scale'``):    relative log-depth r(x) + camera-aware global scale g + local s(x)
* GeometryFormer  (``arch='geometry'``): ScaleDepth + learned 3D surface (plane) tokens and a gated
                                          freeform/structured depth fusion

Everything V3 lives in this package; V2 (``depthModelMax/v2``) and the original baselines are untouched.
V2's cache/data utilities and pinhole-camera helpers are reused read-only. See README.md.
"""

CODE_VERSION = 'v3-sgtt-1'
