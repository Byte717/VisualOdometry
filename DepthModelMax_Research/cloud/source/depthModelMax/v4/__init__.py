"""DepthModelMax V4: autonomous metric-depth research system (GPSD: Geometry-Preserving Selective Distillation).

Single RGB image in, dense metric depth (meters) out. No visual odometry, no video, no multi-frame inference.
V2 and V3 are untouched; V4 reuses their dataset caches, pinhole-camera helpers, metric code and process helpers
read-only. See README.md and IMPLEMENTATION_AUDIT.md.
"""

CODE_VERSION = 'v4-gpsd-1'
