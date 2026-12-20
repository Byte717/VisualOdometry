# Locked-partition access disclosure (S5, 2026-12-18 ~08:50)
ETH3D scene partitions follow the V6 rule sha256("v6split1:eth3d:<scene>") mod 100 (<60 train, <80 dev, <90 confirm, else final). `pipes` maps to **final** (97) and `terrace` to **confirm** (84).
Before the bucket of each scene was checked, `pipes` (undistorted+jpg+depth archives, 383 MB, counted in the ledger) was downloaded and used for (a) the geometry-only GT validation
(`eth3d_geometry_validation_pipes.json`, moved here) and (b) building undistorted views; no foundation-model prediction was ever evaluated against it (a ViT-B cache run reached
no pipes view; killed and filtered). The `terrace` download was stopped before it started. All pipes data/views/caches were deleted; its validation numbers are NOT used anywhere in the report
except this disclosure; the Phase-1 ETH3D validation is repeated on non-locked scenes. Fix: `s5common.usable_eth3d_scene()` now refuses confirm/final scenes in every loader.
