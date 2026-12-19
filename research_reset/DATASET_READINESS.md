# Dataset preparation readiness (session 2)

Legend — **Conv.**: conversion primitive implemented and unit-tested on synthetic fixtures (`training/adapters.py`); **Real**: verified on a real sample (none yet — no dataset downloads were authorised); **Deps**: packages missing from the shared environment (to install on the GPU machine, not here). Weights/label types/metric flags are the published MoGe-2 values (checked by test). Licences: [K] = recalled, verify before use.

| Dataset | Weight | Label | Metric | Raw convention (pitfall) | Conv. | Real | Deps | Licence [K] | Split unit |
|---|---|---|---|---|---|---|---|---|---|
| BlendedMVS | 12.0 | B | no | PFM depth, MVS scale | reader tbd | no | — | CC BY 4.0 | scene |
| Taskonomy | 10.0 | B | yes | PNG16 1/512 m, 65535 invalid; **depth_euclidean is range** | yes | no | — | Taskonomy terms | building |
| ARKitScenes | 8.6 | B | yes | PNG16 mm | yes | no | — | Apple non-commercial | visit (exclude V6-locked) |
| Argoverse2 | 7.4 | C | yes | LiDAR sweeps + calibration | yes | no | pyarrow | CC BY-NC-SA 4.0 | log (exclude V6-locked) |
| Waymo | 6.4 | C | yes | TFRecord range images | yes (projection) | no | waymo tools | Waymo non-commercial | segment |
| MegaDepth | 5.6 | C | no | HDF5, SfM scale | reader tbd | no | h5py | CC BY 4.0 | scene |
| IRS | 5.6 | A | yes | EXR **disparity** | yes | no | OpenEXR | research | scene |
| Hypersim | 5.0 | A | yes | HDF5 **range** (distance to camera centre) | yes (range→planar) | no | h5py | CC BY-SA 3.0 | scene |
| TartanAir | 5.0 | A | yes | npy planar m | yes | no | — | CC BY 4.0 | env/trajectory |
| ScanNet++ | 4.8 | B | yes | PNG16 mm; DSLR fisheye (undistort) | partial (undistortion tbd) | no | — | application | scene |
| ObjaverseV1 | 4.8 | A | no | renders | renderer | no | Blender | per-asset CC | object |
| Structured3D | 4.8 | A | yes | PNG16 mm | yes | no | — | application | scene |
| MidAir | 4.0 | A | yes | float16 PNG **range** | yes (range→planar) | no | — | CC BY-NC-SA 4.0 | trajectory |
| ApolloSynthetic | 4.0 | A | yes | to confirm | no | no | — | research | sequence |
| GTA-SfM | 2.8 | A | yes | HDF5 | reader tbd | no | h5py | research | sequence |
| UrbanSyn | 2.1 | A | yes | EXR | reader tbd | no | OpenEXR | CC BY-SA 4.0 | sequence |
| Synscapes | 2.0 | A | yes | EXR | reader tbd | no | OpenEXR | registration | image |
| UnrealStereo4K | 1.7 | A | yes | NPY **disparity** | yes | no | — | research | scene |
| KenBurns | 1.6 | A | no | EXR | reader tbd | no | OpenEXR | CC BY-NC-SA 4.0 | scene |
| MatrixCity | 1.3 | A | yes | EXR cm | reader tbd | no | OpenEXR | research | block |
| MVS-Synth | 1.2 | A | yes | EXR | reader tbd | no | OpenEXR | research | sequence |
| Synthia | 1.2 | A | yes | PNG16 cm | yes | no | — | CC BY-NC-SA 3.0 | sequence |
| EDEN | 1.2 | A | no | to confirm | no | no | — | research | scene |
| A2D2 | 0.8 | C | yes | LiDAR (camera frame) | yes | no | — | CC BY-ND 4.0 | drive |

## Summary
- **Implemented and tested:** the MoGe on-disk format writer, the unmodified upstream loader/augmentation on fixtures, scene-isolated split indices, and conversion primitives covering every depth convention in the mixture (PNG16 units, range→planar, disparity→depth, LiDAR→planar projection).
- **Not ready:** no dataset has been converted from a real file; readers for HDF5/EXR/PFM formats depend on packages to install on the GPU machine; ScanNet++ DSLR undistortion and Waymo range-image decoding are not implemented.
- **Unverified availability:** MoGe-2's refined real-data labels (`depth_completed.png`, referenced by the published config); if unavailable, B/C label types use raw sensor/scan depth (documented deviation from the published recipe).
- **Minimum pilot subset:** see STAGED_PILOT.md (Stage 2 uses ≈ 6 datasets / ≈ 30 k frames, chosen to cover all three label types and every depth convention).
