# Gate 1 fresh panel
Each family is fixed before any prediction is made on it, and no family is scored until all three are fixed. Every image passes through MoGe's evaluation geometry (`code/recenter.py`).

| Family | Images | Sites | Truth | Licence | Prepared by |
|---|---:|---:|---|---|---|
| ZEDD public validation | 46 | 46 scenes | dense laser scan, z-depth; checked for planarity, z fits better than range on 33 of 37 flat patches | CC BY 4.0 | `prep_zedd.py`; f/16, focus run 5. val_0004, 0015, 0028, 0042 were viewed and removed |
| RELLIS-3D | 200 | 20 time blocks from 5 drives on **one campus** | Ouster lidar, sparse (about 1% of pixels), motion-compensated | CC BY-NC-SA 3.0 | Sonnet agent, reviewed; calibration of 2026-12-22 |
| FIORD | 92 | 4 scenes on **one campus** (Kitchen, Building, Hall indoors; Bridge outdoors) | Faro laser scan, dense; 70 degree pinhole views cut from a calibrated fisheye | CC BY 4.0 | Sonnet agent, reviewed |

- RELLIS-3D blocks are not independent places. Its interval will be too narrow; read it as one site type.
- RELLIS-3D motion compensation was added by the agent and accepted on overlays before scoring. `rellis_nocomp` is a sensitivity check only.
- Oxford Spires, RealX3D/ZuriPano and Holo360D stay unscored.

**Exposure.** ZEDD, FIORD, RELLIS-3D and Oxford Spires are not listed as training data for UniDepthV2, UniK3D, FoundationGeo-1.1 or MetricAnything. Parts of the MetricAnything and UniK3D appendices were read only through a summary. "Not listed" is not "unseen".
**All four members list Argoverse 2** (MetricAnything by citation), and at least three list ARKitScenes. Gate 2 on those sets is in-distribution for the teachers.

**Hashes** (first 16 hex digits of sha256; index file, then all image files joined in sorted order), taken 2026-12-23 while the prediction jobs were still queued.

| Panel | index | images |
|---|---|---|
| zedd | 20ce64e14f953778 | 3a9c08a08aa0e1cd |
| rellis | bc25e7ff00e72ecf | ef85de8730521171 |
| rellis_nocomp | bc25e7ff00e72ecf | c016dd9ea588425d |
| fiord | 00b7ab658c5e9af4 | 7d7c268c17c3539e |

**Order of work.** Predictions for ZEDD and RELLIS-3D may run while FIORD is prepared; `code/g1_predict.sh` writes them without scoring. `arms.py gate1` and `gates.py gate1` run once, over all families. If FIORD fails its data review, it is dropped for that reason before any score is seen, and that is reported.

**FIORD review (2026-12-23, before any FIORD prediction).** Accepted.
- *Scale is ours, not the authors'.* The released reconstructions have arbitrary units. Each scene was fitted to its laser scan twice (points to cloud; photo features to renders of the scan). The two scales agree within 0.4%. They share the scan and the intrinsics, so they are not fully independent.
- *Checked by eye:* depth edges over 24 panel views (6 per scene) and 8 check images. Edges follow walls, frames, poles and rooflines in all four scenes.
- *Dropped for data reasons:* MeetingRoom (furniture changed), Night (no scan), Upstairs, Corridor and Building_Out (fit failed), and 4 single views. The view thresholds (8% or 12 px) were chosen after the agent saw the per-view alignment numbers, but before any depth model ran.
- *Weak points:* glass shows the surface behind it; Kitchen has little photo-to-scan checking; four borderline views have 8 to 10 px offsets.

**How FIORD enters the decision.** One family, four sites, equal weight per site, as the directive counts it as one provider. Four sites on one campus give a poor interval.

**Side analyses, fixed now. None can change the verdict:** (1) FIORD split into indoor and outdoor; (2) without Kitchen; (3) without Building_In_02, Building_In_19, Hall_In_20 and Bridge_Out_00; (4) `rellis_nocomp`; (5) each family left out in turn.
