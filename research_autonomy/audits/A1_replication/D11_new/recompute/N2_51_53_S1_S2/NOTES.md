# N2_51_53_S1_S2: blind recomputation notes (D11_new)

61 rows; 56 computed, 5 cannot (M477.w2, M479.w1, M479.w3, M485.w3; M179.5 carries only an interval). Values in `recomputed.json` (`items.json` = the items alone).

## Method
- e per photo as stored: `results/dimed_errors/errors_44runs.npz` (published runs, cut photos), `results/x22/records.jsonl.gz` frame W (whole photos of six benchmarks; DIODE keeps its published errors), `experiments/R2/gate1_records/*.jsonl.gz` (`e_med`; ZEDD, RELLIS-3D, FIORD), and TUM-Ref uncut runs read from iLab `results/tumref` (copies in `ilab_raw/tumref_whole/`).
- Places as in Table 4: NYUv2 index//8 (157), DDAD frame//80 (50), KITTI 28 drives, ETH3D 10, iBims-1 100 photos, DIODE 20 scans, HAMMER 7, ZEDD 46, RELLIS-3D 20 blocks, FIORD 4. These counts match the stored labels and Table 4. Real units: 215 NYU rooms (PU1's private room-id table), 23 DDAD drives (X20 scene times, 60 s rule), 6 DIODE scenes.
- Lines: MoGe = mean(moge2, metricanything_pointmap), Uni = mean(unidepth_v2, unik3d), per photo, then the mean over the photos of each place. c and c_place as in section 3.3, RMSE cut against the better line chosen in each draw.
- Gains: 100(1 − M_model/M_ref), with |e| averaged over photos equal within a place, places equal within a set, and sets equal.
- Intervals: stratified place bootstrap, 10 seeds × B = 1000, percentile; mean and sd over seeds. Exact enumeration (all n^n draws) for HAMMER, ETH3D and FIORD in the Table 4 statistics. t intervals (6 df) over the seven set values.
- NYUv2 camera-guess split (M263): LS2 RULES decomposition, N = mean(x_a x_b), Ncc = mean(c_a c_b), Nx = cross terms, c = U − K on centred place means; F_pure = Ncc/N, F_id = (Ncc+Nx)/N.
- HAMMER (M259.14/15): X28 step 2a per-pair ln(|t_PnP|/|t_robot|), per-scene median, largest |median|; step 2b per-frame ln(truth/D-ToF), per-scene median, in the two scenes with the largest model offset (scene10, scene5).

## Readings and ambiguities
See `ambiguities` in recomputed.json. The main ones:
- RELLIS file: rellis.jsonl.gz is primary and rellis_nocomp is the alternative.
- M179.5: bootstrap is primary and exact is the alternative.
- "Largest Depth Pro 2" read as depthpro2_h.
- M251.6/7: the plain t prediction interval is primary. The Fisher-z alternative was found only after comparing with the printed value.
- M263 ranges: read as running over the feedings and over the PU1 groupings, with B* = 256 by my implementation.
- M485.w4: share of the net change (1.50) is primary; share among the sets that worsen (1.0) is the alternative.
- M158.w3: photos equal within a set (6) is primary; places would give 7.

## Disclosures
- Inspecting file structure showed me three things: the header "groups": 23 in scene_drives.json (the count was then recomputed from the per-scene times), 215 rooms in r0_official.json, and per-model MAE aggregates in R2 parity.json (not used).
- No forbidden file was opened. No other replicator's folder or A1 recomputation was read. I wrote nothing outside this folder.

## Files read
Listed in `files_read` of recomputed.json.
