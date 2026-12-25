# G06_sec51_table1__b: blind recomputation notes

42 rows. 37 recomputed, 5 cannot (L356.1, L356.2, L356.w2, L356.4, L592.4). Values are in `recomputed.json`. Programs: `recompute_g06b.py` (everything except the TUM-Ref averaged map), `tumref_map.py`, `assemble.py`. Intermediate results are in `rows.json` and `tumref_map.json`. Raw files copied read-only from iLab are in `raw_ilab/`.

## Method (paper section 3 unless stated)
- e per photo is the stored `e_med` (Gate 1, Gate 2, TUM-Ref) or `e` (X22), or a column of `E` (published runs). Mean |e| counts photos equally within a place, places within a set, and sets equally. Gain = 100(1 − M_model/M_ref).
- Intervals: whole places are redrawn with replacement within each set (stratified), and the same draw is used for both models. Percentile method (numpy linear). 10 seeds × B = 1000. lo/hi are the means over seeds and lo_sd/hi_sd the standard deviations. Exact enumeration (all P^P draws, as multisets with multinomial weights) is used for FIORD alone (L293.w2) and as an alternative for ETH3D (L463.5).
- Place labels match Table 4: ZEDD 46, RELLIS-3D 20, FIORD 4, NYUv2 157 (blocks of 8 photo numbers), DDAD 50 (blocks of 80 frame numbers), KITTI 28, ETH3D 10, iBims-1 100, DIODE 20, HAMMER 7. The NYUv2 and DDAD labels stored in errors_44runs.npz are per photo. I built the blocks from the file names, and they agree on every photo with the place labels in results/x22/records.jsonl.gz.
- RELLIS-3D drives: from the scene label `0000k_bj`, drive = `0000k` (ids `rellis_0000k_<frame>`). That gives 5 drives × 4 blocks × 10 photos. Drives are used only in alternatives.
- Table 1 average of four: I used the stored arm `ensemble/U` (`/K`), which per R2 PROTOCOL Amendment 2 is the geometric mean of the members' depth maps. The primary RELLIS-3D truth is `rellis.jsonl.gz` (motion-corrected, S7); `rellis_nocomp` is an alternative (X18 RULES calls it a sensitivity line).
- Average of five (published runs, S2): the per-photo mean of the signed e of moge2, foundationgeo, depthpro2 (read as Depth Pro 2 L), unidepth_v2 and unik3d (`_withK` for the true camera). Photos count equally within a set. The intervals treat every photo of NYUv2, DDAD and iBims-1 as its own place (S5).
- Gate 2 (L463.5 to L463.7): from iLab results/g2/{eth3d,arkv,av2}/labels.jsonl, arm "K ensemble" against arm "L1". Place = the record's scene field.
- TUM-Ref: the uncut photos are results/tumref (fov_gt 61.73°, the original camera) and the cut photos are results/tumref_eval (61.05°). The averaged-map arm exists only for cut photos, in the dry run results/dry/tumref/arms.jsonl; its member errors match tumref_eval to within 1e-4.
- S7 (L356.w3): answers/*.csv joined to result/key.json (r1 to reader a, r2 to reader b). Angle mapping: 90 = down, 270 = up. Both readers called two FIORD drawings wrong where no planted fault explains it: Building_In_08 (no fault, both said left) and Building_In_01 (planted up, both said left).

## Readings and ambiguities
- L293.w2: "behind" is not defined. The primary count uses point gain below 0. Counting exact intervals entirely below 0 gives the same 2.
- L592.4 and L592.5: "average of four" is primary as the averaged map (5.1). The paper's S8 X22 part defines its averages as the mean of signed e, but that sentence is about its own runs. L592.5 gives 24.65 for the averaged map and 25.24 for the mean of signed e. For L592.4 (uncut), no averaged map is stored, so it is "cannot"; the mean-of-signed-e alternative gives 29.43.
- L463.1 to L463.4: published runs only give per-photo errors, so the average is the mean of signed e.
- L463.5: the bootstrap is primary (the Gate 2 protocol uses a scene bootstrap). The exact interval over all 10^10 draws, [8.19, 38.56], is an alternative.
- L461.2, L461.5, L461.6: primary uses the section 3.1 places. Counting NYUv2 and DDAD photos as places is an alternative.
- L356.w1 (one campus each) comes from dataset documentation, not from records. FIORD's campus is given in DATASET_CANDIDATES.md line 391. For RELLIS-3D it rests on the dataset's own description.

## Cannot
- L356.1, L356.2, L356.w2, L356.4: no file I may open identifies the four FIORD views that are 8 to 10 px off, or their offsets. The paper points to R2/PANEL.md, which is forbidden. I checked the gate1 records, iLab data/fiord/report.json (only per-scene medians, plus 4 dropped views, one at 16.8 px), align/*.json, panel/index.jsonl, the npz keys and the prediction logs.
- L592.4: see above.

## Files read
Paper (PAPER_DRAFT.md: sections 3 and 4.2, lines 152-173, 285-294, 352-372, 455-465, 510-520, 540-575, 586-594, 643-649); LIST.json, LIST.md (header, Tolerances, Blindness); recompute/TASKS.json; experiments/R2/PROTOCOL.md; experiments/R2/gate1_records/{zedd,rellis,rellis_nocomp,fiord}.jsonl.gz; results/dimed_errors/README.md and errors_44runs.npz; results/x22/records.jsonl.gz, the head of results/x22/moge2_1.jsonl, SHA256.txt and the head of log.txt; experiments/X22_table5_uncut/SPEC.md (grep only); experiments/X18_information_ladder/RULES.md (grep line on rellis_nocomp); experiments/X14_old_truth/SPEC.md (grep), answers/*.csv and result/key.json; DATASET_PROVENANCE.md and DATASET_CANDIDATES.md (grep lines on RELLIS/FIORD/campus); the key structure (no values) of experiments/R2/gate2_{eth3d,arkv,av2}.json and parity.json, which I found to be aggregates and did not use; the listing of results/r4_C1/dimed_ensemble.tgz. From iLab (read-only): results/g2/*/labels.jsonl, results/tumref/*.jsonl, results/tumref_eval/*.jsonl, results/dry/tumref/arms.jsonl and the head of its moge2.jsonl, data/fiord/report.json, data/fiord/align/{Kitchen_In,Hall_In}.json, data/fiord/panel/index.jsonl and npz keys, data/TUM-Ref/manifest.json (head), and grep of slurm/g1_fiord_2099893.log.
