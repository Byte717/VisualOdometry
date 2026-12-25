# N1_front_methods: blind recomputation notes (D11_new)

Group: abstract, introduction, related work, sections 3 and 4, and the conclusion of draft 11 (PAPER_d11b.md). There are 77 rows: 62 computed and 15 cannot. The values are in `recomputed.json` (and `items.json`). This note does not compare them with the printed values.

## Method (from paper section 3, nothing tuned)
- **Data.** `results/dimed_errors/errors_44runs.npz` holds the published per-photo e for the seven benchmarks, with photos cut by the loader. `experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz` holds the later sets; `rellis` is the motion-compensated file that was scored. `results/x22/records.jsonl.gz` holds our own runs. Frame W is whole photos and frame L is photos cut by the loader.
- **Places.** NYUv2 uses blocks int(photo number)//8, giving 157. DDAD uses int(time step)//80, giving 50. Both match the place labels in x22. The other stored labels match Table 4: KITTI 28, ETH3D 10, iBims-1 100, DIODE 20, HAMMER 7, ZEDD 46, RELLIS-3D 20, FIORD 4. No S5 exception applies to my rows.
- **Gain.** M = mean over sets of the mean over places of the per-place mean of |e|. Gain = 100(1 - M_model/M_ref).
- **Place intervals.** Places are redrawn with replacement within each set, and every model in a comparison uses the same draw. The interval is the percentile interval (linear). Reported ends are means over seeds, with their sd. Counts of leads use 20 seeds × B=10,000 (B=1,000 gives the same counts). "Clearly" is decided by the edge rule: at least 19 of 20 seeds.
- **Exact intervals** cover sets with 10 places or fewer (HAMMER, ETH3D, FIORD in M392.w1). They enumerate all n^n draws, weighting each multiset by its multiplicity, and follow the numpy percentile definitions.
- **The 18 runs.** These are the Table 5 rows plus those in its note: moge2_vitl_normal, moge3, moge3_vitg, depth_pro and 8 smaller sizes. The comparisons are:
  - A: unknown camera against MoGe-2.
  - B: against MoGe-2 + .0407.
  - C: true camera against MoGe-2 with the true camera.
  - O: every model and MoGe-2 with its own constant. For each benchmark, the constant is minus the weighted median of e on the other six, fitted again in every draw.
- **Benchmarks as the sample.** A 95% t interval over the seven per-set gains (6 df).
- **c_place.** A line's error at a place is the mean of its members' place-mean signed e. Each line's mean over the set's places is subtracted, then c = 2 mean(ab)/(mean a² + mean b²). The value pooled over the seven benchmarks gets a t interval. For whole photos, x22 W is used, with DIODE from the npz.
- **Average against the better line (true camera).** The statistic is the RMSE over places of (a+b)/2 against min(RMSE a, RMSE b). The better line is chosen again in every draw.

## Readings and ambiguities (decided before comparing)
- **M16.5 and M16.8.** The constant is .0407. Reading it as a constant fitted on the other six sets still gives 4 for M16.5.
- **M40.4.** The primary reading is a raw-scale 95% t prediction interval: [-.169, 1.251]. As an alternative, the same interval computed on the Fisher-z scale gives [-.308, .930].
- **M394.w2.** "Lead clearly" is read with the edge rule. UniK3D-L is shown in only 13 of 20 seeds (B=1,000 and B=5,000), so it is on the edge and not counted. That gives 2; counting every interval with a mean lower end above 0 gives 3.
- **M38.w4.** For each count, I recounted with one benchmark left out:
  - Ahead of MoGe-2: changes without KITTI, iBims-1, DIODE or HAMMER.
  - Ahead of MoGe-2 + constant: changes without ETH3D.
  - True camera: changes without KITTI or HAMMER.
  - All three counts change, so the value is 3.
- **M103.5 and M103.6.** Widths are read as those of the photos after the loader: 640 to 2,048. The stored photos give 624 (NYUv2) to 2,048.
- **M103.7.** I took the maximum over models of the per-model median |Δe|, using the 179 x22 frame-L photos against the npz. The paper's own check may have used other photos.
- **M147.w3.** I hashed all 1,000 DDAD images on iLab. Two images occur twice, each pair under two photo ids with two different depth files: 002506/001705 and 001879/000148, all CAMERA_05.
- **M16.w6 and M386.w1.** I applied the S7/SPEC 5 rules to the stored reader answers and key. The key's directions use 90 = down; under 90 = up no reader finds any fault. The program check of SPEC 6 was not applied, so 7 is a lower bound.
- **M79.8.** A new drive starts when a scene begins more than 60 s after the end of all earlier scenes; this gives 23. The header of scene_drives.json states a group count, which I saw when opening it. Using gaps between consecutive starts gives 25.
- **M99.w1 and M99.w2.** These count runs with no partner for the other camera setting: 4 models and 6 runs. Counting only runs whose names end in `_withK` gives 3 models and 4 runs.
- **M79.3.** The value comes from iLab pu1/nyu_room_ids.json, a per-photo room-id file that the project derived. The NYU .mat itself is not stored.

## Cannot
- **M26.6 and M55.4:** they need tables of [1], which are not stored.
- **M42.w2:** no record exists.
- **M48.w1, M48.w2 and M48.w4:** they rest on judgement or narrative, not on a stored field.
- **M63.w1–3 and M65.w1:** they come from a literature survey.
- **M101.w1, M139.w1 and M149.w2:** the model papers are not stored, and code/train_overlap.md is off limits.
- **M148.w2:** no location field exists.
- **M38.w5:** the models are listed only in CV1 code or results.

## Files read
See `files_read.json`.
- One forbidden file was touched by accident: a grep printed 3 lines of experiments/R2/PANEL.md. They held method information only.
- I opened the head of parity.json and the structure of gate2_eth3d.json. Both hold aggregates, so I did not use them.
- I did not open NUMBERS.md, code/, *.out.txt, other replicators' folders, or A1's recomputations.
