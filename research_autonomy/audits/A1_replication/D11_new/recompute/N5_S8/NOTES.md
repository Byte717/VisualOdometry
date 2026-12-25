# N5_S8 — blind recomputation of S8 rows (D11_new)

62 rows, all with a computed value (none "cannot"). Return: `recomputed.json` (per-row values, method, ambiguity, alternatives).

## Method (paper section 3.1, decided before comparing)
- e per photo as stored. |e| averaged photos-equal within a place, places-equal within a set, sets equal. Gain % = 100 (1 − M_model / M_ref).
- 95% percentile intervals: places redrawn with replacement within each set, same draws for every model in a comparison. Reported ends are the means over 10 seeds × B = 1,000, with their sd. Verdict words were checked with 20 seeds × B = 10,000, the paper's "mostly 10,000". Steadiness uses the same 20 seeds.
- Constant .0407 is added to every MoGe-2 photo error. It is fixed, not refitted.
- Most tokens: whole photos = X22 frame W plus DIODE published; cut photos = DIMED published. Few tokens: X25 level `low`, frames W and L. DIODE uses frame W for both feedings, camera K = 1,321 px.
- DIODE places: 20 scans in the main counting, 6 scenes in the second counting (S5).
- Truth scatter (M685.10) = √(mean over places of centred a·b), from section 3.4. Exact interval over all 7^7 ordered redraws.
- The stored place labels match the place counts of Table 4 for all seven benchmarks.

## Main readings and ambiguities
- **M622.1:** median over the 179 photos of the paired |difference|, per model and camera. Largest = .00051. Per set it goes up to .0021 (iBims-1).
- **M687.4 = 4, not 3.** UniK3D-L over MoGe-2, U, whole photos, most tokens is "ahead" with my draws, though not steady (14/20 seeds). Without it the count is 3. M687.14 = 3; it would be 4 if that verdict on six cut sets were taken as "ahead" (5/20 seeds).
- **M639.8:** B is not stated, and the count depends strongly on B. Expected count out of 20 seeds: 3.4 at B = 10,000, 6.0 at 4,000, 7.0 at 2,000, 8.2 at 1,000.
- **M639.w1:** the NYUv2 upper end is near 0. Primary count 0; alternative 1.
- **191 older photos (E020):** the 80 DIODE photos come from 19 scans, not 20.
- **M685.6–9:** the paper does not say which models, which average or which camera.
  - Primary reading: mean over the five X22 models, whole photos, camera K. The first scene is scene5, the one with the larger offset.
  - Primary values: .700 / .103 for scene5 and .498 / .271 for scene10.
  - The median over the five models gives .689 / .069 and .508 / .305 (listed as alternatives).
- **M685.1/2/w1:** the median plane normal is taken over all main pairs of the scene.
- **M685.4/5:** % = 100 |ln|.
- **M624.w2:** no raw mask record was found. The count of 3 comes from the paper's list of models and their settings.
- **M675.w1:** turn angles computed from stored intrinsics: DDAD 6.84°, iBims-1 4.34°, all others ≤ 1.64°.

## Files opened
- Paper lines 67–140, 233–262, 281–323, 510–555, 600–692. LIST.md lines 1–35. TASKS.json. LIST_D11NEW.json.
- `results/dimed_errors/{README.md, errors_44runs.npz}`, `results/x22/records.jsonl.gz`, `results/x25/records.jsonl.gz`, `results/x17/records.jsonl`.
- SPEC files of X22, X25 and X17, X22 SHARED_RULES.md, X24 RULES.md (lines 1–117), X24 FOLLOWUP_PP.md (head), X24 `records/*.jsonl` and `records_pp/pp.jsonl`.
- X28 RULES.md (parts), RULES_STEP2.md (lines 1–66), `step2/step2_2a.jsonl`, `step2/step2_2b.jsonl`, and the first lines of the other X28 jsonl files.
- X16 SPEC_hammer.md.
- E020 records (research_reset), cohort_v1.json.
- iLab, read-only: TUM-Ref records, data/mb shapes, moge_eval intrinsics.

## Blindness incidents
None of these files was used for a value.
- `experiments/X28_hammer_ruler/step2/step2_2a_words.json`: I opened its first 600 characters while checking file formats. It holds only the marks AGREE / CANNOT SAY.
- `X16 CHECKS.md`: grepped only, to find data-file paths.
- `R2/parity.json`: an aggregate file, opened while searching for TUM-Ref data.
