# G06_sec51_table1__a: notes of the blind replicator

63 rows recomputed: all are computed, none marked "cannot". The output is `recomputed.json` and the raw values are in `raw_results.json`. The scripts are `recompute_g06a.py` (main), `check_choice_places.py` (robustness only) and `build_recomputed.py` (output). Everything ran on the CPU in about 1 s.

## Data used
- **Table 1 sets:** `experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz`. These hold per-photo `e_med` for 16 arms (8 per camera setting U and K). The average of four is stored as its own arm, `ensemble/U` (and `ensemble/K`). It is the pixelwise geometric mean of the four members (R2 PROTOCOL, Amendment 2), and Table 1 uses it directly. No photo lacks an arm, so nothing was excluded.
- **RELLIS-3D:** `rellis.jsonl.gz` is the primary file. `rellis_nocomp.jsonl.gz` is the truth without our motion correction, which X18 RULES.md calls a sensitivity line. It is given only as an alternative.
- **Seven benchmarks:** `results/dimed_errors/errors_44runs.npz`, the published runs of [1], 4,325 photos.
- **TUM-Ref:** these files are not in the checkout. I copied them read-only from iLab into `ilab_raw/`:
  - uncut run: `vo/results/tumref/*.jsonl`
  - cut run: `vo/results/tumref_eval/*.jsonl`
  - cut run with the averaged-map arm: `vo/results/dry/tumref/arms.jsonl`
  - Each has 215 photos from one scene. The `fov_gt` of the `_eval` run is smaller, which identifies it as the cut run.

## Method (primary readings, fixed before comparing)
- **Error per photo and weighting:** e is the stored `e_med`. For Table 1, |e| is averaged with photos equal within a place, places equal within a set, and sets equal. Gain is 100*(1 - M_avg/M_ref), a ratio of the set-equal means.
- **Table 1 intervals:** whole places are redrawn within each set (stratified), with the same draw for both models. I used 10 seeds (numpy `default_rng` 0-9), B = 1000, linear percentiles, and report the mean and sd of the interval ends over the seeds.
- **"x% worse / more error than"** is minus the gain of the average over the named model. The interval is the negated gain interval with its ends swapped.
- **RELLIS-3D drives** come from the scene labels `<drive>_b<block>`: 5 drives (00000-00004), each with 4 blocks of 10 photos. When drives are redrawn, a drive's value is the mean of its blocks. Because every block has 10 photos, the point value does not change.
- **Few-unit intervals (FIORD with 4 scenes, RELLIS-3D with 5 drives):** the paper does not call these intervals exact (only Table 4 does), so the primary interval is the random bootstrap. The exact enumeration (4^4 = 256 and 5^5 = 3125 ordered draws) is given as an alternative and in `lo_alts`/`hi_alts`. All numpy percentile methods coincide there.
- **Seven benchmarks (5.1):**
  - Photos are equal within a set, as the text says, and sets are equal.
  - The stored place labels are used for the intervals: NYUv2, DDAD and iBims-1 photos count as their own places (as S5 prescribes); KITTI has 28 drives, ETH3D 10 scenes, DIODE 20 scans and HAMMER 7 scenes.
  - Within a draw, a set's value is the pooled photo mean over the drawn places.
  - The average of five is the mean of the five members' per-photo e, because only scalars are stored.
  - The list of eight is moge2, moge3, metricanything_pointmap, unidepth_v2, unik3d, foundationgeo, depth_pro and depthpro2. The leave-one-set-out choice uses the mean error over the other six sets.
  - For L152.4 the choice is fixed once. For L152.5 it is redone inside every draw.
- **Constant .0265 (L171.1):** it is the k that minimises the size error avg|e_MA + k| of the published MetricAnything run, with section 3.1 weighting (Table 4 places, sets equal). This is a weighted median, checked on a grid. Other criteria are listed as alternatives. L171.2 applies the printed .0265 as e + .0265.
- **Relative error after rescaling (L167.w1):** this is the stored `al` field. I checked that it is scale-invariant: it is identical for MetricAnything and for "MA x ensemble scalar".
- **TUM-Ref:**
  - Uncut (L169.6): there is no averaged-map record, so I used the mean of the four members' e per photo.
  - Cut (L169.7): the primary value comes from the stored `ensemble/U` arm. The alternative uses the mean of the members' e from `tumref_eval`, the same construction as L169.6.

## Place-count check
- The stored labels give ZEDD 46, RELLIS-3D 20 and FIORD 4 places, as in Table 4.
- In the npz, NYUv2 and DDAD labels are per photo (654 and 1000). The paper's block rule (photo number // 8, frame number // 80) gives Table 4's 157 and 50.
- KITTI 28, ETH3D 10, DIODE 20, HAMMER 7 and iBims-1 100 match Table 4.

## Ambiguities
- Which RELLIS-3D file Table 1 uses. The primary is `rellis.jsonl.gz`; with `rellis_nocomp` the RELLIS-3D gain is 19.70 instead of 20.49.
- Whether the FIORD interval of Table 1 and the 5-drive interval of RELLIS-3D are random or exact.
- The fitting criterion of the constant.
- How the average of five is formed. Only per-photo scalars exist.
- Which model sizes form the list of eight. With moge3_vitg in place of moge3 the choice and value are identical. With places equal, MetricAnything would be chosen for all seven sets.
- How the TUM-Ref average is formed, and whether the cut runs are the published ones or ours. On the cut photos the pixelwise average gives 24.65 and the mean of e gives 25.24.
- Which metric is the "relative depth error after rescaling".

## Files opened
- **Audit files:** TASKS.json; LIST.json; LIST.md (header, Tolerances, Blindness).
- **Paper:** PAPER_DRAFT.md, the sections listed in `recomputed.json`.
- **Raw records:**
  - `gate1_records/{zedd,rellis,rellis_nocomp,fiord}.jsonl.gz`
  - `results/dimed_errors/README.md` and `errors_44runs.npz`
  - The TUM-Ref copies from iLab listed above.
- **Method details:**
  - `experiments/R2/PROTOCOL.md`, written before the run.
  - `experiments/X18_information_ladder/RULES.md`: only the grep lines that mention nocomp.
- **Opened for structure only, values not used:**
  - `experiments/R2/parity.json`: keys only. It holds aggregates.
  - `results/x22/records.jsonl.gz` and `results/x17/records.jsonl`: keys and set names, while looking for TUM-Ref.
  - `results/x22/moge2_1.jsonl`: the first 600 bytes.
- **iLab:** directory listings only.
- **Not opened:** NUMBERS.md, any code or `.py` file of the repository, `*.out.txt` files, and RESULT, RULING, PANEL, gate1/gate2 json and `g1_side.py`.
