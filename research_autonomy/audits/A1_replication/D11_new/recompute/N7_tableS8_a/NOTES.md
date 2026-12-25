# N7_tableS8_a: notes of the blind replicator (Table S8 / S9, first half, draft 11)

63 rows. 61 computed, 2 cannot (M737.9, M737.10). Values are in `recomputed.json`. Scripts are `core.py`, `partA.py` to `partE.py` and `assemble.py`. All ran on CPU on the Mac with `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B`.

## Data and method
- **Cut photos:** per-photo e of the published runs, from `results/dimed_errors/errors_44runs.npz`.
- **Whole photos:** `results/x22/records.jsonl.gz`, frame W, cameras U and K, five models. The join is by (set, id). No value is missing: none is None, none is non-finite, and none has n < .99 n_truth. There are no duplicates. DIODE keeps its published (cut) errors.
- **Places:**

  | Set | How a place is formed | Places |
  |---|---|---:|
  | NYUv2 | photo number // 8 | 157 |
  | DDAD | frame // 80 | 50 |
  | KITTI | drives | 28 |
  | ETH3D | as stored | 10 |
  | iBims-1 | each photo | 100 |
  | DIODE | scans | 20 |
  | HAMMER | scenes | 7 |

  These counts equal Table 4, and they give the same partition as the place labels stored in the x22 records. The npz field `pl` alone would make every NYUv2 and DDAD photo its own place, so it is not used for those two sets.
- **Score and gain:** mean |e| with photos equal in a place, places equal in a set, and sets equal. Gain = 100(1 − M_model / M_ref). "+c" is MoGe-2's e + .0407. A change is the whole-photo gain minus the cut-photo gain, computed draw by draw with the same draws for both.
- **Intervals:** places are redrawn within each set, and both sides of a comparison use the same draws. Each interval end is the mean over 20 independent seeds of B = 1,000 draws (2.5 and 97.5 percentiles, numpy linear), with its sd over the seeds. Classes come from these mean ends. No row of this group has an exact interval.
- **Draws (column of Table S8):** 20 seeds, 1000 to 1019, each of 10,000 draws, from `default_rng([seed, j]).multinomial` with row 0 set to the data. This detail is from the X29 pre-run RULES §5. As an alternative, each count is also given as an expectation over 100 independent seeds.
- **Over sets:** the per-set mean ln(A_s / B_s) with a t interval (6 df), back-transformed to a gain. This form is from the X29b pre-run RULES §4. The alternative is the arithmetic mean of the seven per-set gains.
- **Size pairs and large pairs (line 733):**
  - The 13 size pairs are those listed in X29b RULES §5.
  - The 7 newer large models are the eight of line 758 without the older Depth Pro.
- **Swap null, joint band and widening (line 735):** taken from the X29c and X29e pre-run RULES.
  - 400 families. In each family one coin per place (mask seed [20261225, i], drawn with `rng.random(P) < .5` set by set) swaps all 18 runs with MoGe-2.
  - The draws are fixed: `default_rng([20261223, j])`, 10,000 of them.
  - Joint band: studentized max-T.
  - Widening: m_s = max(1, κ f_s), with κ the first value on the grid .70 to 3.00 at which the swap-null single percentile error is at most 5%. This gives κ = .90, which widens only ETH3D and HAMMER.
  - Synthetic plant: seed [20261227, i], with z drawn before eps in each set.
  - The order of these generator calls is my guess. An independent replication with other seeds is given as an alternative: joint 16.0%, single 7.03%, coverage 90.75% widened and 88.25% ordinary.
- **Widened intervals on the real data:** every value entry of Table S8 was recomputed. This includes rows 2, 8 and 9, whose own constants are refitted in every draw as the weighted lower median of −e over the other six sets (places equal, sets equal).
- **DDAD scenes:** each photo is mapped to the last scene in `X20_ddad_second_truth/scene_list.json` whose `first` is at or below the photo's frame. This map reproduces `our_photos` for all 50 scenes.
- **DDAD drives:** the scenes in `scene_drives.json` are sorted by start time, and a new drive begins when a scene starts more than 60 s after the end of all earlier scenes. This gives 23 drives; reading the rule as consecutive starts more than 60 s apart gives 25.
- **NYUv2 rooms:** the `scenes` field of NYU's official labelled .mat file, read on iLab3 (read-only; sha256 2d724b0c...). Our 654 photos lie in 215 rooms.

## Readings and ambiguities (decided before comparing)
- **Over-sets form:** log ratios are primary (X29b); the arithmetic mean of gains is the alternative. The two give different middle values, for example row 17: −2.1 with log ratios against −19.8 arithmetic.
- **Draws counts:** they depend on the seeds. For UniK3D-L on whole photos (M720.4), seeds 1000 to 1019 give 4, and the expectation over 100 independent seeds is 5.0.
- **Leave-one-out on whole rows:** all seven sets are left out in turn, DIODE included. With six sets the counts are the same.
- **M733.2 (number of size pairs):** 13 by the X29b list. A literal enumeration of the 18 runs gives 16, of which 13 are decided.
- **M735.w3 (other rows changed by widening):** 3 (rows 9, 12 and 15). The cause is two edge comparisons, UniK3D-L with its own constants and UniK3D-L on whole photos with unknown camera. Under my ordinary intervals both are ahead, in 13 and 11 of 20 seeds. Table S8 prints them as not shown. Measured against the printed words, no other row changes (alternative: 0).
- **M726.4 (row 20, "no change shown, under 5"):** read as both conditions holding: the 95% interval includes 0, and the 90% interval lies inside ±5.
- **M723.5 (row 18):** "one count for three results" is read as all three words holding in the same seed.
- **Reading of X29e's RULES:** its section 1 quotes two earlier null rates (17.25% and 8.1%). I saw them while reading for method. They did not change any choice: every call follows the RULES text as written.

## Cannot
- **M737.9** (22 of 82 statements change with other place groupings): this needs PU1's recount of 82 statements made by 15 repository programs. Their code and result files are off limits, and reimplementing the 82 statements lies outside raw-data scope.
- **M737.10** (35 not recounted, or only in part): this is an outcome of PU1's harness, recorded only in its result files.

## Files read
These are listed in `recomputed.json` (`files_read`). Not opened: NUMBERS.md, code/, *.py of the repository, *.out.txt, and any RESULT, LEDGER, csv-result or summary file. That includes PU1's RESULT.md, flips* and not_recounted.csv.
