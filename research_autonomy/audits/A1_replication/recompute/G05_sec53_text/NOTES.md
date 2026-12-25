# G05_sec53_text: blind recomputation notes (audit A1)

56 rows: 51 computed, 5 cannot. Results: `recomputed.json`. Raw outputs: `compute_out.json` (statistics) and `readers_out.json` (S7 check counts). Scripts: `lib.py`, `compute.py`, `readers.py`, `build_result.py`, `test_exact.py`. CPU only; the full run takes a few seconds.

## Method (from paper sections 3.1 to 3.4 and S5)
- **Per-photo e.** Seven benchmarks: `results/dimed_errors/errors_44runs.npz`, runs `moge2`, `metricanything_pointmap`, `unidepth_v2`, `unik3d` (with `_withK` for the true camera). ZEDD, RELLIS-3D and FIORD: `e_med` of arms `<model>/U` (or `/K`) in `experiments/R2/gate1_records/*.jsonl.gz`. For RELLIS-3D I used the motion-compensated `rellis.jsonl.gz`, because S7 says the laser points were corrected for vehicle motion. Whole photos: `results/x22/records.jsonl.gz`, frame W, camera U.
- **Places.** These follow 3.1. S5 does not list Table 4 among the cases where NYUv2 and DDAD photos count as their own places, so NYUv2 uses blocks of 8 photo numbers and DDAD blocks of 80 frame numbers. iBims-1 uses single photos, DIODE scans, and the other sets scenes or drives. The place counts from the stored labels match Table 4: iBims-1 100, DDAD 50, HAMMER 7, FIORD 4, ZEDD 46, NYUv2 157, DIODE 20, ETH3D 10, RELLIS-3D 20, KITTI 28. The X22 place labels match the same blocks.
- **Errors per place and per line.** A model's place error is the mean of e over that place's photos. A line's error is the mean of its two members: a for the MoGe line, b for the Uni line.
- **c and c_place.** c = 2 mean(ab)/(mean(a²)+mean(b²)), with means over places. c_place is the same formula after subtracting each line's mean over places.
- **Truth scatter.** s = sqrt(mean(a'b')) = sqrt(c_place · V'), where V' = (mean(a'²)+mean(b'²))/2. The largest possible scatter is min(sqrt(mean(a'²)), sqrt(mean(b'²))). The part that this largest scatter gives is s_max²/V'. A set gets the dagger when mean(a'b') > min(mean(a'²), mean(b'²)).
- **Cut (KITTI).** cut = 100 (1 − sqrt(mean(((a+b)/2)²))/R), where R = sqrt((mean a² + mean b²)/2).
- **Intervals.** Places are redrawn with replacement within the set, using the same draw for both lines. Each redraw computes the statistic again, set averages included, and the 2.5 and 97.5 percentiles give the ends.
  - Sets with more than 10 places: 10 seeds × B = 1000. The reported ends are the means over seeds, with the sd over seeds.
  - Sets with 10 places or fewer (HAMMER, ETH3D, FIORD): exact. All n^n draws are enumerated as multisets with multinomial weights. Draws with only one distinct place leave c_place undefined (0/0) and are left out. Ends are given under all five numpy percentile methods. I checked this against brute force over all 7^7 HAMMER draws, and they agree exactly.
- **RMSE over the ten sets.** Primary reading: the root of the equal-weight mean over sets of each set's mean square over places. The lead is 1 − RMSE(avg)/RMSE(MoGe line). Its interval comes from a stratified redraw: places within each set, with the sets fixed.
- **S7 check (X14).** Counts come from the raw answers (`answers/a*.csv` is reader A, key field r1; `b*.csv` is reader B, key r2) and `result/key.json`.
  - The key's planted direction is in image coordinates (90 = down). Under that reading the readers find 63 of 84 planted readings; under the other reading they find 0.
  - A fault counts as found when the reader answers "wrong" and gives a side within 45 degrees.
  - The outcome rule is the one in S7: proof, fits, does not fit, otherwise cannot be judged. The section-6 objection uses the stored common up-down move (`result/shift.json`) against half of size 1 (Table S4).
  - Answers are used as stored; the two slips of S7 are not recoded.
  - Cross-checks: all 10 made-up pictures were judged rightly by both readers, and 123 of 130 verdicts are the same.

## Readings and ambiguities (decided before comparing)
- **L257.1 to L257.4.** The paper does not say how RMSE is combined over sets. My primary reading is the root of the mean square (.157 / .183 / .184, lead 14.4 [3.2, 23.9]). The alternative, the mean of per-set RMSEs, gives .131 / .145 / .163 and a lead of 9.8 [2.0, 19.3]. A third reading, the mean of per-set leads, gives .7 [−13.0, 13.0].
- **L251.6, L251.9.** The largest possible scatter is read as centred (place-to-place). Uncentred, it would be .063 on KITTI and .113 on iBims-1.
- **L251.18 and L251.19.** Shares are iBims-1 20.35% (sd over seeds 1.7), KITTI 28.72% (sd 1.5) and FIORD 25.40% (exact, single-place draws left out; 26.56% if they are counted).
  - If only draws with a positive place part count, FIORD falls to 0%.
  - The paper does not say which set gives which end, whether FIORD is enumerated, or how draws with a place part ≤ 0 are treated.
- **L251.2 and L251.3.** In every redraw the set averages are taken again. No redraw had mean(a'b') < 0.
- **L257.w1.** "MoGe line alone was better" is read as better than the average, which gives 6. Read as better than the Uni line, it gives 7.
- **L374.w1.** The better line is fixed on the full data. Choosing it again in every redraw gives the same count, 0.
- **L16.w5 and L368.w2.** "Not clearly" is read as the cut-photo interval including 0. The other readings give the same count.
- **RELLIS-3D without motion compensation.** `rellis_nocomp.jsonl.gz` would give c −.227 and c_place .377 [−.058, .831]. No count changes.
- **L251.4 and L251.5** (kind A) are computed from the printed .034 and .053 as exp(s) − 1. **L352.1 to L352.3** (kind R) are computed the same way from my recomputed values.

## Cannot
- **L247.w1.** The models' training lists are the makers' own documents. The project's record of them is under `code/`, which I may not open.
- **L251.w4.** This is the result of the authors' literature search. There is no internet access, and the search record is not a file I may open.
- **L251.w6.** This needs the papers [58] to [60].
- **L253.1.** The per-photo errors under moved depth are not stored. `size.json` holds only per-set aggregate curves, with no grid of moves. `units.json` holds the aggregate result itself, which I did not use. Recomputing would need depth maps, predictions and the X14 code.

## Files read
`recompute/TASKS.json`; `LIST.json` (G05 rows only); `LIST.md` lines 1–36; `reports/PAPER_DRAFT.md` lines 1–130, 200–269, 340–384 and 516–655; `results/dimed_errors/README.md` and `errors_44runs.npz`; `experiments/R2/gate1_records/{zedd,rellis,rellis_nocomp,fiord}.jsonl.gz`; `experiments/R2/PROTOCOL.md` (a grep, then lines 15–50); `results/x22/records.jsonl.gz`; `experiments/X22_table5_uncut/SPEC.md` and `SHARED_RULES.md`; `experiments/X14_old_truth/SPEC.md`, `READER.txt` and `CHANGES.md`; `answers/*.csv`; `result/key.json`; `result/shift.json`.

I also looked at the structure of four more X14 files without using their contents: `size.json` (keys only), and the first 600 bytes of `shift_test.json`, `along.json` and `units.json`. The `units.json` bytes I saw include the RELLIS-3D aggregates and the start of the KITTI aggregates; none of it was used.
