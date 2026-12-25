# N3_54_56_S3_S5_6: blind recomputation, notes

131 rows; 82 computed, 49 cannot. Values in `recomputed.json`.

## Method
- Size error e per photo is taken from the stored files. Mean |e| counts photos equally within a place, places within a set, and sets equally. Gain = 100(1 − M_x/M_ref).
- Places follow section 3.1: NYUv2 157 blocks (photo number // 8), DDAD 50 blocks (frame number // 80), DIODE 20 scans (6 scenes where S5 says so), HAMMER 7 scenes, KITTI 28 drives, ETH3D 10 scenes, iBims-1 100 photos.
  - The npz stores NYUv2 and DDAD photos as their own places (654 and 1,000 labels), not as the blocks of Table 4.
  - The r4_C1 panel labels also differ from Table 4.
  - The rebuilt blocks agree with every place label in results/x22 and x25, and all place counts then match Table 4.
- Intervals redraw whole places with replacement within each set, using the same draws for both sides. Each row interval uses 10 seeds × B=1000; lo/hi are the means over seeds and lo_sd/hi_sd the SDs. Count verdicts use 10,000 draws.
- Exact intervals enumerate every multiset of places, weighted by its number of ordered draws. They were used for single sets with 10 places or fewer (ETH3D, HAMMER, FIORD) inside M311.w2 and M373.w1.
- Own constants:
  - A constant is the weighted median that minimises the weighted mean |e+c|.
  - For Table 5 / S9 rows, the constant for each set is fitted on the other six sets and refitted in every draw.
  - The hindsight constant (M522.2) is fitted on all seven sets and refitted in every draw.
- Benchmarks as the sample: primary is the mean of the seven per-set gains with a t interval (6 df). The log-ratio reading is given as an alternative.
- Data sources:
  - Table 5 rows: results/dimed_errors/errors_44runs.npz (published runs, cut photos).
  - Trained network: results/r4_C1/runs/b0-b2/panel (MoGe-2 = e_old; network = e_new, with mean |e| taken over the three seeds) and gate.jsonl (stop and gate places).
  - Whole photos: results/x22 frame W, with DIODE using its published errors.
  - Fewer tokens: results/x25, level "low" (1,200 tokens; Uni level 0).
  - Later sets with true camera: experiments/R2/gate1_records.
  - ETH3D photo counts: folder listing of the MoGe benchmark on iLab.

## Readings and ambiguities
- **M273.5/.6:** The constant is fitted on all stored stop views (v=0 and v=1) with families equal, giving .0624. Using only v=0 views gives .04074. I found that afterwards while exploring alternatives; it is reported as an alternative only.
- **M273.3 (.0469):** No stored normal-setting stop errors exist, and the paper itself says the derivation is not on record, so it cannot be recomputed.
- **M309.2/4/5:**
  - The mean of per-set gains gives 13.9 [−16.3, 44.0], 4.9 [−4.8, 14.6] and −17.5 [−28.9, −6.1].
  - The log-ratio alternative gives 19.6 [−17.9, 45.1], 5.4 [−4.8, 14.7] and −17.0 [−28.6, −6.4].
- **M309.6/.7:** Primary is all 16 size pairs including MoGe-2, of which 13 are decided. Without MoGe-2 there are 13 pairs and 10 are decided.
- **M309.w3:** Primary is Table 5's six models plus the largest MoGe-3, giving 1 decided pair: Depth Pro 2 H vs L, two sizes of one model. Seven distinct models give 0. M309.w4 cannot be computed because the set is not named.
- **M315.4/.5:** The npz holds 23 true-camera runs, not 25. All 23 are too far on HAMMER.
- **M361.2:** Read as mean |e| = .136. The RMS is .218.
- **M370.5:** Swap unit is the place, with an independent coin per run and place, 400 cases × 18 runs. The rate is 8.4–8.6% at B=10,000 and about 8.2% at B=1000.
- **M522.2:** Uses our own MoGe-2 run on the seven benchmarks: point 8.50, interval [5.08, 12.98] when refitted in every draw, and [4.69, 12.54] with the constant held fixed.

## Cannot
These rows have no raw per-unit data in the allowed set, or their method is not stated:
- the narrow-lens test (only an aggregate result.json);
- the sharing test (aggregate tables only);
- the painted figures with true depth;
- the 43-test audit (audit records are out of bounds);
- the 33 ideas judged by rules alone;
- the widening of S9, the neighbour model and the common band;
- DIODE pair fits and the HAMMER 3% check;
- the record counts in S4/S6: people, agents, sightings, trials, corrections.

## Files read
Listed in `recomputed.json` (`files_read`).

Blindness incidents:
- I saw the first 300 bytes of results/r4_B/score/*.json, the first line of EXPERIMENT_LEDGER.jsonl and r4_C1 best.json, which are aggregates. None was used, and M361.w1 is returned as cannot because of this.
- The task's sed scrub pattern with `\b` does not work in macOS BSD sed, so one iLab path line showed the login name in the session. It is not written to any file.

## Scripts
lib.py, check_places.py, t5.py, t5b.py, net.py, stopalt.py, wt.py, ten.py, sim.py, sim10k.py, talt.py, tcounts_log.py, newer.py, assemble.py, inspect_recs.py. Their outputs are the out_*.json files in this folder.
