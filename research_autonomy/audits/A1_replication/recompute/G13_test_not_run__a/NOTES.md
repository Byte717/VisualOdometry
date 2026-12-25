# G13_test_not_run__a: blind recomputation notes

Rows: the 72 ids of `G13_test_not_run__a` in `recompute/TASKS.json` (paper draft 10, lines 185, 187, 189, 193-195, 197, 204, 206: section 5.2 and Table 2). Result: `recomputed.json`. Scripts: `compute.py` (reads the raw records and writes `counts.json`), `assemble.py` (builds `recomputed.json`). `my_rows.json` is a copy of my rows from LIST.json.

## Outcome
- **Computed: 26 rows.** These are the counts in section 5.2, the two arithmetic rows of line 189, the scene counts of Table 2, the ruler scenes set aside (line 204) and two counts of things that did not happen.
- **Cannot: 46 rows.** These are every fitted value and depth effect of Table 2 (lines 193-195), L187.1 and L187.4 (which repeat Table 2 cells), lines 197 and 204.1-3, and L194.w1/w2.

## Method and readings (computed rows)
- **Readers' verdicts** (`experiments/X6_claim1/fault_hunt/readers.json`): two readers ('one', 'two') judged the same 9 drawings. Scenes come from the file names: 1 walk scene (`1-9ZBp...`, 3 photos) and 3 truck scenes (0044384a, 23160c4b, 30b0fa9f), each with LEFT_FRONT and RIGHT_FRONT. These lists are the same as `groups/wanderland_seen.txt` and `groups/truck_dropped.txt`. The counts:
  - Both readers said wrong on 7 drawings (3 walk and 4 truck, from 2 truck scenes).
  - Both said right on 2 (scene 23160c4b).
  - They agreed on 9 of 9.
- **Close calls (L185.3, L185.w11).** Reader one's general text, which the paper cites, says 0044384a LEFT would be right at up to 4 px and 30b0fa9f LEFT at up to 6 px. That gives 2 close calls and a tolerance of max(4, 6) = 6 px. Reader two's own numbers for the same two drawings imply about 7 px; I give that as an alternative.
- **Width (L185.4).** Both readers state the truck drawings are 816 x 612; the walk drawings are 1520 x 1140. The PNG files are not on this Mac, so I could not check the width on the files.
- **No person checked the drawings (L185.w12 = 0).** The readers' record holds two agents and no human reader. This is an absence claim, checked against this record only.
- **Line 189.** ln(1.02) = .0198, and 100·(exp(.02) − 1) = 2.020%.
- **L204.4 / L204.5** (`groups/ruler_places.csv`): scenes with use = `bound` number 125 trucks (26 places) and 50 Wanderland scenes (31 groups); the 3 trial truck scenes are not among them. I read "set aside for checking the laser" as the bound scenes. The plan (PROTOCOL.md section 5, opened only for this detail) defines the truck ruler as "all 125 unpicked non-motorway scenes" and puts the 40 motorway places in "printed beside, in no bound". Counting the `printed beside` scenes as well gives 165 and 52 (given as alternatives).
- **No depth model run on these sets (L206.w1 = 0).** The stored per-photo records contain only the benchmark sets:
  - `results/dimed_errors/errors_44runs.npz` holds DDAD, DIODE, ETH3D, HAMMER, KITTI, NYUv2 and iBims-1.
  - `results/x22/records.jsonl.gz` holds the same sets without DIODE.
  - No file named *wander* or *truck* exists under results/ or experiments/ outside X6_claim1, and X6_claim1 has no prediction arrays.

  This is an absence claim; scratch folders and iLab were not checked.

## Why the other rows cannot be recomputed
- **Table 2 fits and depth effects** (Wanderland lens shift, truck laser height and tilt, photo delays, their effects on depth, the 10 ms walk delay, the 50 px residual):
  - They need the trial photos, laser clouds or sweeps, published camera poses, lens models and TruckScenes calibration. These were fetched to scratch or iLab (`repair_trial/fetched_trucks.csv` lists 640 files) and none is in the checkout (searched by file name).
  - `ilab status` reports NOT LOGGED IN, so iLab could not be read.
  - `walk_eyes_pairs.csv` holds photo pixels and laser points in the scene frame, with no pose or lens. `trucks_eyes_pairs.csv` holds no calibration and no projected laser pixel. So no projection or fit can be made from them.
  - The paper does not state the fitting procedures ("fitted to these scenes by agents").
  - The write-ups that hold the results (`fault_hunt/*_eyes.md`, `*_judge.md`, `repair_trial/trucks.md`, `foot.md`, `after_misfit/*.md`) are forbidden and were not opened.
- **One truck (L197.w1).** This needs the TruckScenes `log` table (vehicle per scene), which is not stored locally. The scene lists in groups/ have no vehicle field.
- **Simulated share, 1.5% (.1 to 8%) (L204.1-3):**
  - Neither 5.2 nor S4 gives a design for the made-up trials.
  - The simulation exists only as code (`judge_checks/chance.py`, `g2.py`) and as result write-ups (`JUDGE.md`, `output.txt`), all forbidden.
  - No per-draw data are stored: `sizes.npy` is absent, and the inputs `pool.pkl`, `lb.pkl` and `hs.pkl` are in scratch or on iLab.

## Not applicable
No row of this part uses a bootstrap, so there are no seeds, B or intervals. The check of Table 4's place counts does not concern these rows.

## Files read
- `audits/A1_replication/recompute/TASKS.json`
- `audits/A1_replication/LIST.json`: header and my rows.
- `audits/A1_replication/LIST.md`: lines 1-36.
- `reports/PAPER_DRAFT.md`: lines 60-139, 176-210 and 500-521.
- `experiments/X6_claim1/fault_hunt/readers.json`
- `fault_hunt/trucks_eyes_pairs.csv` and `fault_hunt/walk_eyes_pairs.csv`: structure only.
- `repair_trial/fetched_trucks.csv`
- `repair_trial/judge_checks/README.txt`
- In `groups/`:
  - read: `truck_dropped.txt`, `wanderland_seen.txt`, `ruler_places.csv`
  - counts only: `ruler_places_before_D85.csv`
  - head only: `truck_ruler_places_check.csv`
  - structure only: `truck_ruler_scenes.json`, `truck_scored.json`, `wanderland_ruler50.json`, `wanderland_ruler40.json`, `wanderland_scored166.json`, `wanderland_groups60.json`
- `experiments/X6_claim1/PROTOCOL.md`: grep, and lines 56-67 of section 5.
- `results/dimed_errors/errors_44runs.npz`: set and run names.
- `results/x22/records.jsonl.gz`: keys and set names.
- Directory listings (names only).

I opened no *.py file of the repository, no *.out.txt, no forbidden write-up, no NUMBERS.md and nothing under code/.
