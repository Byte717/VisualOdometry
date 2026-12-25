# LS2 RESULT: the truth-free camera channel of the shared place error. NOT SHOWN (DDAD not readable). NYUv2 alone meets the PASS bar.

**Date:** 2026-12-25.

**Rules:** `RULES.md`, commit ce71b04, sha256 f9ae04a6…8309, after one fresh review (RULES section 7).

**Program:** `ls2.py`, sha256 605ec2b2…1148.

**Run:** one run, exit 0, about 70 s of CPU, no repeat. Output in `ls2.out.txt` and `ls2.json`.

**Data:** exposed sets [E], stored errors only. 0 photos dropped.

**The lead's ruling (quoted in RULES section 0):** a new estimand, not a TB1 rescue.

## 1. Registered verdict

| Set | Readable | Camera channel Ncc > 0 (lower end) | F_id (point ≥ .25?) | Reason |
|---|---|---|---|---|
| **NYUv2** (157 places; 1 calibration) | yes: all controls pass, both feedings | yes: .00028 [.00007, .00051] cut; .00026 [.00007, .00048] whole | .309 cut, .298 whole: yes | meets the PASS bar |
| **DDAD** (50 places; 16 calibrations) | **no** | yes: .00023 [.00011, .00036] cut; .00027 [.00015, .00039] whole | .208 cut (no), .375 whole (yes) | power fails (.33 and .45 against .80), and so does the truth-path control in both primary cells |

**Word: NOT SHOWN.** The rules exempt DDAD from PASS only when its power control alone fails. Here its truth-path control fails as well, which makes PASS impossible. KILL is also not met.

**Why the DDAD truth-path control fails (described afterwards).**
- The planted truth variance S² = .034² = .00116 is 1.6 to 2.4 times DDAD's whole shared place error N (.00049 cut, .00074 whole, at calibration centring).
- The ratio of the planted F_id upper end to the predicted one grows with S²/N across all DDAD cells: 1.09 at 1.0, 1.19 at 1.7, 1.22 to 1.28 at 1.6 to 2.4.
- The point ratios stay at .92 to 1.15.
- So the interval-based check fails where the plant swamps N, while the decomposition itself behaves as predicted. The pre-launch reviewer named this risk.
- One cell (whole, 1.219) sits at the ±20% edge.
- If the control had passed, DDAD's power failure alone would have exempted it, and the word would have been "PASS (DDAD not readable); at Table 4's places, PU1 units pending", resting on NYUv2 alone.

## 2. What the numbers say (primary centring; described, no further mark)

**NYUv2:**
- **The camera channel is real but small.** Ncc is above 0 in both feedings. Ncc alone is .09 to .10 of the shared place error (F_pure), and c_place,cam is about .07.
- **F_id is about .30.** The rest of the identified part comes from the cross term Nx: each line's camera part against the other line's given-camera part.
- Nx is not wholly truth-free: a truth error correlated with the camera parts could enter it.

**DDAD:**
- The camera channel is a larger share: F_pure .37 to .48, c_place,cam about .16, Ncc above 0 in both feedings.
- But N itself is small after calibration centring: .00049 to .00074, against .00107 to .00116 with set centring. So most intervals are wide, and power for a .25·N plant is low.

**Centring matters on DDAD.** Removing the 16 calibrations' means takes about half of N away (set .00116 → calibration .00049, cut). This is the part a shared K-file error could carry. NYUv2 has one calibration, so its centrings coincide.

## 3. What this changes, for the main lead (no paper text proposed here)

- **On NYUv2 only, and as a description** (not a registered pass), about a third of the shared place part runs through the lines' own camera guesses and their cross terms (F_id ≈ .30). The purely camera-guess part, which a wrong truth cannot touch at all, is about a tenth (F_pure ≈ .09).
- **This does not settle the paper's caveat on NYUv2.** At most ~70% of the place part (1 − F_id) could still come from the given-camera path, where a wrong truth acts.
- **DDAD stays open,** because its shared error, after calibration centring, is too small to split with power.

## 4. Limits

- Table 4's places. PU1's units, if committed later, could widen the intervals.
- Two lines and two sets.
- The cross term Nx is counted as "identified" by the spec but is not strictly truth-free.
- DDAD's power is low at 50 places once its 16 calibrations are removed.

## 5. Blind recount

**PASS.** A fresh agent wrote `recount/recount.py` from RULES.md alone (own seed 314159). It ran once after a program error that stopped before any value was computed; that error is kept as `recount/attempt1_program_error.*`.

**It agrees on everything that decides the verdict:**
- the word, NOT SHOWN;
- every primary point value, to 4 decimals (for example F_id .3091, .2978, .2077 and .3752);
- 16 DDAD calibrations;
- every control's pass or fail.

| Control | Run (ls2.py) | Recount |
|---|---|---|
| DDAD truth-path ratio of upper ends | 1.28 (cut), 1.22 (whole) | 1.34, 1.31 |
| DDAD power | .33, .45 | .34, .43 |

**Note:** NYUv2's negative control on whole photos read .905 in the recount against the .90 bar (.955 in the run). It passes in both, but narrowly in the recount.

## 6. Sensitivity at PU1's units (added after PU1, cc44a8d; beside the registered verdict, which stands)

**Label: changes only at too-fine units.** PU1 found every NYUv2 unit too fine (real rooms covered 27% of plants against 90% nominal).

**How it was read:**
- Units and rules are in `UNITS_NOTE.md`, written before the numbers.
- Program: `units_sens.py`, which imports `ls2.py` unchanged and swaps only NYUv2's place labels.
- Output: `units_sens.out.txt` and `units_sens.json`.
- About 53 s of CPU.
- The paper unit reproduced the registered point values to 1e-12.
- Primary cells only (calibration centring, which on NYUv2 equals set centring). The controls, seed, 10,000 redraws and S = .053 are as registered.

| NYUv2 unit | Places | Ncc cut [95%] | Ncc whole [95%] | F_pure cut / whole | F_id cut / whole | Controls | NYUv2 mark |
|---|---|---|---|---|---|---|---|
| paper, // 8 (registered) | 157 | .00028 [.00007, .00051] | .00026 [.00007, .00048] | .097 / .090 | .309 / .298 | pass | meets PASS bar |
| real rooms | 215 | .00021 [.00008, .00035] | .00025 [.00010, .00039] | .067 / .074 | .209 / .213 | pass | **not met**: F_id < .25 (Ncc still > 0) |
| 2×, // 16 | 87 | .00016 [−.00006, .00043] | .00015 [−.00006, .00038] | .070 / .059 | .344 / .312 | pass | **not met**: Ncc includes 0 |
| 4×, // 32 | 46 | .00016 [.0000001, .00040] | .00018 [.00001, .00041] | .075 / .073 | .349 / .329 | pass | meets, at the edge (lower ends ≈ 0) |
| B*, // 256 | 6 | .00009 [−.00001, .00017] | .00012 [−.00002, .00024] | .077 / .096 | .435 / .430 | power fails (.32 / .38) | **not readable** |

**Reading:**
- The verdict word is NOT SHOWN at every unit. DDAD is not swapped, so its failed truth-path control still rules out PASS. At B*, NYUv2 also becomes unreadable.
- The point values of Ncc and F_pure barely move: Ncc .00009–.00028, F_pure .06–.10.
- What moves is whether NYUv2 clears its bars. At finer real units its share falls below .25. At 2× the interval reaches 0. At 4× it sits on 0. At 6 units it cannot be read.
- So the registered sentence "NYUv2 alone meets the PASS bar" holds at Table 4's places only, not at any PU1 unit except, narrowly, 4×.
- No blind recount: the word did not change.
