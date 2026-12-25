# PU1, result: how much the paper's NYUv2 and DDAD intervals depend on the unit of redraw (descriptive; no PASS or KILL)

2026-12-25, about 02:10 EST.
- **Rules:** `RULES.md`, frozen and committed as 092a29e (`HASHES.txt`, six files) before any alternative unit was computed.
- **Run:** one registered run (`registered/`; program outputs in `out.tar.gz`, kept locally but not committed: the repository ignores it). It used 32.9 CPU minutes, plus about 14 before the freeze for building and testing; the budget was 1.5 h. No GPU or download.
- **Status:** the claims are from paper draft 10 (82 entries in `claims_map.json`), and everything is exposed **[E]**. DDAD is read as a sensitivity beside the registered verdicts, as the lead framed it.

## In short

1. **Neighbouring places are related, and the paper's units do not follow real places.**
   - NYUv2: block means stay related at every block size up to 128 photo indices (Uni line p .04 at 128). Only at 256 do they stop, and that leaves 6 units.
   - DDAD: 37 of the paper's 50 "frame // 80" places mix two or three real scenes. B* is 160, with 25 units.
2. **If that relatedness is shared random structure** (the positive control's two-level plant, calibrated to the measured η²), **every available unit is too fine.**
   - The paper's own 90% intervals would cover the true value in **32.5%** of plants on NYUv2 and **63%** on DDAD.
   - Real rooms and scenes do no better: 27% and 69.5%. Neither do drive groups: 70.5%.
   - Under this structure, NYUv2 behaves like about **10 independent places** (the paper redraws 157) and DDAD like about **15** (the paper redraws 50). This is description only.
3. **But part of NYUv2's relatedness may not be dependence at all** (seen after the run; decides nothing).
   - NYU's labelled index bunches room types: the 27 types appear in only 51 runs along the 1,449 indices, where a random order would give more than 1,000.
   - So much of the large-scale relatedness may be fixed differences between room types that sit next to each other in the index. A redraw of rooms already treats those correctly.
   - The figure of about 10 places therefore holds only if the large-scale structure is random. It is a lower bound for that reading, not a measurement of NYUv2.
4. **22 of the recounted claims change class at at least one alternative unit.** The direction depends on the unit:
   - at the real units (rooms and scenes, and drive groups), several claims with an interval end near 0 **become** shown;
   - at coarse blocks (4×, B*), claims resting on NYUv2 or DDAD alone **weaken**.
   - Under the rules' reading, no unit covers, so every change reads "changes only at too-fine units", and every other recounted claim reads "unchanged at all units tested, all too fine". The table below is the useful part.

## The units, and the positive control

| Set | Unit | Units | Coverage of a 90% interval (200 plants) | Word |
|---|---|---|---|---|
| NYUv2 | paper, index // 8 | 157 | 32.5% | too fine |
| NYUv2 | real rooms (NYU's official file; gate R0 passed) | 215 | 27.0% | too fine |
| NYUv2 | // 16 | 87 | 38.0% | too fine |
| NYUv2 | // 32 | 46 | 47.5% | too fine |
| NYUv2 | B* = // 256 | 6 | 84.0% | too fine; too few units |
| DDAD | paper, frame // 80 | 50 | 63.0% | too fine |
| DDAD | real scenes (scout's scene_list.json) | 50 | 69.5% | too fine |
| DDAD | drive groups (scout's scene_drives.json) | 23 | 70.5% | too fine |
| DDAD | // 160 (also B*) | 25 | 69.0% | too fine |
| DDAD | // 320 | 13 | 72.0% | too fine |

**How the plant was fitted:**
- NYUv2's plant could not match both measured η² values within .03. The measured values are .841 at // 16 and .524 at // 64; the plant gives .802 and .563, missing by .039 each. The closest pair is used, as the rules say. Shares: rooms .51, coarse (// 256) .47, photo .02.
- DDAD's plant matches within .03. Shares: scenes .86, coarse (// 800) .14.

**Effective units** (N_eff = n × V_indep / V_true, description only): NYUv2 **10.3**, DDAD **14.7**.

## Claims that change class at a unit

These are the claim-index numbers of `claims_map.json`. Classes are taken against 0; ⊂0 means the interval includes 0.
- "MC edge": the seed-only control also flips the claim.
- "zero end": an interval end is exactly 0.0. The rules read it strictly as "includes 0", but a sign-aware reading (the programs' own words) would differ.
- All changes are at units the control calls too fine.

| # | Claim (draft 10), N | Paper units | Real (rooms + scenes) | Drive (rooms + drive groups) | 2× | 4× | B* | Notes |
|---|---|---|---|---|---|---|---|---|
| 7, 46, 74 | Whole photos: UniK3D-L's lead not shown, so "1 of 3 rerun leads clear" (N595–N602, N641, N652) | 9.5 [−.0, 18.1] ⊂0 | [.4, 18.3] **above** | [.4, 18.6] **above** | ⊂0 (zero end) | [.3, 18.5] **above** | ⊂0 | Zero end; the seed run also includes 0. "1 of 3" becomes "2 of 3" at real, drive and 4×. |
| 44 | MetricAnything over the constant without KITTI not shown (N595–N597, N640) | [−.1, 10.0] ⊂0 | [.5, 10.5] **above** | [.4, 10.6] **above** | same | same | same | MC edge in the sign-aware reading |
| 22 | True camera: NYUv2 c not clearly above 0 (N461) | cut [−.08, .19], whole [−.01, .23] ⊂0 | cut [.04, .28], whole [.09, .32] **above** | **above** (as real) | same | same | cut [−.65, −.25], whole [−.45, −.20] **below** | NYUv2's state goes from refuted to open at real (paper_numbers:25) |
| 34, 36 | Without DIODE, UniK3D-L and Depth Pro 2 L leads not clear; "five become three" (N389–N394, N415, N416, N519) | UniK3D-L [−.3, 22.0], DP2-L [−.4, 15.3] ⊂0; 3 | same | DP2-L [.2, 15.9] **above**; 4 | same | UniK3D-L [.6, 22.8] **above**; 4 | same | 4×: MC scale (judge line 75 flips with the seed too) |
| 50 | Without KITTI, UniDepthV2-L still changes with feeding (N605, N642) | −4.1 [−7.1, −.8] below | same | [−6.7, .5] ⊂0 | same | same | same | |
| 8 | DDAD whole-photo place part shown (N630–N634, N645) | c_place [.26, .61] above | [.31, .67] | [.22, .73] | [.11, .63] | [−.04, .82] ⊂0 | [.12, .64] | 4× only ("five of seven" becomes four) |
| 16, 24 | Table 4 NYUv2: average against the better line not clearly better (N321, N398) | [−18.4, 1.5] ⊂0 | [−16.5, .8] | same | [−24.2, 3.7] | [−32.6, −.8] **below** | ⊂0; c [−.81, .56] ⊂0 | 4×: the average is clearly worse on NYUv2 |
| 17, 24 | Table 4 DDAD: average against the better line (N325, N398) | [−26.6, 6.5] ⊂0 | [−22.7, 7.0] | [−39.6, 9.8] | [−42.6, 4.1] (B8 state hold → open) | [−40.5, −5.2] **below** | [−43.4, 3.5] | |
| 21 | DDAD c_place without UniDepthV2-L includes 0, so it "hangs on that model" (N460) | [−.07, .56] ⊂0 | [−.06, .53] | [−.45, .57] | ⊂0 (state lines change: "changes on none") | [.12, .90] **above** | ⊂0 | 4×: it no longer hangs on UniDepthV2-L |
| 5, 76 | True camera, whole photos: the constant harms NYUv2 (N593, N594, N615, N616) | [−19.6, −2.4] below | same | same | same | same | [−25.1, 1.6] ⊂0 | B* only (6 NYUv2 units) |
| 43 | Whole photos, no camera: the constant helps NYUv2 by 11.4% (N620, N621) | [5.0, 17.2] above | same | same | same | same | [−2.5, 23.2] ⊂0 | B* only |
| 80 | NYUv2 c falls on whole photos, and changes with the camera (N646, N647, N655) | whole [.03, .35] above; change [−.25, −.13] below | same | same | whole ⊂0 | whole ⊂0 | all four ⊂0 | |
| 30, 37 | Own constants: two lead clearly, UniK3D-L on the edge (N356–N361, N421) | [−.1, 19.0] or [.1, 19.0] at the edge | same | same | count 2 → 3 of 18 | [.1, 19.1] above | count 2 → 3 | MC edge: the seed run flips it too |
| 63 | DIODE scenes: MoGe-2 ViT-B no longer clearly trails (N519, N523, N526) | [−21.3, .09] ⊂0 | line not printed (inferred) | as real | as real | same | same | Edge; seed-sensitive |
| 66 | Counts "two to five stay …" (N522) | counts | same | without DIODE 3 → 4 | without KITTI over the constant 2 → 0 | several counts move | 2 → 1 | Counts only |
| 23 | Average's lead without DIODE (N317, N348–N350) | [1.0, 19.5] above | same | same | same | same | same | **Fragile to any regrouping:** iBims-1 in blocks of 4 gives [−.1, 19.9] |
| 18, 19, 20 | DDAD and NYUv2 truth scatter (N435, N459) | DDAD .034 [.022, .043], NYUv2 .053 | no class change | — | — | NYUv2 .047, DDAD .028 | NYUv2 .034, DDAD .027 [.017, .035] | Values move, but no class changes; "6 of 10" is unchanged |

- **The other recounted claims** do not change class at any unit tested: "unchanged at all units tested, all too fine". Their full intervals are in `attribution.csv` and `registered/flips.csv`. The 115 flip rows of printed lines that are not draft-10 claims are marked "none (checked)" there.
- **Monte Carlo edges** (the seed-only run, 13 positions) are listed in `registered/flips.csv` and the recount notes. They include KITTI's true-camera c [−.56, −.01] (#22's KITTI part, which also changes with the seed).

## Not recounted (35 entries; `registered/not_recounted.csv`)

- **(a) Single photos as places:** 14 entries, plus 4 partly. Examples: N012, N296, N302–N303, N395/N517, the LINES tables, N090 (Block D), N320, N403, N017, N406/N518, N525. These use units finer than the paper's blocks, so they are the most exposed to the relatedness above. No swap changes them, and they are not recounted here.
- **(b) Programs uncommitted or not run here:** the CLAIM2 judge (9 entries; their committed recounts are part of the table), K50 (1) and X16 (6).
- **(c)** e28's C1 lines stay at the paper's units. c1_score recounts the same quantities, and none changes class.

## DDAD data notes (from the scout, checked here)

- The harness's step → scene map reproduces the scout's counts for all 50 scenes, and agrees with `ddad_val_scene_map.csv` on all 1,000 photos.
- Four pairs of scenes overlap in time and share photos (000151+000172, 000152+000168, 000165+000185, 000170+000180).
- One photo is in the 1,000 twice: val/000148/CAMERA_05 is the same as val/001879/CAMERA_05, with different depth. The paper counts it twice. In every alternative unit map here, its two rows share one unit.

## What this means for the paper (input for the main lead)

1. **"Places" on NYUv2 and DDAD are stand-ins.** DDAD's mix real scenes in 37 of 50 cases.
   - Neighbouring places are strongly related on both sets.
   - If that relatedness is shared random structure, the sets carry about 10 (NYUv2) and 15 (DDAD) independent places, and the paper's intervals there are much too narrow.
   - On NYUv2 part of it is probably room-type order, so this is a bound for one reading, not a measurement.
2. **Claims that hang on these intervals at the edge** change class when the unit changes, in both directions:
   - #7/#46/#74, UniK3D-L's whole-photo lead, and #44, MetricAnything over the constant without KITTI, become shown at the real units;
   - #5/#76 (the constant harms NYUv2 with the true camera) and #43 (the constant helps NYUv2 without a camera) lose their interval at B*;
   - #8, DDAD's whole-photo place part, loses it at 4×.

   Such sentences are better written as "on the edge" than as "shown" or "not shown".
3. **One sentence the paper could carry:** "Our redraws treat blocks of neighbouring photos as independent places. On NYUv2 and DDAD neighbouring blocks are related, so the intervals on these sets are too narrow if that relatedness is dependence. The claims that rest on them at the edge change with the unit (Table S-PU)."

## Checks

- **Fidelity gate:** all 15 programs reproduce their committed outputs byte for byte at the paper's units, and an identity swap changes nothing. The registered baseline at `-O` equals the fidelity outputs (`flips` checks this).
- **Blind recount** (a fresh agent, from the rules and the raw outputs; scripts in `verification/recount/`):
  - It agrees with all 164 shared cells, and finds every flip that the seed did not also flip.
  - Its corrections are folded into the table above: missing Monte Carlo edge rows, attributions of the twin lines for claims 17, 18/19, 21, 22 and 30, and claim 23 read as "fragile to any regrouping".
  - It notes the zero-end reading: a sign-aware reading would change 36 cells, and makes #44's flip at real a Monte Carlo edge.
- **Negative controls:**
  - iBims-1 regrouping changes 3 positions (blocks of 2) and 10 (blocks of 4); only #23 among the claims.
  - The seed-only run gives 13 Monte Carlo edges.
  - `real_seed` against `seed` confirms every flip counted at real.

## Limits

- The positive control is a model of the relatedness: two levels, calibrated to two η² values. On NYUv2 it missed by .039, outside the .03 the rules ask for. The coverage figures and N_eff hold only for that model.
- Homes and sessions are not known for NYUv2, nor drives with ids for DDAD; the drive groups are by time alone. So the true independent unit is not identified.
- The attribution was made by an agent, then recounted blind. The judgement calls are listed in `attribution.csv`'s notes.
- **No per-photo room table is in this folder.** The room ids live in private scratch only.

## Files

- `RULES.md`, `HASHES.txt` (commit 092a29e);
- `pu_run.py`, `pu_lib.py`;
- `claims_map.json`;
- `r0_official.py`, `r0_official.json`;
- `registered/` (r0, ladders, controls, flips, not-aligned lines, not recounted, CPU ledger);
- `attribution.csv`;
- `out.tar.gz` (every program's output for every run). It sits beside these files but is not committed, because the repository ignores `*.tar.gz`; the same outputs are in scratch at `pu_mirror/out/`;
- `verification/recount/` (the blind recounter's scripts and notes).
