# PU1: how much do the paper's NYUv2 and DDAD intervals depend on the unit of redraw? Rules, descriptive

**Status:** written 2026-12-24 to 25, and frozen only when committed (`HASHES.txt`).

**Approval:** the team lead, delegated by the owner (D146).
- **What was approved:** a descriptive design (the lead: "YES, PU1 becomes descriptive", about 00:55 EST); up to **1.5 CPU hours** in total, including a later drive-group row; CPU only.
- **Data:** no download by PU1. Writes go only to this folder and to scratch.
- **Reviews:** one fresh review (owner's token rule). Its findings are listed at the end, and every one is taken in.

**Why.**
- The paper redraws "places" within sets: NYUv2 index // 8 (157 places) and DDAD frame // 80 (50 places).
- Neighbouring places are related. NYUv2 η² of 8-block pairs is .82 to .86 against .55 by chance, and still .52 against .14 at 64-index groups. DDAD η² of 80-block pairs is .67 to .72 against .49 (TB1 review).
- The real units are now known:
  - NYUv2: 215 rooms, from NYU's official labelled file.
  - DDAD: 50 scenes, from the dataset scout. 37 of the paper's 50 DDAD blocks mix two or three of them.
- The single review showed on synthetic plants that rooms and scenes do not absorb the measured relatedness. All of a planted effect at room level gives an η² of only .64. So the true independent unit is coarser and unknown, probably homes, sessions or drives.
- So PU1 gives **no PASS or KILL.** For every claim it reports how its label behaves across units, and which units a planted structure at the measured strength shows to be adequate.

**Not blind.** I know TB1's relatedness numbers, the paper's printed claims, R0's room counts and the 37-of-50 scene count. No interval at any alternative unit has been computed.

## Units

**NYUv2**
- **Real rooms:** the `scenes` field of NYU's official `nyu_depth_v2_labeled.mat`.
  - The file has sha256 2d724b0c0ab358aa1ce5df855e5bd14a2279ab7202efe22f32a30d612dcb86aa and sits on ilab3; the X18 session downloaded it with the lead's yes.
  - Our photo number n is the file's 0-based index.
  - **Gate R0 passed before the freeze** (`r0_official.py` and `r0_official.json`, counts only): 1,449 entries, 464 scenes, and our 654 photos in 215 rooms, sharing 0 with the other 795. Shifting the index by ±1 would share 220 and 219.
  - The room ids are integers, kept in private scratch (`nyu_room_ids.json`). No per-photo room table is committed. NYU is cited: Silberman et al., ECCV 2012.
- **Blocks:** index // 16 and // 32 (2× and 4×), and B*.
  - **B\*** is the smallest B on 16, 32, 64, 128, 256 at which neither line's B-block means are related at the next pairing (index // 2B). Related means an η² permutation p < .05 with 2,000 permutations, `default_rng(1)`, B ascending, MoGe line before Uni line.
  - If no B qualifies, B* = 256.
  - Units under 10 are marked "too few units".

**DDAD**
- **Real scenes:** the harness builds the step → scene map from `research_autonomy/experiments/X20_ddad_second_truth/scene_list.json`, which must have sha256 727da596ba2a873dc9f5f2462ec789e843da654de8207654ea5545444c815b1f.
  - Photo val/<step>/<camera> belongs to the last scene whose `first` ≤ step.
  - The map must reproduce `our_photos` for all 50 scenes (1,000 photos); otherwise the harness stops.
- **Drive groups:** the `drive_group` field of `X20_ddad_second_truth/scene_drives.json`, committed by the scout as 0ad31a5, sha256 9a452c5318fc83fa2c8edf1c67552719860136ff0752efb6be31128e4bcf8b3a. It gives 23 groups for the 50 scenes.
  - The scout's rule: the archive has no drive ids, so scenes are sorted by start time (taken from CAMERA_01 file names), and a new group begins when a scene starts more than 60 s after the end of every earlier scene.
  - A photo's group is its scene's group.
  - **Data notes from the scout, reported in RESULT.md:**
    - four pairs of scenes overlap in time and share photos (000151+000172, 000152+000168, 000165+000185, 000170+000180);
    - one photo is in our 1,000 twice: val/000148/CAMERA_05 is the same as val/001879/CAMERA_05.
  - **The duplicate photo** has the same image and different depth (the lead). In every alternative unit map (scenes, drive groups, blocks; never the paper's own units) both of its rows get the unit of val/000148/CAMERA_05, so it is never two independent places. The data are not changed: the paper's programs keep both rows. The lead's instruction is "count it once in the unit maps".
  - **The drive groups are the coarser real unit.** Their sizes are 9 of 1, 5 of 2, 6 of 3, 2 of 4 and 1 of 5 scenes. Because overlapping scenes are not fully separate, the four overlapping pairs are reported as a limit of the scene unit.
  - Cross-check: `ddad_val_scene_map.csv` (sha256 537f788073835de77f807a804d0de278b1b9c77a2ae1608d2fd8b221d0f170e2, frame_id to scene_id) must agree with the harness's own map on all 1,000 photos, except the duplicate's reassignment. If it does not, the DDAD step stops.
- **Blocks:** frame // 160 and // 320, and B* on 160, 320, 640, 1280 by the NYUv2 rule.

**iBims-1** (negative control): consecutive name-sorted blocks of 2 and of 4.

## Runs: 9, each changing both sets together

| Run | NYUv2 | DDAD | Seed stream |
|---|---|---|---|
| baseline | paper | paper | paper's |
| seed | paper | paper | alternate |
| real | rooms | scenes | paper's |
| real_seed | rooms | scenes | alternate |
| x2 | // 16 | // 160 | paper's |
| x4 | // 32 | // 320 | paper's |
| bstar | B* | B* | paper's |
| ibims2 | paper (iBims-1 in blocks of 2) | paper | paper's |
| ibims4 | paper (iBims-1 in blocks of 4) | paper | paper's |

A 10th run, **drive** (NYUv2 rooms, DDAD drive groups), is part of the main run now that the scout's file is committed.

- The alternate stream is `default_rng([*SeedSequence(s).generate_state(4), 99991])` in place of `default_rng(s)`.
- **Budget:**
  - The registered run stops if its own CPU exceeds 70 minutes.
  - Building and testing before the freeze used about 14 CPU minutes.

## Programs and claims

- **Recounted programs:**
  - `code/paper_numbers.py`, `paper_numbers_2.py` (all parts) and `paper_numbers_3.py`;
  - `code/c1_score.py`;
  - `code/x12/e28_without_diode.py`, `e28_without_diode_2.py`, `last_checks.py` (A, B, C) and `diode_width.py`;
  - `code/x22/judge.py`, `after.py`, `shared.py` and `shared_after.py`;
  - `code/driver_x8/x8_recount.py` (both parts; its `blk()` is swapped).
- **The fidelity gate passed before the freeze:** all 15 programs reproduce their committed outputs byte for byte at the paper's units, and an identity swap changes nothing.
- **How units are swapped:** in memory, for NYUv2, DDAD and iBims-1 only:
  - `paper_numbers.place`, `c1_score.site`, the counting-P labels of `e28_without_diode.read_public`, and `x8_recount.blk`;
  - the mirror's copy of the Table 4 file, for `paper_numbers_3`, which also rebuilds its own Table 4 check (`PN3_REFIT_TABLE4 = True`).
  - Everything else stays the paper's.
- **Python `-O` for all 9 runs.**
  - Why: `x22/judge.py` and `paper_numbers_2` A19 assert values printed at the paper's units. The review checked that `-O` changes no printed number: there is no `__debug__`, and no assert has an effect on output.
  - `flips` refuses to run unless the baseline outputs at `-O` equal the fidelity run's paper outputs, timing lines apart.
- **Claims:** the 82 entries of `claims_map.json`, mapped by an agent from draft 10 (commit 8089f15). X29's ledger was not committed when these rules were written.
- **Not recounted, listed in RESULT.md by index and N-number:**
  - (a) Claims whose places are single photos: e28 countings F and T, `paper_numbers_2` B12, `last_checks` and `diode_width` F, r10_dimed and r10c, LINES, x8 part 1, Block D. These are finer than the paper's blocks and are not changed by any swap. The harness lists them from `claims_map.json`'s place code.
  - (b) Claims whose programs are uncommitted or cannot run: the CLAIM2 judge (its committed recounts are used), K50 and X16.
  - (c) e28's three C1 lines, which stay at the paper's units. `c1_score` and x8 part 2 recount the same quantities.

## Flips

- **Class** of every printed interval: above 0, below 0, or includes 0.
- **Alignment:** lines are aligned after masking numbers. On lines that do not align, intervals are still classified when their count matches, and marked "line not aligned".
- **A flip** is a class that differs from the baseline at the same position.
- **For the run `real`,** a flip counts only if it also differs between `real_seed` and `seed`. Otherwise it is a "Monte Carlo edge", and all four intervals are listed.
- **For x2, x4 and bstar,** a flip that `seed` also shows is marked "Monte Carlo edge" and listed.
- **Attribution by hand:** every flip, and every not-aligned line in a program any claim cites, gets a claim index from `claims_map.json` or "none (checked)". This happens after the run and before RESULT.md, and is checked by the blind recount.

## Positive control (two-level synthetic plant; it gates the reading of each unit, not a verdict)

- **The plant,** on each set's real photo index, true mean 0:
  - a room or scene component, plus a coarse component (NYUv2 index // 256; DDAD frame // 800), plus independent photo noise;
  - two shares, calibrated so that the mean η² over plants matches both measured values, each within .03. For NYUv2: 8-block pairs (index // 16 groups) and index // 64 groups. For DDAD: 80-block pairs (// 160) and // 400 groups.
  - The measured values are the mean over the two lines on the real data, computed in the control step.
  - If both cannot be matched, the closest pair is used and the miss is reported.
- **Statistic:** the place-equal mean, with its 90% interval from 10,000 multinomial redraws seeded as in `e28.means`. This is the paper's redraw scheme; the level is 90% so that coverage can be checked at 200 plants (`default_rng(7)`).
- **Per unit** (paper, rooms or scenes, 2×, 4×, B*, and drive groups when present):
  - **"covers"** at ≥ 85% coverage;
  - **"too fine"** at < 85%;
  - with under 10 units, also "too few units".
- **Effective units (description only, the lead's addition):** N_eff = n × V_indep / V_true per set.
  - n is the paper's number of places.
  - V_indep is the mean over plants of s²/n, with s² the plant's variance between places.
  - V_true is the variance across plants of the place-equal mean.
  - It gives one sentence: "under the measured relatedness, NYUv2 behaves like about N_eff independent places".

## Reading (descriptive; no PASS or KILL)

For each recounted claim, its label at every unit, then one of four words:
- **robust:** unchanged at every unit the plant shows to cover, with at least one such unit;
- **unit-dependent:** its class changes at a unit that covers. The unit and the corrected interval are given;
- **changes only at too-fine units:** listed, but not called unit-dependent;
- **unchanged at all units tested, all too fine:** if no tested unit covers.

**Negative controls:**
- A class change caused only by iBims-1 regrouping, beyond what `seed` also shows, marks that claim "fragile to any regrouping".
- `seed` gives the Monte Carlo edges.

**DDAD** is read as a sensitivity: registered tests keep their verdicts, and this reading is shown beside them (the lead's framing).

## Commands (in order; `H = ~/.venvs/orin/bin/python -I -B pu_run.py`)

```
$H fidelity
$H r0 --official r0_official.json <scratch>/nyu_room_ids.json
$H ladder NYUv2 ; $H ladder DDAD
$H control NYUv2 ; $H control DDAD
$H variant baseline ; $H variant seed ; $H variant real ; $H variant real_seed
$H variant x2 ; $H variant x4 ; $H variant bstar ; $H variant ibims2 ; $H variant ibims4
$H flips
```

- Every registered output refuses to be overwritten.
- `HASHES.txt` must list RULES.md, pu_run.py, pu_lib.py, claims_map.json, r0_official.py and r0_official.json. The guard fails on a missing or changed file.
- A blind recount follows, by a fresh agent and from these rules alone, of every cell that changes a class and every reading word that rests on one.

## Review record

**The single fresh review found:**
- the gating control could not pass at any available unit, so the run became descriptive (the lead's yes);
- per-photo claims hid inside recounted programs; they are now listed as not recounted;
- one seed stream excused edges, so the `real_seed` and `seed` pair was added;
- attribution by matching interval ends missed claims, so it is now by hand;
- the DDAD map was not pinned; it is now built in the harness from a pinned `scene_list.json`;
- the control's text did not match the code; it is rewritten;
- the CPU budget is now 1.5 h, with a 70-minute stop;
- intervals on not-aligned lines were not classified; they now are;
- the freeze guard had gaps; it now covers all six files.
