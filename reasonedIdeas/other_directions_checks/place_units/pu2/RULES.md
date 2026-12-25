# PU2: does NYUv2's neighbour relatedness come from room-type order or from dependence? Rules, written before any residual is computed

**Written:** 2026-12-25, about 02:35 EST. Frozen when committed (`HASHES.txt`).

**Approval:** the team lead, delegated (D146): "Next, approved: your task 1, call it PU2".
- **Scope:** counts only on ilab3, the login-name grep before every commit, one reviewer (owner's token rule), and a blind recount only if it passes.

**Why.**
- PU1 found NYUv2's neighbouring 8-blocks strongly related: η² .84 (mean of the two lines) against about .55 by chance. A two-level plant at that strength gave about 10 effective places.
- But NYU's labelled index bunches room types. Among our 654 test photos there are 16 types in 37 stretches, and 8 of the types (64 photos) occur in a single stretch.
- If the relatedness is only differences between types, a redraw of rooms is adequate and "about 10" is wrong. If it survives the removal of type effects, the dependence reading stands.
- X29-I2's interval calibration depends on the answer.

**Data.**
- Errors: `research_autonomy/results/dimed_errors/errors_44runs.npz`, NYUv2's 654 photos, camera unknown. The lines are the paper's: the MoGe line is the mean of moge2 and metricanything_pointmap; the Uni line is the mean of unidepth_v2 and unik3d.
- Room type: the scene name of NYU's official labelled file (on ilab3; sha256 2d724b0c…), with its trailing number and letter removed. It is extracted by `types_official.py` as integer ids, kept in private scratch (`nyu_type_ids.json`), never committed.
- Counts known before the freeze: 16 types, 37 stretches along the test order, 8 types in a single stretch (64 photos), 2 to 191 photos per type.

## Method (revised after the single review, before the freeze)

**Why the unit moved from blocks to rooms.** The review showed, on synthetic plants on the real index with the real type and room ids, that centring by type leaves each room's own effect in place.
- Rooms span neighbouring 8-blocks, so independent rooms alone make blocks look related: about 9 to 12% p < .05 per line, against 5%. A room redraw already handles that.
- So the question "is a room redraw adequate?" is tested on the rooms themselves.

**Primary test (rooms).**
- Each line's room means (photos equal within a room) for the 215 rooms (integer ids in private scratch, `nyu_room_ids.json`, from PU1's gate R0), ordered by each room's first photo index.
- Neighbouring rooms are paired (rank // 2), and η² between pairs is compared with 2,000 permutations (PU1's `pair_test`, `default_rng(1)`), for both lines.

**Variants of the room means:**
- **raw**;
- **(a) all types centred:** each room minus the mean of its type, rooms weighted equally;
- **(b) multi-stretch types centred:** only the 8 types that occur in two or more stretches are centred.

For a single-stretch type, the type mean is also the mean of the neighbouring rooms in that stretch. So centring it removes neighbour relatedness inside the stretch, of either origin.

**Report only (block level, with the caveat above):** the earlier design, 8-block means paired at // 16 and the ladder 16 to 128, under raw, (a) and (b).

**Checks before any test:**
- the type file must reproduce 16 types, 37 stretches, 8 single-stretch types and 64 photos in them;
- the room file must hold exactly our 654 photos in 215 rooms;
- every room must have one type.

Otherwise the program stops. The extractor is `types_official.py` (run on ilab3, counts only).

## Marks

- **PASS (neighbouring rooms are not related beyond type: a room redraw is adequate):** p ≥ .05 for both lines at the room level, under (a) and under (b).
- **KILL (neighbouring rooms are related beyond type: dependence beyond rooms, such as homes or sessions):** p < .05 for either line under (a).
- **NOT SEPARABLE:** (a) clears and (b) does not. This is the expected outcome if type order is the whole story, because (b) leaves 64 photos raw. So it gives **no** support to "about 10 places", and it is reported with (b)'s rejection rate under C1 and C3.

## Controls (synthetic plants on the real index, type ids and room ids; 200 plants each, `default_rng(11)`; tested at the room level)

- **C1, a type effect must vanish:** plant = 0.9·u[type] + √.19·noise (per photo).
  - Raw, p < .05 in ≥ 80% of plants.
  - After (a), p ≥ .05 in ≥ 90%.
  - If C1 fails, nothing is read.
- **C2, dependence beyond rooms must be seen:** plant = √.30·u[type] + √.47·v[index // 256] + √.23·noise. The .47 is PU1's fitted coarse share.
  - After (a), p < .05 in ≥ 80%.
  - If C2 fails, a PASS reads "not readable: no power to see dependence". KILL and NOT SEPARABLE are still read.
- **C3, no false KILL from independent rooms** (the review's addition): two lines, each √.30·u[type] + √.51·w[room] + √.19·noise_line, with u and w shared by the two lines and the noise independent. PU1's room share is .51; there is no coarse part.
  - With the real two-line KILL rule (either line p < .05 after (a)), the false-KILL rate must be ≤ 10%.
  - Otherwise a KILL reads "not separable from room effects".
- **Reported beside the mark:** (b)'s p < .05 rate under C1 and C3.

## Report

- p and η² for raw, (a) and (b), at the paper's blocks and on the ladder;
- the control rates;
- the mark;
- one sentence on what it means for PU1's "about 10 places" and for X29-I2.

**Process:** rules, `pu2.py` (selftest on made-up data only), one reviewer, a commit by path, one run, and a blind recount only on a PASS. Then a report of six lines or fewer to the lead, copied to X29 (local_98689a05).
