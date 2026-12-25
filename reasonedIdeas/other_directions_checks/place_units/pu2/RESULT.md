# PU2, result: KILL. Neighbouring NYUv2 rooms are related beyond their room type, so a room redraw is too fine

2026-12-25, about 02:25 EST.
- **Rules:** `RULES.md`, frozen and committed as 691041c (`HASHES.txt`) before the run.
- **Run:** one run (`result.json`), CPU only, using the stored errors and integer type and room ids held in private scratch.
- **Recount:** the rules call for a blind recount only on a PASS, so none was run.

| Rooms, neighbour pairs (215 rooms in index order) | MoGe line η², p | Uni line η², p |
|---|---|---|
| raw | .73, < .001 | .80, < .001 |
| (a) all types centred | .63, .004 | .72, < .001 |
| (b) multi-stretch types centred | .69, < .001 | .81, < .001 |

- **Block level (report only):** at the paper's blocks after (a), p = .011 for both lines.

**Controls (200 plants each, on the real index, type ids and room ids): all pass.**
- C1: a type effect is related raw in 100% of plants and vanishes after (a) in 98.5%.
- C2: dependence beyond rooms is seen after (a) in 95.5%.
- C3: independent rooms give a false KILL in 5.0% of plants, against the ≤ 10% allowed.
- (b) rejects in 63% of C1 plants, which is why (b) cannot decide by itself, and in 9.5% of C3 plants.

## What it means

- The neighbour relatedness PU1 measured is **not only** room-type order. Rooms next to each other in NYU's index are related beyond their type, which points to shared homes, buildings or sessions.
- So a redraw by room is too fine, and **PU1's dependence reading stands**: under its two-level plant, NYUv2 behaves like about 10 independent places, and the paper's intervals on NYUv2 are too narrow.
- The size of the effect is still a model-based estimate. PU2 shows that dependence beyond rooms exists; it does not measure how many independent units there are.
- **For X29-I2's interval calibration:** treat NYUv2's places as dependent beyond rooms. Neither the paper's 8-blocks nor real rooms are independent units.

## Change from the approved design (taken from the single review, before the freeze)

The approved test was on 8-blocks with type means removed. The review showed, on synthetic plants, that individual room effects alone make blocks look related. That would give false KILLs a room redraw already handles. So the primary test was moved to neighbouring rooms, and control C3 was added. The block test is kept as report only. The revised design had no second review (owner's token rule); the controls on the real structure pass.
