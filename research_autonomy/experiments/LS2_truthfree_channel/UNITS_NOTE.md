# LS2 sensitivity at PU1's units: note written before the numbers (2026-12-25)

**What this is.** The team lead asked for a labelled sensitivity row beside the registered verdict, NOT SHOWN (RULES.md, ls2.py and RESULT.md stay unchanged). No new rules. CPU only.

**Source of the units.** PU1 (`reasonedIdeas/other_directions_checks/place_units/`), commit **cc44a8d**, with rules frozen at 092a29e. Only NYUv2's place labels are swapped; DDAD stays as registered.

| Unit | NYUv2 place label | Units (PU1) |
|---|---|---|
| paper (identity check) | index // 8 | 157 |
| real rooms | the integer room id from NYU's official labelled file, as PU1's gate R0 wrote it. The file is PU1's private `nyu_room_ids.json`, sha256 6598677c…bd4b, the same hash PU1 records in `registered/r0.json`. It is not copied here. | 215 |
| 2× | index // 16 | 87 |
| 4× | index // 32 | 46 |
| B* | index // 256 (PU1 `ladder_NYUv2.json`: "too few units") | 6 |

**What is read.** NYUv2's primary cells: calibration-group centring, cut and whole. NYUv2 has one group, so this centring equals set centring. The following are as registered:
- the three controls;
- 10,000 place redraws;
- seed 20261225, restarted for each unit;
- the per-set mark of `ls2.marks`;
- the truth scatter S = .053. PU1's recomputed values (.047 at 4×, .034 at B*) are not used.

**Label.** PU1 found every unit too fine: even real rooms covered only 27% of 200 plants against 90% nominal. So any change in NYUv2's mark at these units reads **"changes only at too-fine units"**. The verdict word cannot change here, because it rests on DDAD's failed truth-path control and DDAD is not swapped. A blind recount is therefore not triggered.

**Identity check.** Program: `units_sens.py`. Its paper unit must give the same partition as the stored places, and the registered point values of `ls2.json` to 1e-12; otherwise it stops.
