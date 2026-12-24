# K41, result: PASS (counted once, 2026-12-23 14:25 EST)
**Enough valid places exist: 407 host photos (mark 240), and 4 families have at least 40 (mark 3, PanoInfinigen among them).** This is a count of supply. It says nothing about any depth model, and no model number was read.

| Family | Hosts | With a second object | Photos tried |
|---|---|---|---|
| Hypersim | 120 (cap) | 115 | 139 |
| PanoInfinigen | 120 (cap) | 94 | 181 |
| TartanAirV2 | 82 | 46 | 714 |
| ARKitScenes | 74 | 8 | 1,333 |
| MetricScenes photos | 11 | 7 | 1,623 |

- 677 pictures from 293 objects, each used at most three times.
- **Recounted by the lead** from `places.jsonl` with other code: same 407 hosts, same families, 270 second objects. No object stands in its own place, no real object in a rendered photo or the other way round, largest distance change .199 (limit .2), smallest depth step .150 (limit .15), one host a site (TartanAir two).
- **Order kept:** the 24 sample places were looked at and the note committed (33e078b) before the log and the count were opened. Earlier the lead had seen one line of the log with the number of usable objects (460 of 697), not of hosts.

**Limits**
- PASS shows only that valid places exist **in photos with a visible level floor**. A STOP would not have tested the idea either.
- "Valid" means valid geometry, not a natural picture: light is not matched, two of 24 objects seen are only parts (a chair back, a lamp shade), about three stand on a raised level surface.
- **Six objects cover 5.8% of the picture in the middle host,** and 10% or more in only 23% of hosts. K1b's text says that the training prototype (D5) then does not open by itself; the lead decides first.
- MetricScenes does not count as a family. Real photos rest on ARKitScenes alone.
- K41 and K1b are explanation only (D44).

Files: `results/x4/K41/` (account name in paths replaced by USER). Cut pictures (28 MB) stay on ilab1 in `/freespace/local/$USER/x4/K41/full`.
