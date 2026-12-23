# K11, amendment 1 (2026-12-23, judge's ruling accepted by the lead before any code or score)

> **RULING 2 of the lead, 2026-12-23 12:10 EST, before any track list, photo or score existed (D35).** The dump may be read once more: resumable, each block written to disk and checked before the next is read, one connection at a time, **hard stop at 5.0 GB total traffic from the start, the lost pass included**. Stop if the server refuses or slows the requests. The data the method uses stays under 3 GB. Write it into NOTES.md as a deviation (lost pass, not a change of method). No third try. Nothing else changes: selection, list sizes, marks and the 25 GB photo limit per group stay as written. If the build stage ended as "partial" for this reason, the review stage checks the finished code, and the run stage makes the lists first, then continues in the order of this amendment.

**AMENDMENT 1 (K11), 2026-12-23, before any code was built or any photo was fetched.** The text below is unchanged; where the two differ, this box rules. Two changes make a PASS easier and are marked (E). All others make it harder or settle an open reading.

**Source and count, first and without photos**
- Photos come only from the IGN server of Panoramax (Licence Ouverte 2.0, credit "IGN / Panoramax"). No other server. OSM-France shuts out AI agents in its robots file, and the catalogue asks that AI models derived from CC BY-SA photos be published openly.
- Tracks are chosen from the weekly GeoParquet dump, never by crawling the search interface. Read only the needed columns, at most 3 GB. Store contributor ids as hashes, never names.
- **(E) Two groups instead of one mixed sample.** *Foot:* median speed under 2.2 m/s. *Bike:* 2.2 to under 7 m/s. Speed = distance / time between neighbouring photos, pairs with no time gap left out. Faster tracks are not used: the idea is about places seen on foot or by bike, but about half of all 360° tracks move at car speed.
- A track qualifies if it is 360°, at least 5,300 px wide, and has a section of 60 to 120 consecutive photos whose GPS positions lie at least 50 m (root mean square) from their centre. Section start by hash; take the shortest section that qualifies. Path length alone is no guard: a 270 m walk back and forth gives bad scale that the halves check understates.
- Rank by sha256 of `x2:k11:<track id>`. Take the first 60 per group, at most 2 per contributor.
- A group is **not run** if its list has fewer than 40 tracks, 25 contributors, or 3 (foot) or 5 (bike) camera models. Also report how many tracks and contributors qualify in all.
- Photo sizes are in the dump. If a group needs more than 25 GB, drop tracks from the end of the list, never below 40; if 40 still need more, the group is not run. Fetch one track at a time and delete its photos once the two views are cut.
- Foot runs first. Write down its result before bike starts. Nothing may change in between.

**Reconstruction and scale**
- pycolmap 4.2.1 (already on `ilab1`), full sphere, no focal length solved. Mask the carrier or vehicle at the bottom of the picture.
- GPS may only choose which photos to match. No position prior, no GPS in bundle adjustment.
- Turn latitude and longitude into local east-north metres. Never Web Mercator: it is .38 too long in ln at 47° north, and no check here would show it.
- Scale S = least-squares similarity fit of horizontal GPS positions on reconstructed positions, with GPS as the noisy side. Path length and end-to-end distance are not allowed: GPS noise makes them too long (+.11 at 1 m noise and 3 m spacing), and both P2 checks miss it.
- **Self test before any real track:** 200 made-up street tracks and 200 straight ones, 90 photos over 270 m at 1.3 m/s, given as latitude and longitude at 47° north, with 3 m GPS noise that fades over 100 s. The mean label error must be within .01 of zero in both sets.
- **Dry run:** 5 tracks from contributors outside both lists. It may set picture size and matching window. Look only at photos placed and run time, never at scale or GPS fit. Then freeze.

**Views for P3**
- Two per usable track, from two different photos in the **middle third** of the section, chosen by hash. Reason: if the reconstruction drifts, half the halves gap understates the label error of a view near the ends (.059 true, .044 read), but not in the middle third (.040 true, .044 read).
- Level, 60 to 75° wide, 4:3, 880 × 660 px; width and direction by hash. Up to 8 directions are tried per photo until a view is valid.
- Valid = at least 100 reconstructed points in view, each seen in at least 3 photos, with at least 3° between rays, at 1 to 50 m, in at least 4 of the 9 cells of a 3 × 3 grid.
- e = median over these points of ln(ensemble depth / (S × reconstructed depth)). The frozen four-model ensemble sees RGB only.

**Marks, read in each group alone**
- D = ln(S from the first half of the photos / S from the second half), both halves cut from the one reconstruction.
- *Placed* = at least 80% of the photos in one model within 60 minutes. *Usable* = placed, |D| ≤ .25, and two valid views.
- **P1:** usable tracks / all tracks on the list, with no replacement. PASS ≥ 50%. KILL < 30%.
- **P2 (E):** PASS if sd(D) over usable tracks, divided by 2, is ≤ .04. KILL if 1.48 × the median absolute deviation of D over all placed tracks, divided by 2, is > .08. Reason: half the gap is the error of the mean of the two halves, which is the 2 to 4% meant here. With 3 m GPS noise good labels (error .02) would pass the undivided mark in only about 3% of draws.
- Odd against even GPS points is **reported only**. Neighbouring photos share their GPS error, so it reads under .01 even when labels are off by .07.
- **P3:** PASS if mean |e| ≥ .10 *and* √(sd(e)² − (sd(D)/2)²) ≥ .08. KILL if mean |e| < .06. Tracks count equally. The second condition also stops one constant error in all labels from passing as something to learn.

**Verdict**
- A group PASSES if P1, P2 and P3 all pass. It is KILLED if any one KILL mark is met. Anything else is "not resolved": no prototype, and no second try on the same tracks.
- The prototype runs only if a group passes, and trains only on that kind of track. X2.2 is closed if every group that ran is killed. Otherwise it is parked. If neither list is long enough, the verdict is "not run".
- Expected on made-up data (60 foot tracks, 70% placed, 5% broken; noise sizes are assumed): good labels pass in 99% of draws at 3 m GPS noise and 46% at 5 m; labels spoiled by 10 m noise pass in 1%; a set with nothing to learn is killed in 99% or more.
