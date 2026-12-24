# Final ruling on the open readings of section 5 (ruler error), 2026-12-23 15:05 EST

Workflow `wf_f4d9f5eb-5cf`: two judges, one opponent, one final judge. Written before any ruler number exists. Accepted or changed by the lead in DECISIONS.md D84.

## Summary
All 13 points are settled, and section 5 is written out in full, so nothing has to be merged from the two judges.

**The ten objections**

| Objection | Decision |
|---|---|
| 7: half of (a) rests on a false sentence | Accepted. Nothing is subtracted from (a). New reason: against the trusted cells a place can be pulled up or down by (a) |
| 13: a repair after tau locks the test | Accepted: truth of ALL photos is made before tau. His way back after tau is rejected as not needed; the owner is asked instead |
| 6: the dry run is blind | Accepted: edge check before any fit, two readers judge the drawings. A "wrong" without a found fault stops the measurement |
| 2: known see-through error at scored places is ignored | Accepted: it can only raise tau |
| 7: cutting bands eases a run too far | Accepted: no run if less than half of the scored truth cells is left |
| 13: unit for missing scenes | Accepted: at most 1 of 26 places and 5% of the scenes; motorway stops nothing |
| 13: data faults that are no crash | Accepted as a closed list of reasons |
| 5: detector still open | Accepted: detector and masks are fixed and hashed before tau |
| 2: sharp edge at one half | Accepted: rule kept, said openly in section 11 |
| 13: "once" is guarded by a file name only | Accepted: one fixed name, hashes committed first |

**What it costs and brings (made-up trucks)**
- **M1 gets harder:** at 10% changed cells it holds in .38 of worlds instead of .68. At 3% almost nothing changes. The real share is unknown.
- **tau now covers the see-through error:** with 5% see-through places of each kind, the real error lay above tau_total in .03 of allowed runs instead of .47.
- **Easings that remain, all named in section 11:**
  - photos from one half on have no truth, in the ruler and in the score
  - moving cars leave the fit of (b); without this one car pushed (b) to -.144 although the laser was right
  - an unreadable motorway bound stops nothing
  - one evenly see-through band can be cut

**The lead must do before the measurement**
1. Log two decisions: (a) is also read from scored photos (changes D51 for this part), and the code opening scored files is not "reading" in the sense of D57.
2. Commit the name of the seen Wanderland scene. I could not find it.
3. Name the detector and finish the ruling on the Wanderland photos (D70, D73) first.
4. Have the code changes made and reviewed once. Part of the new lines for x6_tau.py is tried in memory; the rest is only described.

**Limit openly stated in the text:** if the models are wrong in the same see-through cells, a photo's error against the right truth can move by up to twice (a). tau does not count this.

## Points

**1. YES. Part (c) over the whole range is computed in both ways, and the larger tau counts. The sentence stands in the text for section 5.** (neutral)

Each reading alone hides one kind of error (first judge's worlds: tau_total .016 against .032). Nobody objected. Against the present code nothing changes; against the bare text it is harder.

**2. One laser-only see-through rule for scored, ruler and motorway photos. If the strict filter changes or empties half or more of a photo's truth cells, the photo has no truth. If it does so in one band, the photo has no truth in that band. No cap, no median over photos, nothing left out in the ruler alone. ADDED: the mean square of (a) is also taken over the scored photos. If it is larger there, both tau grow by the difference.** (both ways)

Opponent, scored photos just under one half: ACCEPTED. The filter runs on them anyway, so ignoring a known error would hide it. In my 60 made-up worlds per row, with 5% see-through places of each kind, the real error lay above tau_total in .47 of allowed runs without this step and in .03 with it. It can only raise tau, never fill n, never choose bands. The lead must log that it changes D51 (2) for part (a) only. Opponent, the cliff (one ruler photo at 49% can stop the run, one at 52% is dropped): ACCEPTED as an open sentence in section 11. RUN: easier for photos from one half on (a median has no limit there, so such a photo cannot be scored either), harder through the added step. PASS: harder.

**3. Only places with a value for at least one part in the band or range are redrawn. Places that lose all photos by the 10% rule after the cut are not redrawn and do not count in n.** (neutral)

As coded. A place without cells says nothing about the band. No objection.

**4. The motorway ruler value is the UPPER BOUND, tau_total and tau_place by the same formulas, over the bands left AFTER the cut. The measured value is printed beside it. It decides nothing.** (easier)

M1 and M3 use upper bounds, so the motorway rows need the same kind of number. Only new against the code: an unreadable bound no longer stops the test (point 12).

**5. Confirmed: at least 20 cells per photo and band, counted for (a) before the strict filter; the band edges; masks required; the far band still borrows the 20 to 40 m value when that band is cut, as long as a band under 40 m is left. The fit of (b) leaves out edges on people and vehicles in BOTH sets: accepted. The detector is fixed before tau.** (both ways)

The fit rule is an easing, so I tested it. In 7 made-up truck streets with a right laser and two cars that move .25 to .48 m, the true shift of the photo's median was 0. With the cars in the fit, (b) said up to -.144 (root mean square .054); with the cars left out .004. One such scene alone at its place adds .144/5.1 = .028 and would stop the run although the ruler is right. The fit then measures the car. The moving car's own wrong cells are in no part; section 11 says so. Opponent, detector and masks named and hashed before tau: ACCEPTED, neutral. Masks required: harder.

**6. YES, on the four seen scenes (nine photos: 3 x 2 truck, 1 x 3 Wanderland), after the commit and before the measurement. Two checks are dropped: 'the fit stays inside its limits' and 'the change in (b) is under .10'. New check, before any fit: the laser's outlines lie on photo edges at least 1.1 times better at the given place than after a move of 30 cm or a turn of 4 degrees. The drawing decides: two readers judge it before any value is opened.** (neutral)

Opponent: ACCEPTED. I ran his test again: all 10 wrong clouds, mirrored ones too, passed both old checks. The new check in his 6 rooms: yes for 6 of 6 right clouds, no for 27 of 30 wrong ones. In my 6 truck streets: yes for 5 of 6 right clouds (the sixth just missed), no for 35 of 36 wrong ones. It does not show an error of 5 cm in streets. Stricter than his text: if a reader calls a drawing wrong and no fault is found, nothing is measured and the owner is asked. The three truck scenes move at 2.1, 9.1 and 16.0 m/s (public pose table), so a badly wrong time stamp can show. Neutral for run and pass.

**7. For tau_place NOTHING is subtracted from (a). The averages of (b) and (c) are subtracted. The second judge's half of (a) is dropped. ADDED: if the bands left hold less than half of the truth cells of the scored photos, there is no run.** (both ways)

Opponent: ACCEPTED, with a cleaner reason. (a) says how far the see-through cells can pull the median away from the cells both filters trust. Truth too far pulls down; a model that also looks through pulls up. So a place can lie anywhere from -(a) to +(a), and the widest spread is exactly the root mean square of (a), also when (a) is uneven. 'Size without direction' was the wrong reason for the right rule. In made-up worlds with this full spread at 10% changed cells, tau_place was too small in 1.00 (as coded), .98 (second judge) and .00 (now). PRICE, M1 at true sharing .5: .68 before, .38 now at 10% changed cells; .68 and .67 at 3%. Against the RIGHT truth a photo could move by 2 x (a) if the models are wrong in the same cells. I do not double (a), because section 5 (D59) defines it against the other cells; section 11 says it openly. FLOOR (opponent): ACCEPTED, because evenly see-through bands are now cut instead of raising tau_total, which eases a run. With two or four such bands and .35 to .49 of the truth left, a run was allowed in 1.00 of worlds, with the floor in .00. With one such band (.65 to .69 left) the run stays allowed; that is the easing that remains.

**8. YES, the formula goes into section 5: per photo .10 x z(.5/(1 - f)). f = share of truth cells for which the strict filter picks any other point, however near, or none. No lower limit for a change. Emptied cells keep their distance and count; if distances are lost, the code stops.** (neutral)

As coded. In four made-up doorways no cell became nearer after the strict filter, as the second judge says. No objection.

**9. YES. After the cut a photo counts only if the bands left hold truth in 10% of its 1,728 cells: scored, ruler and motorway photos. n is counted after that. The 50 mm test of Wanderland is asked once, over the full range, after the see-through rule and before any cut.** (both ways)

The ruler must describe photos that could be scored. Rebuilt with the real rule(): n = 26 and allowed as coded, n = 19 and no run now. Mostly harder; it can help where thin photos are the worst ones.

**10. YES. If on trucks no band under 40 m is left, there is no run.** (harder)

Then no second laser checks any of the truth. Rebuilt with the real rule(): the run is now stopped for this reason alone.

**11. CONFIRMED: n at least 20 before and after the cut; places redrawn together; averages with places equal, taken again in every redraw; 2,000 redraws, seed 0, places in order of name, no other seed; no rounding, exactly at the limit passes; a bound that cannot be read counts as not passed.** (neutral)

As coded, now written down. No objection.

**12. If a motorway bound cannot be read, only the motorway rows fall away and nothing else changes. This holds only when the verdict is RUN ALLOWED; otherwise all slots stay empty. n of the motorway places is printed. A motorway bound above .025 stops nothing, but the text says so beside the rows.** (easier)

A row that is only reported may not stop the test. A small easing for this reason alone; no mark uses the motorway.

**13. YES to both: missing scenes are named with the reason in a commit before tau, and the slots hold the SHA-256 of the tau file, which x6_score.py checks. CHANGED: (1) cuts, masks and full-range truth of ALL photos are made before tau with one version of x6_truth.py; afterwards only bands are taken out of the stored files. (2) No tau if more than 1 of the 26 places of a set loses all its scenes, or more than 5% of its counted scenes are missing (over 6 of 125, over 2 of 40). Motorway scenes are listed and stop nothing. (3) A closed list of data faults also counts as a reason. (4) The tau file has one fixed name and is committed whatever it says; the hashes of all cell and truth files are committed before tau.** (harder)

Opponent, version lock: ACCEPTED, because otherwise scored files are first read after tau and a repair would lock the test. His way back after tau (make all again, compare bit for bit) is REJECTED as not needed: after tau x6_truth.py is not changed; if it must be, the owner is asked. That is stricter and simpler. Opponent, places as unit: ACCEPTED; 17 of the 26 truck places have one scene, so six missing scenes could remove six places. Opponent, data faults: ACCEPTED as a closed list, for scored scenes too; an easing only against the second judge's text, and it counts towards the limit. Opponent, 'once': ACCEPTED. No listed Wanderland scene is of the second kind (v2), by the lead's file wanderland_photo_facts.md.

## Text for the protocol
This replaces the texts of both judges completely. Nothing needs to be merged.

**SECTION 4**

*Bullet "Trucks", add at the end:* "The detector also finds people and vehicles in truck photos. There it serves only the fit of section 5 (b); truth cells on vehicles stay."

*Bullet "Pixels", replace the last two sentences by:* "A photo needs truth in 10% of its 1,728 cells, over the full range and again over the bands left after section 5. This holds for scored, ruler and motorway photos. Wanderland scenes with points over 50 mm apart (median) are dropped. This is asked once, over the full range, after the see-through rule and before any band is cut."

*New bullet after "Pixels":* "**See-through:** the strict filter of section 5 (a) is run on every photo: scored, ruler and motorway. If it changes or empties half or more of a photo's truth cells, the photo has no truth. If it does so in one distance band, the photo has no truth in that band. This is done once, over the full range, before the 10% rule and before any band is cut. It uses the laser only. The photos, bands and places lost this way are printed for each set, scored and ruler apart. The claim does not cover places seen mostly through plants or fences, and the paper gives their number."

**SECTION 5, replace the whole section by:**

"## 5. Ruler error
A wrong ruler moves all models together and looks like a shared mistake. We measure it without depth models on scenes that are never scored; their places are often scored ones. Only part (a), which needs nothing but the laser, is also read from the scored photos. There it can only raise τ.
- **Trucks:** all 125 unpicked non-motorway scenes, 26 places.
- **Wanderland:** the 40 scenes in `groups/wanderland_ruler40.json`, 26 capture groups.

Per scene (median over cells, mean over photos), take the change of ln depth when
- (a) a stricter see-through filter is used. f is the share of a photo's truth cells for which this filter picks any other point, however near, or none. Counted is .10 · z(.5/(1 − f)), with z the point of the bell curve: how far these cells could pull the median away from the other cells, if all of them lay on the same side and the other cells scatter by 10%. 3% gives .004, 13% gives .019. Cells are counted at their distance before this filter, so an emptied cell stays in its band. The see-through rule of section 4 keeps f under one half, so there is always a limit. No cap is used, and no photo is left out here that would be scored;
- (b) the cloud is shifted, turned and timed to fit photo edges best. Edges on or beside people and vehicles are left out of the fit in both sets, because these may have moved between laser and photo;
- (c) trucks only: roof lasers replace the side laser, up to 40 m. They are rated 35 m on dark surfaces. Over the whole range this is read in two ways: from the roof cells up to 40 m only, and with every truth cell from 40 to 80 m added at the photo's 20 to 40 m value. τ is computed with each, and the larger one counts. A photo with 20 or more truth cells beyond 40 m but no 20 to 40 m value has no (c) in the second reading. The band 40 to 80 m alone takes the 20 to 40 m value, also when the band 20 to 40 m is cut. The paper says that no second laser checks the truth there.

**Cells and masks:** a photo's median, over the whole range or in a band, needs at least 20 cells; for (a) they are counted before the strict filter. Ruler photos get the same masks as scored photos; without masks nothing is measured.

**Value:** per part, average the squares inside a place (or group), then over places, all equal. Add the parts, take the root. For τ_place, first subtract the average over places of (b) and of (c). Nothing is subtracted from (a). Its cells can pull the median down at one place, because their truth is too far, and up at another, where a model looks through as well. So (a) itself is the widest spread it can cause, measured against the cells that both filters trust. All averages are taken again in every redraw.

**τ** is the larger of two upper 95% bounds; n is the smallest number of places (groups) behind any part.
1. value²/q · n/(n−1); q is the 5% point of the value in 2,000 redraws of whole places, with seed 0 of numpy's `default_rng` and the places in order of name. No other seed is tried. All places with a value for at least one part, in the band or range in question, are redrawn together; each part uses the places that have it.
2. value · √(n/k); k is the 5% point of chi-square with n (τ_total) or n−1 (τ_place) degrees of freedom. For n=26: 1.30 and 1.33.

The limits .03 and .025 are compared with unrounded numbers; exactly at the limit passes. A bound that cannot be read (no data, no limit, or a value of exactly 0) counts as not passed.

**Bands:** on foot .5, 1, 2, 4, 8, 16, 30 m; trucks 2, 5, 10, 20, 40, 80 m; the lower edge belongs to the band. Bands with τ_place above .03, with a bound that cannot be read, or with n under 10 are cut once, before registration: SLOT. Then τ is computed on the rest, from photos that still have truth in 10% of their cells. If any band is cut, the claim and the abstract name the distances that are left.

**(a) at the scored places:** the mean square of (a) is also computed over the scored photos and the bands left, scenes averaged first and places equal. If it is larger than at the ruler places, the difference is added to τ_total² and to τ_place². It is never subtracted, never fills a gap in n and never decides which band is cut. The motorway rows do the same with the scored motorway photos.

- **τ_total:** SLOT (Wanderland), SLOT (trucks).
- **τ_place:** SLOT, SLOT.

**No run** if, in either set,
- n is under 20 over the whole range, or again over the bands left;
- no band is left, or on trucks none under 40 m, because then no second laser checks the truth;
- the bands left hold less than half of the truth cells of the scored photos (share per photo, scenes averaged first, places equal);
- τ_total is above .025, or a bound cannot be read;
- too many scenes are missing (next paragraph).

Motorway scenes, scored places or other data may not fill a gap.

**Missing scenes.** A listed scene may be missing only for one of these reasons: a file cannot be read, also after it was fetched again once; the poses do not cover the laser sweep or have a hole over 50 ms; there is not exactly one key frame; the 65° cut leaves the photo; the photo's shape differs from the maker's table; the maker's tables hold no pose or lens for the photo. These limits are not changed. A crash of our own code is repaired and is no reason. The scenes are listed with file and message in `groups/ruler_missing.csv`, which is committed before τ is computed, even if it is empty. No scene is named afterwards. Photos of a named scene that can be measured still count. If more than 1 of the 26 places of a set loses all its scenes, or more than 5% of its counted scenes are missing (over 6 of 125, over 2 of 40), no τ is computed. Missing motorway scenes are listed and stop nothing. Scored scenes may be missing for the same reasons only.

**Printed beside, in no bound:** the 40 motorway places, with their measured value and their upper bounds τ_total and τ_place, by the same formulas, over the bands left; each part, area and band; (c) beyond 40 m with its share of cells; the three largest places; places without a value, with their speed; photos, bands and places lost to the see-through rule and to the 10% rule after the cut, by area; (a) over the scored places.

**Dry run,** on four scenes that are in no list: the three in `groups/truck_dropped.txt` and the one Wanderland scene marked as seen; nine photos in all. It prints only crashes, time, memory, sizes, file counts, and yes or no for:
- at least 10% of cells have truth;
- each part has 20 cells;
- before any fit, the laser's outlines lie on photo edges at least 1.1 times better at the given place than when the cloud is moved by 30 cm (left, right, up, down) or turned by 4° (both ways about each axis);
- trucks: the median change in (c) is under .10;
- Wanderland: the photo is upright within 20°.

The laser is drawn on these photos. Two readers, who do not see each other's answer, write right or wrong for each photo before any value is opened. No change, no share of changed cells, no fit value and no τ is printed or kept. If a check says no or a reader says wrong, the values of that photo may be opened to find the fault, and this is written down. If a reader says wrong and no fault is found, nothing is measured and the owner is asked. If only a check says no and no fault is found, this is written down and nothing is changed. After the dry run only a crash or a wrong assumption about files or geometry may be repaired, with a made-up test and a new review. No limit, filter width, band edge or rule may change. The four scenes never enter τ, a score or the paper's evidence.

**Order**
1. This text, the reviewed code, the scene lists, the name of the seen Wanderland scene, and the detector with version, threshold and classes are committed. Which Wanderland photo carries the marks is settled before this step.
2. The dry run.
3. Masks, cuts and full-range truth are made for ALL photos: scored, ruler, motorway, wide originals and straightened, with one version of `code/x6_truth.py`. No depth model runs. Only the code opens the scored files; nobody looks at a photo or a value. Only counts, names of lost photos and error messages are printed. A crash may be repaired, with a made-up test and a review; then all of this is made again.
4. The cells of (a), (b) and (c) are made for the ruler photos. Nobody opens them. The list of missing scenes and the SHA-256 of every mask, truth and cell file are committed.
5. τ is computed once. The output file has one fixed name and is committed whatever it says. The .025 rule is applied to τ_total after the bands are cut and after (a) of the scored places is added. There is no second round of cutting, and part (a) is not switched back.
6. The cut bands are taken out of the stored truth files, the 10% rule is asked again, and places, groups and map cells are counted again (section 3). `code/x6_truth.py` is not changed after τ. If it must be, there is no run before the owner has been asked.

**Hand-over.** The slots hold τ, the cut bands and the SHA-256 of the output file of `code/x6_tau.py`. `code/x6_score.py` stops if hash, verdict, any τ, the cut bands or the detector differ from that file, or if the scored photos were made with other cut bands or another version of `code/x6_truth.py` than the ruler photos."

**SECTION 8, row "No run", replace the right-hand cell by:** "the reason, one or more: a ruler bound above .025 or not readable; the ruler checked at fewer than 20 places; no distance band left, or on trucks none under 40 m; the distances left hold less than half of the truth; too many ruler scenes missing; a set under its minimum of units. Nothing about what the test would have shown"

*(The same reasons go into `reports/PAPER_ENDINGS.md`, slot WHY. Ending E, 5.2, gets one more sentence: "Its see-through part was also read from the laser of the places to be scored, without any model.")*

**SECTION 9, replace "Motorway rows use the motorway ruler value, printed apart." by:** "Motorway rows use the upper bounds τ_total and τ_place of the 40 motorway places (section 5), with the measured value and the number of places beside them. If a bound cannot be read, the motorway rows are not printed and the text says so; this never stops the run. A motorway bound above .025 stops nothing either, but the text says so beside the rows."

**SECTION 11, new lines after "Changes by the ruler judge":**

"- **Open words of section 5, settled before any ruler number existed.** *Harder:* nothing is subtracted from (a) for τ_place; (a) of the scored places can raise τ; scored photos must pass the see-through rule; the larger of two readings of (c) counts; ruler photos must keep truth in 10% of their cells after the cut; no run on 40 to 80 m alone or on less than half of the truth cells; masks are required; missing scenes are named before τ, with a limit. *Easier:* a photo with half of its cells changed has no truth, in the ruler and in the score, and no longer cuts every band it touches (a median has no limit there); edges on people and vehicles do not enter the fit of (b) (it would measure the car); an unreadable motorway bound does not stop the run; a distance band that is evenly see-through is cut instead of raising τ_total, because it also leaves the scored photos.
- **What this costs.** In made-up truck worlds with a true sharing of .5 and 10% changed cells at every place, M1 holds in .38 instead of .68 of worlds; with 3% changed cells it is .67 and .68. How many cells change on real photos was not known when this was written.
- **One line has a sharp edge.** One ruler photo with 45 to 49% changed cells at a place with one scene can still stop the run; with 52% it is dropped and does not. The same line holds for scored photos.
- **What (a) does not cover.** It is measured against the cells both filters trust. Against the right truth in every cell, a photo's error can move by up to 2·(a), if the models are wrong in the same cells. If that happened in every photo, the real error would lie above τ_total in about half of the made-up runs at 3% changed cells and in all of them at 10%. Counted against the trusted cells, it lay above τ_total in 0 to 7% of allowed runs with 1 to 10% see-through photos or places of each of three kinds; without (a) of the scored places it would be 9 to 72%. What the strict filter misses is seen by no part. A vehicle at 25 m/s moves .3 m in 12.6 ms; this error in its own cells is in no part."

## Changes of the code
This list replaces those of both judges. "Tried" = I ran the lines in memory on a copy (`/private/tmp/claude-501/s/926784174036/scratchpad/final_s5/fin.py`, hand cases in `/private/tmp/claude-501/s/926784174036/scratchpad/final_s5/hand.py`). No repo file was changed. All three scripts need one new review.

## code/x6_truth.py
1. **See-through rule (tried, `/private/tmp/claude-501/s/926784174036/scratchpad/final_s5/unclear.py`).** New function:
```
def unclear(d, s, edges):
    """Section 4, see-through. d = truth over the full range, s = the same grid after the strict filter. Returns the cells that lose their truth and the names of what is lost."""
    true = np.isfinite(d); ch = true & ~(s == d); half = lambda m: bool(m.any() and 2*(ch & m).sum() >= m.sum())
    if half(true):
        return true, ['photo']
    B = [(f'{a:g}-{b:g}', true & (d >= a) & (d < b)) for a, b in zip(edges, edges[1:])]; L = [(k, m) for k, m in B if half(m)]
    return np.any([m for _, m in L], 0) if L else np.zeros(d.shape, bool), [k for k, _ in L]
```
   No minimum of 20 cells here. In `cells`, `far = z > hi` becomes `far = z >= hi`, so the upper edge belongs to no band.
2. **`make_truth`, order for every photo:** grid over the full range; strict grid as in `parts`; `unclear`; drop the cells; spacing on what is left; 50 mm test per scene; 10% test. The option `cut=` is REMOVED from `make_truth` and `cells`; bands are taken out in x6_tau.py only.
   - The npz gets a field `seen` (1 = the strict filter picks another point or none).
   - Each line of truth.jsonl gets `see_through` (lost bands, or `photo`), `code` (SHA-256 of x6_truth.py), `mask_sha256` and `detector`.
3. **`parts`:** apply the same `unclear`. In (a) the distance of dropped cells becomes nan. In (b) and (c) change and distance become nan where the distance lies in a lost band. A lost 20 to 40 m band then lends nothing.
4. **Fit mask:** `fit` reads `<photo id>.fit.png` (0 = leave out), which also holds people and vehicles. It is required for trucks. For Wanderland the truth mask already holds them. Truth, (a), (b) and (c) keep the ordinary mask.
5. **Named messages** for the data faults in section 5: poses do not cover the sweep or have a hole; not exactly one key frame; the cut leaves the photo; shape differs; no pose or lens entry (today a bare KeyError). Raise one class `DataFault(photo, file, message)`. Everything else stays a crash.
6. **Wide originals** (D69) and straightened photos go through the same `truth` step before tau.
7. **New command `dry`:** takes only scenes in `groups/truck_dropped.txt` or `groups/wanderland_seen.txt` (new file, the lead writes the name). It refuses every scene in `ruler_places.csv` or a scored list. It prints only what the dry-run paragraph allows, saves nine drawings and keeps no values.
   - Edge check: outline points and directions from `edge_points`; photo smoothed with sigma 2 x width/800; score = mean over points of |gradient along the outline direction| / (gradient size + its 90% point). Yes if the score at the given place is over 1.1 times the largest of ten moved ones: ±30 cm right and down, ±4 degrees about x, y, z.
   - Under 50 outline points it prints "cannot be asked".
   - Tried form: function `score` in `/private/tmp/claude-501/s/926784174036/scratchpad/final_s5/edge_street.py`.
8. **`ruler`** refuses to run (already decided). Remove `verdict`, `values`, `tau` and `make_ruler` together with their self tests.
9. **Self tests:** 49 / 50 / 51 of 100 cells moved, and emptied (0, all, all lost); 20 of 40 at 5 to 10 m with 3 of 100 at 10 to 20 m (band lost); 90 of 100 and 3 of 40 (photo lost); 2 of 3 cells (band lost); a scored and a ruler copy of one photo give the same truth; no cell of the strict grid is nearer than in the normal grid; a street with two moving cars: (b) near 0 with the fit mask; edge check yes for a right and no for a mirrored cloud; `dry` refuses a listed scene; each data fault gives its message.

## code/x6_tau.py
1. **tau_place (tried).** `def tau(A, place):` becomes `def tau(A, place, size=True):` (size: the first column is part (a), nothing is subtracted from it). Replace `V = np.stack([q.sum(1), (q-m*m).sum(1)]);` by
```
s = q-m*m; s[:, 0] = q[:, 0] if size else s[:, 0]; V = np.stack([q.sum(1), s.sum(1)]);
```
   In `with_old_a` the call becomes `tau(..., pl, False)`.
2. **10% again, (a) of the scored photos, floor (tried).** New functions before `rule`:
```
def enough(P, bands):
    """Photos with truth in 10% of their cells over these bands (section 4)."""
    return [p for p in P if inside(p['parts']['a'][1], bands).sum() >= .1*p['parts']['a'].shape[1]]


def scored(T, kind, use, bands):
    """The scored photos over these bands, from the laser alone: the mean square of (a), scenes averaged first and places equal; the places; the share of their truth cells that lies in these bands."""
    L = {}
    for p in T:
        if p['set'] == kind and p['use'] == use and p['ok']:
            x, d = p['a']; i = inside(d, bands); L.setdefault(p['place'], {}).setdefault(p['scene'], []).append([pull(x[i]) if i.sum() >= .1*len(d) else np.nan, i.sum()/np.isfinite(d).sum()])
    G = [np.array([avg(np.array(v)) for v in s.values()]) for s in L.values()]; q = avg(np.array([avg(np.c_[g[:, 0]**2, g[:, 1]]) for g in G]).reshape(-1, 2)) if G else np.full(2, np.nan)
    return dict(a=num(np.sqrt(q[0])), places=sum(bool((~np.isnan(g[:, 0])).any()) for g in G), share_of_truth_cells=num(q[1]))


def lift(t, s):
    """If (a) is larger over the scored places than over the ruler places, both tau grow by the difference of the squares."""
    d = max(0., s['a']**2-t['parts']['a']['value']**2) if s['a'] is not None and t['parts']['a']['value'] is not None else np.nan
    return {k: None if t[k] is None or not np.isfinite(d) else float(np.sqrt(t[k]**2+d)) for k in ('tau_total', 'tau_place')}
```
   In `rule(P, W, kind, T)`, T = the scored photos:
   - `rest, Q = look(enough(inb, keep), w, keep, kind) if keep else (None, Q0); own = scored(T, kind, 'bound', keep) if keep else None; up = lift(rest, own) if keep else dict(tau_total=None, tau_place=None)`
   - Add to `why`, inside the branch with bands left:
```
['only 40 to 80 m is left, no second laser checks the truth there']*(kind == 'trucks' and min(keep)[0] >= ROOF)
['the bands left hold less than half of the truth cells of the scored photos']*(not (own['share_of_truth_cells'] or 0) >= .5)
```
   - The .025 test, the test "cannot be read" and the output use `up`, not `rest`. Output: `o = dict(**up, scored_photos=own, n=..., ...)`.
   - `motorway_after_cut=look(enough(beside, use), w, use, kind)[0]`; areas after the cut also use `enough(inb, use)`. The motorway slots are lifted with `scored(T, kind, 'printed beside', use)` (this last line not tried).
3. **Reading the scored photos.** New `load_scored(table, works)`: photo table (photo, set, scene, unit, motorway) plus the stored npz and truth.jsonl. It gives photo, set, scene, place (= unit), use (`bound`, or `printed beside` for motorway), ok and `a` = stack of (`seen`, d). STOP if a listed photo has no stored truth and is not in the missing list, if its `code` or `detector` differs from the ruler cells, or if the listed places are not 105 and 75.
4. **`cells`** stores also `cover`, `see_through`, `mask_sha256`, `detector`, and see-through notes for photos with ok = false. STOP if masks are `none`.
5. **`check`:**
   - STOP if the number of distances in (a) is not `cover` x 1,728 (rounded), or if (a) of a ruler photo differs from its stored `seen`.
   - STOP if a photo with ok = true has half or more changed cells over the whole range or in a band, asked on the cells and not through `pull`.
   - STOP if any measured photo has masks = false, or if two detectors were used.
   - `pull` stays as it is, without a cap.
6. **Missing scenes** come only from `groups/ruler_missing.csv` (set, scene, file, reason, message). STOP if the file is absent, if a reason is not one of the six in section 5, if over 6 truck or 2 Wanderland counted scenes are named, or if more than 1 place of a set has no measured photo. Motorway rows are allowed and not counted. No names on the command line. The two present stops stay (named but complete; missing but not named).
7. **Once.** The output has one fixed path in the code, `experiments/X6_claim1/ruler_tau.json`. `cells` and `truth` write `groups/ruler_files.sha256`; `tau` stops if any mask, truth or cell file differs from it. That file's hash, the hash of the missing list and the detector go into the output.
8. **New command `bands <work dir> <new dir>`:** reads the stored truth and the cut bands of the tau file, takes them out, asks the 10% rule again, keeps the stored answer of the 50 mm test, and writes npz and truth.jsonl with `cut` and the old `code`. Before tau it is run once on made-up files.
9. **`slots`:** a motorway bound without a value becomes the text `cannot be read`, only when the verdict is RUN ALLOWED. With NO RUN every slot stays null.
10. **`show`:** print (a) over the scored places, the amount added, the share of truth cells left, and photos, bands and places lost to the see-through rule and to the second 10% test, by area. The list `photos_half_changed` goes out.
11. **Five present hand cases change** (found by running all of them):
   - The three calls of `tau` with one or two signed columns must pass `size=False`.
   - "new (a) fills the slot": with 20 of 120 cells tau_place is .0344, so the band is now cut. Use 13 of 100 cells: (a) = .018856, tau_total .025365 (no run), tau_place .026022 (band stays).
   - The case with +-.05 at 2 to 5 m: 16 places keep only 20 of 560 cells and now fall out. Give them at least 10%.
   - "half: no limit" becomes a STOP.
12. **New hand cases (tried unless marked):**
   - (a) = .02 at 26 places, rest 0: tau .026005 and .026679. The present code gives no tau_place here.
   - 13 places .02 and 13 places 0: value .014142 twice, tau .018388 and .018865.
   - (a) = .02 and (b) = .005 +- .01: value for place is root(.0004 + .0001).
   - One place without a limit: no bound.
   - 7 of 26 places with 50 of 1,728 cells after the cut: n = 19, no run.
   - (b) wrong by +-.05 below 40 m only: the only reason is "only 40 to 80 m is left".
   - Floor: 101 cells cut and 99 left: no run; 100 and 100: run.
   - (b) = +-.01, ruler (a) = 0, scored photos with 13 of 100 cells emptied: tau .02289 and .02308.
   - Scored photos calmer than the ruler: tau unchanged.
   - Not tried: raw cells of a cut 20 to 40 m band in the second reading of (c); motorway slot taken from before the cut; motorway bound that cannot be read; missing list with 7 truck scenes, or with 2 whole places; a wrong reason; a changed cell file.
   - Faults to put in: average of (a) subtracted again; half of (a); no lift; lift that can lower tau; no floor; 10% rule not asked again.

## code/x6_score.py
1. New slots `tau_file` and `tau_sha256`. `load` opens the file and stops unless the hash fits, `verdict` is RUN ALLOWED, and tau_total, tau_place, cut_bands, the motorway values and `detector` equal the slots.
2. The photo table carries `cut` and `code` per photo, copied from the truth.jsonl that `bands` writes. STOP if `cut` is not the slot `cut_bands` or `code` is not the version named in the tau file. The same for wide originals and straightened photos.
3. `motorway_tau_total` and `motorway_tau_place` may be the text `cannot be read`. Then the test "above 0" is skipped and the motorway row reads "not done: the motorway ruler could not be read". A motorway bound above .025 gets a remark in its row, with the number of places. An empty slot still stops.
4. The three stops of D68 go in at the same time.
5. Self test: one stop for each case.

## Other files
- `groups/ruler_missing.csv`, `groups/wanderland_seen.txt`, `groups/ruler_files.sha256`: new.
- `reports/PAPER_ENDINGS.md`: new reasons for "no run" and the one sentence named above.
- NOTES_tau.md points 1 to 11 and NOTES_truth.md section 1, points 6, 7 and 12, are settled by this.
- `DECISIONS.md`: (1) part (a) is now also read from scored photos, which changes D51 (2) for this part only; (2) the committed code opening scored files, with nobody looking, is not "reading" in the sense of D57.

## Numbers
All data are made up. tau() and rule() are the real ones of x6_tau.py, patched in memory. Shares of worlds.

## My own runs

**A. tau_place against the real spread at the 75 scored places** (60 worlds per row, trucks). "Pull" is measured against the cells both filters trust. Order: as coded / second judge / nothing subtracted.

| Changed cells | Pull | tau_place, median | Too small |
|---|---|---|---|
| 3% | +(a) or -(a) | .0098 / .0103 / .0112 | .10 / .05 / .02 |
| 10% | +(a) or -(a) | .0093 / .0136 / .0208 | 1.00 / .98 / .00 |
| 10% | -(a) or 0 | .0094 / .0138 / .0210 | .55 / .00 / .00 |
| 2 to 18% | +(a) or -(a) | .0134 / .0173 / .0230 | 1.00 / .62 / .00 |
| half 3%, half 14% | +(a) or -(a) | .0145 / .0166 / .0218 | .91 / .31 / .03 |
| 1 place in 12 at 25% | +(a) or -(a) | .0179 / .0190 / .0193 | .41 / .36 / .36 |

- With (a) of the scored places added, "too small" is .00 in all ten rows I ran, also in the last one.
- Against the right truth, with 2 x (a) at half of the places and 10% changed cells: 1.00 / .93 / .00.

**B. Price in M1,** true sharing .5, line spread .10, in allowed runs:

| Changed cells, pull +(a) or -(a) | With the right spread | Second judge | Final |
|---|---|---|---|
| 3% | .73 | .68 | .67 |
| 10% | .60 | .68 | .38 |
| 2 to 18% | .52 | .59 | .27 |
| half 3%, half 14% | .51 | .54 | .24 |
| 1 place in 12 at 25% | .50 | .41 | .36 |

**C. All rules together, see-through photos or places** (60 worlds per row; three kinds, each with the share named; (b) and (c) .005). Each cell: second judge / final.

| Share of each kind | Run allowed, photos | Real error above tau_total, photos | Run allowed, places | Real error above tau_total, places |
|---|---|---|---|---|
| 0% | 1.00 / 1.00 | .00 / .00 | 1.00 / 1.00 | .00 / .00 |
| 1% | .95 / .93 | .11 / .02 | .93 / .92 | .09 / .00 |
| 2% | 1.00 / 1.00 | .20 / .07 | .87 / .87 | .21 / .00 |
| 5% | .92 / .88 | .29 / .00 | .72 / .60 | .47 / .03 |
| 10% | .75 / .58 | .40 / .03 | .53 / .45 | .72 / .04 |

- The opponent's own table, with 200 worlds per row, says the same: at most .03 after the repair.
- If the models were wrong on every see-through cell in every photo (2 x (a) against the right truth), the real error lies above tau_total in .42 (B part of these worlds, all 3%) to .68 (this table, 0% row) of allowed runs at 3% changed cells, and in 1.00 at 10%.

**D. Bands and floor** (40 worlds per row). Run allowed: second judge / nothing subtracted / final with the floor.

| Changed cells | Run allowed | Share of truth cells left |
|---|---|---|
| all 3%, or all 10% | 1.00 / 1.00 / 1.00 | 1.00 |
| all 14% | .00 / .00 / .00 | 1.00 / .44 / .44 |
| 5 to 10 m at 30%, rest 3% | 1.00 / 1.00 / 1.00 | .69 |
| 10 to 20 m at 30%, rest 3% | 1.00 / 1.00 / 1.00 | .65 |
| 5 to 10 and 20 to 40 m at 25%, rest 6% | 1.00 / 1.00 / .00 | .49 |
| 5 to 10 and 10 to 20 m at 25%, rest 6% | 1.00 / 1.00 / .00 | .35 |
| four bands at 28%, one at 3% | 1.00 / 1.00 / .00 | .35 |

**E. Fit of (b) with two moving cars** (7 made-up streets, right laser, cars move .25 to .48 m, true shift of the photo's median 0):
- cars in the fit: +.002, -.003, +.004, **-.144**, -.002, -.007, +.003; root mean square .054
- cars left out: at most .007 in size; root mean square .004

**F. Dry-run checks**
- Old checks, run again: all 10 wrong clouds passed both. The largest (b) was .095, with a true size error of -.456.
- New edge check, 6 rooms: right clouds yes 6 of 6; wrong clouds no 27 of 30; 5 cm off: no 4 of 6.
- New edge check, 6 truck streets, 30 cm: right clouds yes 5 of 6; wrong clouds (40 cm, 1 m aside, 1 m nearer, 5 degrees, mirrored, 100 ms late) no 35 of 36; 5 cm off: no 1 of 6. With 1 m instead of 30 cm, 11 of these 36 wrong clouds pass, so 30 cm stays.

**G. Hand cases:** all pass; the values stand in the code list. 5 asserts of the present self test change.

**H. See-through function:** 49 of 100 changed cells keep the truth, 50 and 51 lose it, moved or emptied alike. In doorways with points 10 / 30 / 50 / 80 mm apart the strict filter changed .011 / .034 / .201 / .321 of the cells, none of them nearer.

**I. Facts from committed or public tables:**
- 17 of 26 truck places and 17 of 26 Wanderland groups have one ruler scene.
- Speed of the three dropped truck scenes: 2.1, 9.1 and 16.0 m/s.
- All 40 Wanderland ruler scenes and all scored ones are of the first kind (v1), by `wanderland_photo_facts.md`.

## Taken over, not run again
- First judge: tables on points 1, 2 and 3.
- Second judge: point 9 (at about 250 true cells per photo a run falls from .94 to .01), seeds (3 to 4% between seeds), 50 mm test (57 to 53 mm).
- Opponent: one photo at 45 to 49% against 52%.

## Not checked
- **Nothing real was opened:** no photo, laser or depth file, no cluster, no ruler error. How many cells the strict filter changes on real photos is unknown. That number decides what point 7 costs.
- **M2, M3 and the chance of a full pass** were not simulated again. The odds in section 11 speak of a given tau; with the new tau_place they can only be equal or lower.
- **On foot:** my worlds are trucks only. The rules are the same.
- **Few worlds:** 40 to 60 per row, so shares are good to about .06. The opponent's 200 worlds per row agree on the main point.
- **The floor of one half** is a choice with a reason (the photo's error should not come from the smaller part of the photo), not a measured limit.
- **The edge check** was tried in 6 rooms and 6 streets with sharp edges. Real photos are softer. That is why the drawing and two readers decide, not the check.
- **The detector on truck photos** is not chosen. I tested with perfect masks of the cars.
- **The name of the seen Wanderland scene:** not found. My search for it in the repo was refused by the automatic permission check, and I did not try another way. The lead must commit the name and check that it is in no list.
- **Which Wanderland photo carries the marks** (D70, D73) is still open in another ruling. It must be settled before step 3 of the order, because one code version makes all photos.
- **Code:** tau, the 10% rule, the roof rule, the scored photos, the floor and the see-through function were tried in memory. Reading of the scored photos, the lift of the motorway bounds, the missing list, the hash checks, `bands`, `dry`, the fit mask file and all changes in x6_score.py are described, not written. The full self tests were not run with the changes.
- **Time and memory** of making the strict filter on all scored photos: not known.
- **Two of my runs took over a minute** (61 s and 79 s of computing), one process each.
- **My scripts** (temporary folder; nobody else has checked them): /private/tmp/claude-501/s/926784174036/scratchpad/final_s5/fin.py (patched code), /private/tmp/claude-501/s/926784174036/scratchpad/final_s5/hand.py (hand cases), /private/tmp/claude-501/s/926784174036/scratchpad/final_s5/oldtests.py (which present cases change), /private/tmp/claude-501/s/926784174036/scratchpad/final_s5/spread.py and /private/tmp/claude-501/s/926784174036/scratchpad/final_s5/lift.py (tables A and B), /private/tmp/claude-501/s/926784174036/scratchpad/final_s5/worlds.py (tables C and D), /private/tmp/claude-501/s/926784174036/scratchpad/final_s5/cars.py (E), /private/tmp/claude-501/s/926784174036/scratchpad/final_s5/edge_street.py (F), /private/tmp/claude-501/s/926784174036/scratchpad/final_s5/unclear.py (H).
- I changed no repo file and no git state.
