# Check of the paper draft: methods, data and protocol

2026-12-23, checker agent. Checked: `reports/PAPER_DRAFT.md` (16:10 EST), sections 3, 4, S6 and S7, against `experiments/X6_claim1/PROTOCOL.md` (19:15 EST, called "the plan"), the code, and `DECISIONS.md` up to D102. Draft, endings and plan were not edited. No depth model ran. "Line" means line of the draft.

**Result: 84 claims checked. 7 are wrong, 7 say more than the record shows, 2 have no record, the rest are right.** No printed number in these sections is wrong. The faults are in the descriptions. The draft is older than D97, D99 and D102, so their content is missing.

## 1. Wrong
1. **Line 121:** "τ_place, after the average of each effect over places is removed". The plan subtracts the average only for the edge fit (b) and the second laser (c). Nothing is subtracted for the see-through part (a). *Source: plan section 5, "Value"; `x6_tau.py`, `tau()`.* Fix: "after the averages of the edge fit and of the second laser are removed; nothing is removed from the see-through part".
2. **Line 119:** "see how far the depth moves: a stricter filter ...". For the see-through part no movement is measured. The share f of truth cells that the stricter filter changes is turned into a limit, .10 · z(.5/(1 − f)). It assumes that the other cells scatter by 10%. *Source: plan section 5 (a); `x6_tau.py`, `pull()`.* The formula belongs in S7.
3. **Lines 75 to 77:** e is the median "for every pixel with measured depth". That holds for the older sets. In the main test it is the median over a grid of 48 × 36 cells, one laser point (the nearest) per cell. A photo needs truth in 10% of its 1,728 cells. *Source: plan section 4.* Also say that depth is measured along the camera axis, not along the ray.
4. **Lines 83 and 449:** every photo of NYUv2, iBims-1 and DDAD counts as its own place "in a few comparisons". For iBims-1 this is so everywhere, also in Tables 4 and 5 (100 photos, 100 places). *Source: `c1_score.py`, `site()`; `CLAIM2_RULING.md` line 238.*
5. **Line 81:** a place is "a room, a drive or a scene", otherwise a block of time. Outside the comparisons of S7, NYUv2 uses blocks of 8 photo numbers and DDAD blocks of 80 frame numbers. These stand in for rooms and drives and were never checked against the real lists. On trucks a place is a spot over 1 km from the others, not a drive (see 2.1). *Source: as in point 4.*
6. **Line 150:** "The test runs once." After a wrong or empty depth map the owner may take the photo out; then all predictions are made again, unopened. *Source: plan section 7, D99.* Fix: "It is scored once."
7. **Line 444:** the Wanderland scene that we had opened "left the list". It was never on it; the list was made without it. The other counts there are right. *Source: `groups/wanderland_groups60.json`, `evidence/wander_fetch.py`.*

## 2. Says more than the record shows
1. **Line 132, truck places.** The 75 places come from only **28 recordings**, up to 8 places from one. Only 4 of the 55 map cells hold more than one recording. So the interval treats places of one drive as separate, although they share weather, light and calibration. The plan does not mention this, and 28 is below its own minimum of 30 units. (My count from the scene names in `groups/truck_scored.json`. Neighbouring numbers of one name lie 1.2 km apart in the median, different names 70 km.) At least the paper must say it. A reported-only row "whole recordings drawn" would change the plan, so the lead must decide before registration.
2. **Lines 119 to 121 and 289, what the ruler cannot see.** The draft says that the bounds miss "an error that is common to all filters, fits and lasers". The plan is plainer. On foot nothing can show a wrong scale of the scan. On trucks, all lasers 2% too long gave a bound of .012 against a true error of .020. Size is what the paper measures, so this belongs in 3.4. *Source: plan sections 5 and 11.*
3. **Line 152, the odds.** The numbers come from an older rule (105 groups, no levelling). `BLOCKERS.md` says they must be computed again. I ran the present `x6_odds.py` with 60 runs per set. At .02: both pass .19, at least one passes .70, refuted .53. At .025: .11, .61, .53. **So the rounded words still hold.** Two things are missing. "Refuted in about half" is a count of four road sets: KITTI and RELLIS-3D refute in every run, DDAD and FIORD in none. And the odds count only runs that the ruler rule allows.
4. **Line 152, "What we knew before"** gives only the unknown camera. With the true camera the conditions hold on three sets (iBims-1, ZEDD, RELLIS-3D), and four would refute (NYUv2, KITTI, DDAD, DIODE). *Source: `paper_numbers.out.txt`, part 1.*
5. **Line 97, image encoders.** .44 against .47 is for the unknown camera. With the true camera it turns: .47 for the same encoder family (27 pairs), .43 for others (31 pairs). The first review listed both, the draft kept one. There is no interval. *Source: `paper_numbers.out.txt`, part 3.*
6. **Line 157 and Table 1.** The 20 blocks of RELLIS-3D come from 5 drives on one campus. Our own note says they are "not independent places" and that the interval "will be too narrow". The draft names the campus, not the drives or the narrow interval. *Source: `experiments/R2/PANEL.md`.*
7. **Line 140, "None of the model papers that we could read names either set".** For Wanderland this rests on one reader's search that was not repeated. MetricAnything gives citations, not a table. TruckScenes (arXiv 2407) was public before all four model papers, so its date protects nothing. *Source: `DATASET_CANDIDATES.md` lines 102 to 122; `train_overlap.md`.*

## 3. No record found
1. **Line 140:** "some training lists we read only through summaries". No file says which lists.
2. **Line 140:** A2D2 comes "from the same region of Germany". The plan and a judge's note say so, but `DATASET_CANDIDATES.md` line 1433 says "as far as I recall; not checked". A2D2 is missing from the references. The camera part has a source: five of its six cameras are the model that TruckScenes uses (`OPEN_POINTS.md`).

## 4. Missing, although the plan or a decision asks for it
1. **Dry run (D102).** Two readers, apart, found the laser in the wrong place on 7 of 9 photos. No cause is proven, and the test is halted. Section 3.4 cannot be frozen before this is settled. Text for S6: "Before anything was measured, the laser was drawn on nine photos of four scenes that are never scored. Two readers, who did not see each other's answers, found it in the wrong place on seven. {{CAUSE}} {{REPAIR}} {{SECOND_DRY_RUN}}"
2. **Model settings (D97).** Text for 3.2: "Not all settings are the makers' defaults. UniDepthV2 and UniK3D run at their highest resolution level, the other three in full precision and without their own masks. On 32 exposed photos at 380 pixels width the defaults gave nearer depths, UniK3D by .086 and UniDepthV2 by .035 in ln depth; at 1516 pixels nothing changed. [E]" This matters: 29 of the 104 groups on foot have only photos of 380 pixels.
3. **Places seen mostly through plants or fences.** Section 4 of the plan says that the claim does not cover them and that "the paper gives their number". Neither draft nor endings has a slot for it.
4. **Other reasons not to run.** Lines 121 and 150 name two: the .025 limit and too few units. The plan has more: a bound that cannot be read, under 20 ruler places, no usable distance, less than half of the truth left, too many ruler scenes missing, over 5% of a set's units lost through missing files. A wrong or empty depth map halts the run. One sentence and a list in S7 are enough.
5. **How places and photos were chosen.**
   - *Trucks:* from public tables, before any photo. 252 more places are motorway and are only reported apart.
   - *Wanderland:* first release only; a gap over 10 minutes starts a new spot; one scene per spot by a hash of its name.
   - *Its three photos* lie close together, a median of 33 seconds from first to last.
6. **How the photos are cut.** "Centre cut" and "cut from the raw fisheye files" sound like a crop of a bent picture. The cut is straightened with the makers' lens values. On trucks it is centred on the lens axis, 30 pixels left of and 49 below the middle of the photo. *Source: `x6_truth.py`, `cut()`; `DATASET_CANDIDATES.md` line 104.*
7. **How laser and photo are joined.** Truck points are moved to the photo's time by their own time stamps. That this time is the photo's middle row is assumed, "not documented" (`x6_truth.py`, `MIDROW_US`). On foot the truth is one merged scan with the makers' camera positions. After D102 a reviewer will ask.
8. **Slots.**
   - The ruler counts 50, 31, 125 and 26 (lines 119 and 444) are typed in, but up to 2 and 6 scenes may be missing.
   - The odds at the measured bound have no slot (`RUNBOOK.md`, step 7).
   - "{{is / is not}}" for the largest Depth Pro 2 can be filled now: it is left out (D85).
9. **Licences (line 455).** The sentence covers only the average of four. MoGe-2 is in the main test, the constant and the trained network, and its weights are now CC BY-NC-SA 4.0 (D9).
10. **Photos used before (line 156).**
    - 4,325 is 4,406 less 81 photos of three locked ETH3D scenes; the text does not say so.
    - The settings of the published runs on these seven sets are not known (D97, correction).
    - MetricAnything lists not only DDAD but also Virtual KITTI, a synthetic copy of KITTI drives.
11. **For a table in the supplement:** detector and thresholds, the 10% and 50 mm rules, 2,000 redraws and the seed, model files with revisions (`reports/weights.csv`), and our repair of a padding fault in UniDepthV2 (D79; no photo size of the main test is hit).

## 5. Checked and right
- **Recomputed, 3.3:** cuts of 29, 24 and 13%; the example (c .90, cut 2.4%, .117 to .114, line b .099, 15% worse).
- **Recounted from the lists, 4.1:** 166 scenes in 104 groups; stored sizes 45, 71 and 50; 29 quarter-size groups; 75 truck places in 55 cells, smallest distance 1,000.5 m; 50 of the 75 rural.
- **Recounted, 3.4 and S6:** 50 ruler scenes in 31 groups, 30 of which also hold scored scenes; 125 in 26 places, 24 of which have a scored place within 1 km. "Five places and groups" (line 294) is right: 3 and 2.
- **Rule in 4.2:** all limits (.15, .25, 5%, 60, 30), levelling, both halves, "refuted counts first" and the third outcome agree with the plan and with the parts of `x6_score.py` that I read.
- **Exposed sets:** four hold and two refute; 4,325 photos; 338 photos in 70 units; 81 locked photos.
- **S7:** formulas of conditions 1 and 3; 71 to 502 and 300 to 2,983 places (the comment names only N167; the second pair is N168).
- **Words:** none of the forbidden words stands in the visible text of these sections.

**Not checked:** the model papers themselves, the route of A2D2, any fresh photo or laser file, and the scoring code as a whole.
