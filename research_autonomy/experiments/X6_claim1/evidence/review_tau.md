# Reviews of `code/x6_tau.py` (ruler error, section 5)
Filed by the lead 2026-12-23 14:17 EST. Made-up data only; no ruler error exists. Final reviewed version: md5 98fd2cc57d9f66f2f739fd928367501b.

# First review and comparison with the independent version

## blocking
- 1. FALSE RUN: cells of a cut band still count for part (c). If 20-40 m is cut and 40-80 m stays, reading 1 of (c) in x6_tau.py still takes the roof cells of 20-40 m. Section 5 says tau is computed 'on the rest', and NOTES_tau.md says reading 1 is 'only roof cells up to 40 m'. In the independent file extra/E2, 7 places have (c) only at 20-40 m. x6_tau.py: n = 26, tau_total .0135, trucks allowed. The independent version: n = 19, no run. My third count gives the same split. Repair in photo(): middle(at('c', near or [LENT]*bool(far))). Tried in memory: E2 becomes n = 19, no run; E1 stays no run; no run decision changes in the other 14 files; the hand cases of the self test still pass. So the self test does not see this fault and needs a case for it.
- 2. FALSE RUN between two scripts: with verdict NO RUN the slots are still filled. File 05 through the real command line: NO RUN, on foot only 19 places. Its slots still hold tau_total .0091 (Wanderland) and .0114 (TruckScenes). I put these into a made-up slots file, with the motorway slots filled by hand. The slot check of x6_score.py (md5 dd87edc7b053556364efb68cbe8f9505) let them pass. It tests only tau above 0 and tau_total up to .025, and does not know the number of ruler places. Repair: write null into the tau slots of both sets when the verdict is NO RUN; x6_score.py then stops on an empty slot. Tried in memory together with repair 1: the hand cases still pass.

## other
- ARITHMETIC: no error found in x6_tau.py. I wrote a third version with plain loops. On all 16 files, both sets, with two choices of band edges (64 cases), it gives the same bands, n and decision. Values and bound 2 agree to rounding; tau differs by at most .0010 because the redraws differ. In 120 rough made-up worlds of my own, 117 gave the same decision and the same bands. In the other 3, one band lay within .0007 of .03 and the redraw decided. The third version takes its reading choices from NOTES_tau.md, so it cannot show a wrong choice.
- EVERY DIFFERENCE to the independent version is explained. With that version switched to (a) without sign, at least 20 cells, and both readings of (c), 31 of 32 set results agree in bands and decision. The one left is E2 (blocking 1). Two small leftovers: file 05 trucks .0002, because the independent version adds far cells to a photo with only 3 roof cells; E1 .0004, same cause as blocking 1.
- Differences as first run (x6_tau.py against independent). File 08 trucks: .0279 no run against .0126 allowed, and E1 trucks: .0288 no run against .0111 allowed; x6_tau.py takes the larger of two readings of (c). File 05 trucks: n 19 against 20, and file 06 trucks: 2-5 m cut against kept; both from the 20-cell minimum. The text is open in these; x6_tau.py is the stricter one. E2: see blocking 1.
- tau_place is the one number where x6_tau.py is often lower: file 01 trucks .0101 against .0114, file 11 on foot .0016 against .0052. It subtracts the average of an (a) without sign. That follows the words of section 5, so the weakness is in the text (plan problem 5).
- LOOPHOLE, known failures: in file 06 I made one place wrong by .12: NO RUN. Then I removed its one scene, named it as a known failure and used another output name: RUN ALLOWED, .0108. With 97 of the 125 truck scenes named, it still says RUN ALLOWED (n = 20). The text says 'all 125' and knows no exception. The printout does name the scenes.
- MASKS: with no masks at all the verdict is still RUN ALLOWED; only a line 'Masks used: NO' is printed.
- MOTORWAY can stop everything: one of 80 motorway photos with 60% emptied cells makes both motorway slots null. x6_tau.py says RUN ALLOWED, but x6_score.py then stops on an empty slot, although motorway is only reported.
- EMPTIED CELLS without a distance are not noticed. File 12 falls from .0224 to .0117 (trucks) and from .0154 to .0100 (on foot), with no stop. The present x6_truth.py does write the distance, as I read it. That file is still being changed, so x6_tau.py should compare the number of distances in (a) with 'cover' in truth.jsonl.
- Read in the code, not run: the cells step trusts 'ok' in truth.jsonl. If truth was made with cut=, nothing notices.
- A band that is wrong by the same amount everywhere stays: 2-5 m off by .15 at all places gives tau_total .1965 and tau_place .0084 there, and the band is kept. Both versions do this and the text is clear. It matters for the reported split by distance; the whole-range tau does include it.
- x6_truth.py changed while I worked (now md5 d3624d91e64a6b972ce52c781250a2e2, 13:55). Its own 'ruler' draft now gives the same bands and decisions as x6_tau.py in 30 of 32 set results, including the wrong 'allowed' in E2. In the other two (files 04 and 05, trucks) it crashes with KeyError 'c', because some photos have no (c). For its author: fix this, or drop the draft.
- The whole command line works: file 06, 450 photos, 205 scenes, same numbers as the inner function.

## plan_problems
- 1. (c) over several bands. File 08: .0279 no run or .0126 allowed. SENTENCE: 'Over several bands (c) is computed twice, once from the roof cells up to 40 m alone and once with every true cell beyond 40 m added at the photo's 20 to 40 m value; the larger tau counts, and a photo with 20 or more true cells beyond 40 m but no 20 to 40 m value has no (c) in the second count.'
- 2. 20-40 m cut, 40-80 m stays. SENTENCE: 'Cells of a cut band enter no part; only the 20 to 40 m value of (c) still stands in for true cells beyond 40 m in the second count, and a place whose (c) lies only in cut bands does not count in n.' This gives no run in E1 and E2. A simpler rule, cutting 40-80 m together with 20-40 m, also stops E2, but allows E1 on 2-20 m (tau_total .0110).
- 3. Formula of (a). It stands only in the ruling. The other two formulas the independent version tried do not give the ruling's .019. SENTENCE: 'Per photo (a) is .10 times z(.5/(1 - f)), where f is the share of true cells that the strict filter changes at all or empties, and z is the quantile of the bell curve; 13% gives .019.'
- 4. Half of the cells or more changed. One photo can stop the run (E4); both versions do this. SENTENCE: 'From f = .5 on (a) has no limit; a bound that cannot be read, because a value is missing, without limit or exactly 0, counts as not passed: the band is cut, and over the remaining range there is no run.'
- 5. Average of (a) in tau_place. Made-up case: a pull of .02, up at half of the places and down at the other half. x6_tau.py gives .0053; with the true directions it is .0272. At a line spread of .10, M1 then needs c_place of at least .19 instead of .44, before any interval. SENTENCE: 'For tau_place nothing is subtracted from part (a), because it is a size without direction.' This changes the present words. In my 32 set results it never changed a run decision or a cut band. It is not always larger: file 10 on foot gives .0188 instead of .0193.
- 6. Fewest cells. SENTENCE: 'A photo has a value for a part only with at least 20 cells in the bands in question; for (a) the cells are counted before the strict filter.'
- 7. n under 20. SENTENCE: 'n must be at least 20 over the whole range and again over the bands that are left.'
- 8. The 10% rule of section 4 after the cut. Made-up case: 7 of 26 places keep only 50 of 1,728 cells per photo. x6_tau.py: n = 26, allowed. With the 10% rule asked again: n = 19, no run. SENTENCE: 'After the cut a ruler photo counts only if the bands that are left hold truth in 10% of its cells, as section 4 asks of a scored photo.' x6_tau.py then needs one more line.
- 9. Band edges. SENTENCE: 'Bands: on foot .5, 1, 2, 4, 8, 16, 30 m; trucks 2, 5, 10, 20, 40, 80 m; the lower edge belongs to the band, the upper does not.' No edge choice is stricter as such; these are the ones in both codes.
- 10. Seed. File 03 on foot, 60 seeds: tau_total .0179 to .0186. With all errors scaled so that tau sits at .025, 30 of 60 seeds allow the run. SENTENCE: 'The 2,000 redraws use seed 0 of numpy's default_rng, with the places in order of name; no other seed is tried.'
- 11. Averages and redraws. SENTENCE: 'The average over places is the mean of the place means, all places equal, taken again in every redraw; all places with a value in any part are redrawn together, and each part uses the places that have it.' Drawing only complete places would be stricter (file 04: 18 places, no run), but 'the smallest number of places behind any part' plainly says otherwise.
- 12. Masks. SENTENCE: 'Ruler photos get the same masks as scored photos; without them no tau is computed.'
- 13. Missing scenes. SENTENCE: 'A listed scene may be missing only if its files cannot be read; it is named with the reason in a commit before tau is computed, and no scene is named afterwards.'
- 14. Motorway value (section 9). SENTENCE: 'The motorway ruler value is the upper bound by the same formulas over the 40 motorway places and the bands that are left; if it cannot be read, the motorway rows are not printed and nothing else changes.' x6_score.py must then accept an empty motorway slot.
- 15. Rounding. SENTENCE: 'The limits .03 and .025 are compared with unrounded numbers, and a value exactly at the limit passes.' Both codes do this.
- 16. Name one code as the source of the slots. I suggest x6_tau.py after the two repairs.

## summary
x6_tau.py calculates correctly, but in two cases it can let a run through that section 5 forbids. Both have a one-line repair that I tried in memory only. The hand cases of its self test still pass with both.

**The two faults**
1. **Cut band still counted.** If 20-40 m is cut, its roof cells still count for part (c) as long as 40-80 m stays. In file E2 this turns n = 19 (no run) into n = 26 (allowed).
2. **Slots filled after NO RUN.** The tau slots are filled even when the verdict is NO RUN. x6_score.py accepted such slots from a case with only 19 places.

**Comparison**
- I ran the 12 inputs, the 4 extra ones and 120 rough worlds of my own. A third version with plain loops gave the same decision everywhere, and the same bands except in 3 worlds that lay right at the .03 limit.
- Every difference to the independent version comes from a different reading of the text, except fault 1.
- Where the text is open, x6_tau.py mostly takes the stricter reading.

**Weakest point of the text:** part (a) has no direction, yet its average is subtracted for tau_place. In a made-up case this gives .0053 where .0272 is right, which weakens mark M1. x6_tau.py follows the text here, so the text should change.

**Before measuring:** repair the two faults, add a self-test case for each, and adopt or reject the proposed sentences. Sentences 5 and 8 make the plan harder and need a small code change. Sentence 14 needs one in x6_score.py.

**Not checked**
- Any real photo, laser file or ruler error, and the geometry in x6_truth.py. That file changed during my work.
- x6_score.py beyond its slot check.
- The full self test with its 52 faults; I ran only its hand cases.
- Whether real truck photos can lack part (c).

I changed no repo file and no git state. My scripts are in /private/tmp/claude-501/s/926784174036/scratchpad/tau_compare .

# Second review, after the repair

## blocking
- none

## other
- BLOCKING POINT 1 IS REPAIRED (cut band in part (c)). I checked photo() against my own plain-loop definition: 400 made-up photos, all 31 choices of truck bands, 12,400 cases. The repaired code differs in none. The old code differs in 1,353 values, all in reading 1 of (c), and only when 20-40 m is cut while 40-80 m and a nearer band stay. That is exactly the reported fault. File E2 now gives n = 19, tau_total .0142, NO RUN (before: n = 26, .0135, allowed).
- BLOCKING POINT 2 IS REPAIRED (slots after NO RUN). I ran the unchanged file 06 (run allowed) and six cases of NO RUN made from it: trucks above .025, on foot above .025, 19 places on foot, 19 truck places, no band left on foot, one truck photo with all cells emptied. In all six, all 6 tau slots are empty in both sets. The slot check of x6_score.py (md5 dd87edc7b053556364efb68cbe8f9505) then stops, also when the motorway slots are filled by hand. When the run is allowed, the slots equal the measured numbers. The real command line gives the right result for E2 and 06, and refuses a second look under the same output name.
- NOTHING ELSE CHANGED IN MEANING. Between md5 2402cc0e and 98fd2cc5 only photo(), run(), show(), the new slots() and the self test differ. In photo() it is one expression. show() only prints one more line after NO RUN. On the 16 files, with both choices of band edges, 14 files are identical in every output number. E1 and E2 differ only in the truck numbers after the cut.
- AGAINST tau_own (checksums as listed). Main reading of own_tau.py: same run decision in 14 of 16 files. In 08 and E1 x6_tau.py says no run and the other allows it, because of the second reading of (c). Truck results that also differ: file 05 has n 19 against 20, and in file 06 the 2-5 m band is cut against kept; both come from the 20-cell minimum and change no run decision. With own_tau.py switched to our readings, all 32 set results agree in bands, n and decision, with both band edges. Values then differ by at most .0003 (file 05, trucks). The repair report is right on this.
- THIRD COUNT (ref.py with the repaired reading), now on all 16 files: 32 of 32 set results the same, values equal to rounding, tau within .0009. The builder had run it on E1 and E2 only.
- 40 NEW MADE-UP WORLDS OF MY OWN, aimed at this cut: x6_tau.py and the third count agree on bands, n and decision in all. In 25 of them 20-40 m was cut and 40-80 m kept; the old code gave a false run in 12 of these. In the other 15 worlds old and new code are identical. Because the redraws differ, tau differs by up to .0037, but above .0008 only in the whole-range numbers; after the cut it stays below that.
- SELF TEST: I ran it. The hand cases pass, 57 of 57 faults are caught, 28 s, .12 GB.
- GAP IN THE SELF TEST, not blocking because the code is right. I put in 9 faults of my own and 2 were not caught. (1) Reading 2 of (c) also takes the raw cells of the cut 20-40 m band. Hand case that would catch it: (c) = 50 cells of 0 at 12 m and 60 cells of .02 at 30 m; (a) = 50 true cells at 12 m and 30 at 50 m; bands 10-20 and 40-80. Right answer: 0 and 0. With the fault: 0 and .02. (2) The motorway slot filled from the numbers before the cut. It needs a case in which a cut band changes the motorway value.
- NOTES_tau.md, section 1, point 1 is out of date: it still asks the lead to name one code as the source of the slots. D66 has decided that: x6_tau.py alone.
- x6_truth.py (still md5 d3624d91e64a6b972ce52c781250a2e2) keeps the first fault in its own draft of the rules, line 283. This does no harm once its 'ruler' command refuses to run, as D66 orders. That is not done yet in this version.
- NOT TOUCHED by the repair, so still as in the first review: scenes can be left out by naming them as known failures; without masks only a line is printed; one bad motorway photo can empty the motorway slots, and x6_score.py then stops; emptied cells without a distance are not noticed; 'cells' trusts 'ok' in truth.jsonl.
- Not checked: any real photo, laser or depth file; any real ruler error; the geometry in x6_truth.py; the time and memory of 'cells' on real scenes; x6_score.py beyond its slot check. x6_tau.py and NOTES_tau.md are not committed yet. My scripts are in /private/tmp/claude-501/s/926784174036/scratchpad/tau_compare2 . I changed no repo file and no git state.

## plan_problems
- Section 5 in PROTOCOL.md does not yet contain any of the sentences proposed in the first review (file of 13:49). D66 sends the open readings to a judge before any ruler number exists. Point 16 (which code fills the slots) is closed by D66.
- Sentence 2 of the first review (cells of a cut band enter no part) fits the repaired code, except when 40-80 m is the ONLY band left. Then both readings of (c) use the 20-40 m value, although that band was cut. Made-up case: (b) wrong by .05 below 40 m and good beyond. Result: n = 26, tau_total .0065, RUN ALLOWED on 40-80 m alone, where no second laser checks the truth. The old code did the same, and the present text permits it ('For 40 to 80 m the value of 20 to 40 m is used'). The judge should say yes or no. Possible sentence: 'If 40 to 80 m is the only band left, there is no run.' The code would need one more line.
- If the judge adopts these sentences of the first review, code must change again: 5 (nothing is subtracted from part (a) for tau_place) and 8 (the 10% rule asked again after the cut) in x6_tau.py, and 14 (an empty motorway slot is accepted) in x6_score.py. x6_tau.py then needs its self test and a short review once more.
- The two readings of (c) alone decide between run and no run in files 08 and E1 (.0279 against .0126, and .0288 against .0111). The code takes the stricter one. This is the most important open reading for the judge.
- x6_score.py does not know the number of ruler places. The empty slots now stop it, but a tau copied by hand from the printout of a NO RUN would still pass its slot check. Remedy: put the verdict, or the SHA-256 of the output file of x6_tau.py, into the slots and let x6_score.py check it. This could go in together with the stops of D68.

## summary
Both blocking faults in x6_tau.py (md5 98fd2cc57d9f66f2f739fd928367501b) are repaired, and I found no new blocking point. All tests used made-up data.

**The two repairs**
1. **Cut band in part (c):** roof cells of a cut 20-40 m band no longer count. File E2 now gives n = 19 and NO RUN. The code agrees with my own plain-loop definition in all 12,400 cases, over every choice of truck bands.
2. **Slots after NO RUN:** all tau slots of both sets are empty. I tried six kinds of NO RUN, and x6_score.py stopped at each one, also with the motorway slots filled by hand.

**Nothing else changed in meaning.** 14 of the 16 files give the same output in every number. E1 and E2 differ only in the truck numbers after the cut.

**Comparison with tau_own**
- The run decision is the same in 14 of 16 files. In 08 and E1 x6_tau.py is the stricter one, because of its second reading of (c).
- With the independent version switched to our readings, all 32 set results agree in bands, n and decision.
- The third count agrees on all 16 files and in 40 new worlds of my own. The old code gave a false run in 12 of those worlds.

**Small things to fix**
- The self test passes (57 of 57 faults caught) but misses two faults I put in myself. The code is right in both places. A hand case for the first is given under "other".
- NOTES_tau.md still asks which code fills the slots; D66 has decided that.

**For the judge, before measuring**
- Which reading of (c) counts over several bands. This alone decides files 08 and E1.
- Whether a run may rest on 40-80 m alone. The code and the present text allow it.

**Not checked:** any real file or ruler error, the geometry in x6_truth.py, and x6_score.py beyond its slot check. The code and its notes are not committed yet.

# Points on the text from the author of the independent version
- 1. Part (c) in the whole range. Reading A: median of the cells under 40 m only; the 20-40 m value is used for the 40-80 m band alone (the ruling's wording, my main). Reading B: every far cell also carries the 20-40 m value inside the whole-range median. File 08, trucks: tau_total .0126 (allowed) against .0279 (no run). This decides the run when far cells are many.
- 2. A photo with half or more of its cells changed or emptied. The pull has no upper limit then, and the text is silent. Extra file E4: one truck photo of 250 with 55% changed cells. Unbounded (my main): all bands cut, no run. Share set to .49: tau_total .0121, allowed. Photo treated as missing: .0117, allowed. In file 12 one such photo of 120 cuts the 10-30 m band on foot.
- 3. Sign of part (a). 'How far' reads as a size without sign; the ruling prints a signed value (-.034). Without a sign, a pull that is alike everywhere is subtracted away in tau_place. File 01 trucks tau_place: signed .0114, unsigned .0100. File 11 on foot: .0052 against .0016. Third reading, the average of (a) is not subtracted because its direction is unknown: file 12 trucks .0229 against .0127, on foot .0157 against .0109.
- 4. Sign when cells are only emptied. There is no change to take a sign from. I use plus. With plus everywhere, tau_place in file 12 is .0127; if the direction is taken as unknown it is .0229 (see point 3).
- 5. The formula of part (a) is not in section 5. Three formulas fit the words; for 13% changed cells they give .0188 (z(.5/(1-f))), .0164 (z(.5+f/2)) and .0332 (z(.5+f)). Only the ruling's 'about 13% gives .019' picks the first. File 12 trucks tau_total: .0223, .0205, .0361 (the last: no run). Bell-shaped cell errors are also assumed; long-tailed (Laplace) errors of the same spread give .0114 instead of .0188.
- 6. What counts as a changed cell. Any change, or a change above a limit? If 30% of the cells move by a hair, 'any change' gives a pull of .0566, a limit gives 0. In my 12 files a limit of .10 moved tau by more than .0006 only in file 10, trucks (tau_total .0762 to .0780).
- 7. Emptied cells in the input. If the geometry script writes NaN for both change and distance, emptied cells vanish from the count. File 12 trucks tau_total: .0223 if counted, .0116 if lost. On foot .0154 against .0102, and the 10-30 m band is no longer cut.
- 8. Band edges are not given in section 5; only 20, 40 and 80 m are named, and none for Wanderland. File 07 trucks: with 2/5/10/20/40/80 the cut takes 10-20 m; with 2/20/40/80 it takes 2-20 m; with 2/10/40/80 it takes 10-40 m; with 2/4/8/16/32/80 it takes 8-32 m. tau_total on the rest is .0133 to .0134 each time, but the truth range that is left is very different. The edges must be fixed before measuring.
- 9. n under 20 'for the whole range': asked before the cut only, or also on what is left? Extra file E2, trucks: n = 26 before and 19 after the cut, tau_total .0142. Asked only before: allowed. Asked both times (my main): no run.
- 10. 'Smallest number of places behind any part' against places that have all parts. File 04, trucks: 21 (allowed, tau_total .0142) against 18 (no run, .0153). The text says the first; the redraw rule does not say what to do with places that lack a part. I draw all places with any value.
- 11. Least number of cells. Section 5 gives none; section 4 asks for truth in 10% of the cells (173 of 1728). File 05, trucks: one of 20 places has 3 roof-laser cells a photo. No minimum: n = 20, allowed. At least 10 cells: n = 19, no run. File 06: the 2-5 m band has n = 10 and is kept, or n = 9 and is cut. Asking 173 cells inside each band cuts all truck bands, so that rule can only be meant for the whole photo.
- 12. The 40-80 m band when 20-40 m has been cut. Its (c) then rests on a cut band. Extra file E1, trucks (20-40 m cut because of b): reading A of point 1 gives .0111 (allowed), reading B .0288 (no run). File 11: with the copied (c) value 40-80 m is cut too; without any (c) there it stays. tau_total on the rest is .0126 both times.
- 13. Bound 1 when the 5% point is 0. Extra file E3: a band where every part is exactly 0 gives 0/0. 'Unreadable, cut' (the ruling, my main) or tau = 0, keep. Also: one place at .01 and 25 at exactly 0 gives bound 1 = infinite and bound 2 = .0026.
- 14. 'Each part's average over places': places equal (my main) or all scenes equal. File 01 trucks tau_place .0114 against .0127; file 08 .0121 against .0131. The judge's advice says places equal; section 5 only implies it.
- 15. In the redraws for tau_place the average can be taken off again each time (my main) or kept fixed. File 10: trucks .0762 against .0676, on foot .0189 against .0182. Under .0006 in the other ten files.
- 16. The seed of the 2,000 redraws is not fixed in section 5. Over 20 seeds tau moved from .0179 to .0186 (file 03, on foot) and from .0183 to .0188 (file 10, on foot). A value close to .025 or a band close to .03 could be decided by the seed. It should be written down before measuring.
