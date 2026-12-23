# Review of the pre-written endings
Filed by the lead 2026-12-23 13:49 EST. Two independent readers checked `PAPER_ENDINGS.md` (commit ac58916) against the plan: one for fidelity over all outcomes, one looking for loopholes. **Ruling (D62):** all "must fix" points are accepted. Where the two differ, the stricter wording counts.

# Reader 1: fidelity
The key is sound: all 1,089 combinations of the two sets lead to exactly one ending. The texts are not ready to be frozen. They break in cases the plan expects.

- **No run (E):** the text fits only a bad ruler. If a set has too few places, four parts give a false reason. The plan's third stop, fewer than 20 ruler places, has no text at all.
- **A set that was not read:** D2 says it \"met no conditions\", and B points to upper bounds that may not be printed.
- **Trucks that behave like KITTI (C):** \"only there ... share\" and the title are false, because the lines would agree from place to place on the refuted set too.
- **D1:** \"averaging still pays\" is not supported. The plan's gain is measured against both lines together, not against the better one. The conclusion also names neither the half nor the set.
- **Wording against the plan:** \"with the camera unknown\" is missing outside A. The cameras are not named. \"Yards\" does not fit the scored truck places. \"More than 21%\" does not follow from c below .25; 20.9% does. The required sentence on 40 to 80 m is missing.

Each point has a replacement text. One of them, AGREE when half 1 is refuted, also needs three words in plan section 8 before registration.

## Must fix
### F1
**Where:** PAPER_ENDINGS.md line 20 (key) and lines 141, 143, 145, 148, 154 (ending E); plan sections 3 and 5

**Problem:** E is written for one cause only, the ruler bound. (a) If a set is under its minimum of places, only 5.2 gets other words (line 150). The rest would be false: title "a Ruler That Was Not Good Enough", abstract "we had set .025 as the limit. So no depth model was run", contribution "a rule that stops a test when the ruler is not good enough. It stopped ours.", conclusion "because our ruler was not exact enough". (b) The plan has a third stop: "If n is under 20 for the whole range, there is no run." It has no row in the key and no text. Of the 63 combinations of no-run causes over the two sets, 48 include this one. (c) Two causes can hold at once, but line 150 says "instead of the ruler".

**Fix:** Line 20: "| no run. E1: a ruler bound above .025. E2: a set under 60 groups or 30 map cells. E3: the ruler check has a value at fewer than 20 places or groups of a set | **E** |"

Line 150: "**WHY, one sentence per cause and per set that applies.** E1: 'The ruler bound was {{TAU}} on {{SET}}, above our limit of .025.' E2: 'After the depth checks, {{SET}} had {{N}} separate {{groups / map cells}}, and we had set {{60 / 30}} as the minimum.' E3: 'Our ruler check gave a value at only {{n}} {{places / groups}} of {{SET}}, and we had set 20 as the minimum.'
**Without E1:** the title ends '... Two Controls, and a Test That Was Not Run'. Abstract: '{{WHY}} So no depth model was run on these photos' replaces 'We measured the ruler first. ... on these photos'. Contribution 1: 'A rule, fixed in advance, that stops a test before any model runs if its conditions are not met. It stopped ours.' 5.2: '{{WHY}}' replaces 'The bound was ... limit of .025.', and the sentence on 3 of 100 runs is dropped. Conclusion: 'because {{too few separate places were left / our ruler check covered too few places}}' replaces 'because our ruler was not exact enough', and the last sentence is dropped."

### F2
**Where:** Lines 126 to 137, ending D2, when one or both sets were not read

**Problem:** The key sends "open + not read" and "not read + not read" to D2 (16 of its 64 combinations), but D2 has no words for a set that was not read. Printed as is: "neither set met the conditions, and neither refuted the claim", "It was not shown on either set", "it could not rule it out". These are false for a set that was not read. With both sets not read, the abstract keeps no number after the drop rule of line 13, only broken sentences.

**Fix:** Line 128: "Our claim, that the two lines share part of their size error from place to place and that averaging therefore gains less, was not shown. {{Per open set: 'On {{SET}} ({{N}} places) c is {{C}}. It did not meet the conditions and did not refute the claim.'}} {{Per set not read: '{{SET}} could not be read: {{n}}% of its places lacked a prediction.'}} [F]"

Line 130, last sentence: "{{It was not shown on either set. / It was not shown on {{SET_X}} and could not be read on {{SET_Y}}. / It could be read on neither set.}}"

Line 132: print "Neither set met our conditions, and neither refuted the claim." only if both sets are open. For a set not read, its part is only: "{{SET}}, {{PLACE}}, could not be read. {{SHORT}}"

Line 137, if both were not read: "Our test could be read on neither set, so it says nothing about the question."

### F3
**Where:** Lines 82, 88, 89, ending B; plan section 8, row 2

**Problem:** (1) If the second set was not read, line 89 still prints "Open does not mean absent: the upper bounds are in Table 2." No number of that set may be printed (line 13), so there are no upper bounds. Title and heading say "Open on {{SET_Y}}", but "open" is a different word in the file's own key. (2) The plan wants the other outcome "in the same sentence". The first sentence of 5.2 gives the result of SET_X alone; the other set comes one sentence later. (3) "the same test was not shown" is wrong English and wrong in sense: the claim was not shown, not the test.

**Fix:** Line 82: "Size Error Shared by Two Lines of Metric Depth Models: Shown on {{SET_X}}, {{Not Shown / Not Read}} on {{SET_Y}}"

Line 88: "**5.2, Two lines at new places: shown on {{SET_X}}, {{not shown / not read}} on {{SET_Y}}.** 'With the camera unknown, the two lines share part of their size error from place to place, in sign and size, on {{SET_X}}, {{PLACE_X}}, while on {{SET_Y}}, {{PLACE_Y}}, this {{was not shown / could not be read}}. [F] On {{SET_X}} c is {{C}}, c_place {{CP}} and the rank correlation {{RK}}. Averaging the two lines lowers the root mean square error there by {{GAIN}}%, not by 29%. [F] (Table 2)"

Line 89: "{{Open: 'On {{SET_Y}}, c is {{C}}, c_place {{CP}} and the rank correlation {{RK}}. {{SHORT}} {{AGREE or OFFSET, if it applies}} Not shown does not mean absent: the upper bounds are in Table 2.' / Not read: '{{SHORT}} So we print no number for {{SET_Y}}.'}}"

### F4
**Where:** Lines 96, 98, 102 (heading), 106, ending C

**Problem:** "On {{SET_X}} ({{N}} places), and only there, the two lines do share part of their size error" is false when the other set is refuted by half 2 while M1 and M2 hold there. Then 5.2 itself says of that set "The lines agree from place to place". This is the case the plan names, trucks that behave like KITTI. In my made-up KITTI runs it came out in .95 (75 places) to .98 (105 places) of 200 runs per set. The title "Shared Size Error ...: Refuted on {{SET_R}}" is wrong for the same reason, and so is line 106: "to share size error wherever we looked. That is refuted". What is refuted is the claim with both halves. Also, "We expected" conflicts with plan section 11, which put the chance of a double pass at about .20 or less.

**Fix:** Line 96: "A Claim about Size Errors Shared by Two Lines of Metric Depth Models: Refuted on {{SET_R}}, Held on {{SET_X}}"

Line 98, second sentence: "On {{SET_X}} ({{N}} places) all three conditions hold, and for that set only we say: the two lines share part of their size error from place to place, in sign and size (c = {{C}}), and averaging them lowers the root mean square error by {{GAIN}}% and not by the 29% expected from unrelated errors. [F]"

Line 102, heading: "Two lines at new places: the claim is refuted on {{SET_R}} and holds on {{SET_X}}."

Line 106: "We had claimed that two separately developed lines of metric depth models share size error from place to place, and that averaging them therefore gains less. The general claim is refuted: on {{SET_R}} {{HALF}}. On {{SET_X}} all three conditions held, and averaging gained {{GAIN}}% where unrelated errors would give 29%. [F] The result of one set did not carry over to the other."

### F5
**Where:** Line 37 (AGREE), used in lines 102, 116, 117

**Problem:** AGREE is printed whenever "M1 and M2 hold but M3 fails or c is refuted". If half 1 is refuted too (interval of c_place between .15 and .25), the text says in a row "the two lines share less than a quarter of their size error from place to place" and "The lines agree from place to place". The scoring code does not print AGREE in this case (x6_score.py, function `sentence`: `1 not in r['refuted_halves']`; NOTES_score.md, point 3). So code and paper would say different things. Row 4 of plan section 8 has the same gap. The case is rare, because it needs a very narrow interval.

**Fix:** Line 37, first cell: "AGREE, for a set where M1 and M2 hold, half 1 is not refuted, and M3 fails or c is refuted". Put the same three words into row 4 of plan section 8 before registration, because the plan counts if the two differ.

### F6
**Where:** Lines 102 and 116, slot "{{AGREE, if it applies}}" for the refuted set

**Problem:** Row 5 of the plan ("Only M3 holds: possibly one common offset on this camera") has no slot for a refuted set. That is where it is most needed: a common offset makes c_place small, so half 1 is refuted while M3 holds. In my made-up data with one common offset of .1, "refuted, half 1, only M3 holds" came out in .56 (105 places) and .35 (75 places) of runs. "Not shown, only M3 holds", which has a slot, came out in .24 and .34.

**Fix:** In line 102 and in the first sentence group of line 116, replace "{{AGREE, if it applies}}" with "{{AGREE or OFFSET, if it applies}}".

### F7
**Where:** Line 104, "because c lies between .15 and .25", and lines 116 and 117

**Problem:** If a set holds all marks and is refuted by half 1, it is c_place that lies between .15 and .25. c can be higher, and then the sentence is false. Ending D1 has no such sentence at all, although a refuted set can hold all marks there too.

**Fix:** In C and D1, for every refuted set that holds all marks: "{{If all marks also hold on {{SET}}: 'On {{SET}} the three conditions hold as well, because the interval of {{c_place / c / both c_place and c}} lies between .15 and .25. By our rule the refutation counts.'}}"

### F8
**Where:** Line 122, "For a user it means that averaging the two lines still pays", and line 78, "Averaging them still helps"

**Problem:** This says more than the plan and can be false. The gain in the plan is measured against both lines' squared errors taken together, not against the better line. The lead's own new output (code/lead_x10/avg_vs_lines.out.txt, uncommitted; read, not rerun) shows it. On KITTI the gain is 41.6% by the plan's formula, but against the Uni line it is -3.3% [-55.6, 46.3]. The average beats the better line on 1 of 10 exposed sets. Also, line 122 has one slot for GAIN and SET_R, but both sets can be refuted by half 2, or only the second one.

**Fix:** Line 122, replace the braces with: "{{For each set with half 2 refuted: 'On {{SET}} averaging the two lines gained {{GAIN}}% in root mean square error, measured against both lines taken together. This does not say that the average beats the better line.'}}"

Line 78: replace "Averaging them still helps, by {{GAIN}}% and {{GAIN}}%, but by less than the 29% that unrelated errors would give." with "Averaging them lowered the root mean square error by {{GAIN}}% (Wanderland) and {{GAIN}}% (TruckScenes), less than the 29% that unrelated errors would give."

Always print below Table 2: "The gain is measured against both lines' squared errors taken together, not against the better line."

### F9
**Where:** Line 36 (HALF) and line 41

**Problem:** (1) "averaging the two lines gains more than 21%" does not follow from c below .25. At c = .25 the gain is 20.94%. With an upper bound of .249 the sentence is false; 21% needs c below .2482. (2) "share less than a quarter of their size error": c is a share of the squared error, not of the error.

**Fix:** Line 36: "**Half 1** (c_place below .25): 'less than a quarter of the two lines' squared size error from place to place is shared (upper bound of c_place: {{UP}})'. **Half 2** (c below .25): 'averaging the two lines gains more than 20.9%, where unrelated errors would give 29% (upper bound of c: {{UP}})'. **Both:** the two joined by 'and'"

Line 41: "20.9% is the gain at c = .25: 1 − √(1.25 / 2) = .2094, rounded down."

### F10
**Where:** Line 33 (PLACE_X), printed in lines 76, 88, 102, 103, 116, 117, 132; PAPER_DRAFT.md line 123

**Problem:** (1) "roads and yards in southern Germany" is not supported. The 75 scored truck places are 50 rural, 13 residential, 10 city, 1 parking and 1 other (OPEN_POINTS.md, D57), and none is tagged "terminal". The terminal scenes are in the ruler set, not in the scored set. The text also leaves out that motorways are excluded. (2) The plan asks for "the claim, naming both sets and cameras". The fillings name no camera, and in ending A no part does.

**Fix:** Line 33: "'Wanderland', 'indoor and outdoor places in New York City and Jersey City, centre cuts of fisheye photos from a hand-held scanner'. Or 'TruckScenes', 'roads in southern Germany without motorways, mostly rural, photographed by the two front cameras of a truck'"

Line 71, after "on both sets": "(Wanderland, a hand-held fisheye scanner; TruckScenes, the front cameras of a truck)"

Line 76: "Wanderland shows {{PLACE of Wanderland}}. TruckScenes shows {{PLACE of TruckScenes}}."

PAPER_DRAFT.md line 123: "Roads without motorways, mostly rural, southern Germany".

### F11
**Where:** Endings B, C, D1, D2: lines 84, 88, 92, 98, 102, 103, 112, 116, 128, 132; also line 52 (P1)

**Problem:** The claim starts with "With the camera unknown". Only ending A says so (lines 71 and 75). In the other endings the text states the result with no such limit, so it says more than the plan allows. This matters: on exposed sets the true camera changes c a lot (DDAD .61 to -.10, NYUv2 .40 to .06).

**Fix:** P1, line 52, last sentence: "We test it with the camera unknown to the models, on two sets of places with laser depth that the model papers we could read do not name, with a rule that was fixed before any model saw a photo."

Lines 102, 116 and 132 begin with: "All results here are with the camera unknown." For line 88, see the point on ending B. The first sentence of 92, 106, 122 and 137 gets "with the camera unknown" after "metric depth models".

### F12
**Where:** Lines 114 and 122, ending D1; plan section 8, row 3

**Problem:** The plan wants "the general claim is refuted" "with the half and the set". Contribution 1 names neither. The conclusion says only "At new places the claim is refuted." If one set is refuted and the other is open or not read, that reads as a refutation at all new places.

**Fix:** Line 114, add at the end: "On {{SET_R}} {{HALF}}. {{Second set also refuted: 'On {{SET_Y}} {{HALF}}.' / 'On {{SET_Y}} it was not shown.' / 'On {{SET_Y}} it could not be read.'}}"

Line 122: replace "At new places the claim is refuted." with "The general claim is refuted: on {{SET_R}} {{HALF}}{{Second set also refuted: ', and on {{SET_Y}} {{HALF}}'}}. {{Otherwise: 'On {{SET_Y}} it {{was not shown / could not be read}}.'}}"

### F13
**Where:** Line 63, the fixed sentence below Table 2

**Problem:** Two things the plan demands are missing in every ending. Section 9: "trucks without 40 to 80 m (say so if this changes a mark)". Section 5(c): "the paper says that no second laser checks the truth there". I found neither in the endings nor in the draft. For a set not read, the sentence also asks for numbers that may not be printed.

**Fix:** Line 63: "Below it, always: 'With the true camera, c is {{C}} on Wanderland and {{C}} on TruckScenes. On the wide originals {{no mark changes / the mark(s) {{M}} on {{SET}} change to {{holds / fails}}}}. Without the depths from 40 to 80 m, {{no mark changes / the mark(s) {{M}} change to {{holds / fails}}}} on TruckScenes. No second laser checks the truth from 40 to 80 m.' For a set not read, its part is dropped. If the band 40 to 80 m was cut before registration, the last two sentences become: 'Depths from 40 to 80 m were left out, because our ruler check there was not good enough.'"

### F14
**Where:** Line 143, ending E: "the two lines share part of their size error on some sets and not on others"

**Problem:** "Not on others" breaks the file's own rule that open is never "no". Of the seven benchmarks, only KITTI has an interval of c fully below 0 (-.32 [-.71, -.03]), and there c_place is .69. ETH3D, DIODE and HAMMER are open: their intervals of c include 0 (CLAIM2_RULING.md, part 2, table 4).

**Fix:** "On seven common benchmarks the shared part c (0 for unrelated errors, 1 for equal ones) runs from −.32 on KITTI to .69 on iBims-1, and on three of the seven its interval includes 0. [E]"

### F15
**Where:** Lines 78 and 92, "got the size wrong together"; line 69, title of A

**Problem:** The plan allows "share part of their size errors from place to place". "Got the size wrong together" drops "part", so it says more. All three marks can hold with a shared part well below one half. The title of A also drops "part" and names no set.

**Fix:** Line 69: "Two Lines of Metric Depth Models Share Part of Their Size Errors from Place to Place on Wanderland and TruckScenes"

Line 78, first sentence: "With the camera unknown, two separately developed lines of metric depth models shared part of their size errors from place to place, in sign and size, on Wanderland and on TruckScenes."

Line 92: "On {{SET_X}} two separately developed lines of metric depth models, with the camera unknown, shared part of their size error from place to place, and averaging them gained {{GAIN}}% where unrelated errors would give 29%; on {{SET_Y}} this {{was not shown / could not be read}}. [F] One set is not a general result."

### F16
**Where:** Ending E, lines 139 to 156, and line 56 ("Text that is the same in A to D")

**Problem:** For E the file does not say what happens to the rest of the draft. These draft sentences would stay and be false. Limits, line 314: "Two data sets, and it holds on one." Line 319: "Only Table 1 and the main test use data that were new to us." Line 280: "The run on the new places therefore also gives this table there". Line 55: "We add signed errors of two lines at new places". It is also open whether P2, P3 and contributions 2 to 4 are used.

**Fix:** Add before line 156: "**The rest of the paper in E.** P2, P3 and contributions 2 to 4 are used as in section 3; the last sentence of P3 begins with 'On photos seen before,'. Draft 5.5: the paragraph with {{CONTROLS_NEW}} is deleted. Draft section 2: 'at new places' is deleted from 'We add signed errors of two lines at new places'. Draft 4.2: 'The test runs once.' becomes 'The test was not run.' Table 4 title: 'the main test' becomes 'the planned test'. Limits: 'Two data sets, and it holds on one. We report both, whatever the other shows.' becomes 'No result at new places for two lines. The planned test was not run.' And 'Only Table 1 and the main test use data that were new to us' becomes 'Only Table 1 uses data that were new to us'."

## Should fix
### Fs1
**Where:** Lines 82, 126, 141, titles of B, D2 and E

**Problem:** D42: "Every statement of ours on 'models share mistakes' must name lines, not models." These titles speak of metric depth models in general. (D42 is older than D46, but I found nothing that withdraws it. For the titles of B and C, see above.)

**Fix:** Line 126: "Do Two Lines of Metric Depth Models Share Size Error? A Test That {{Could Not Show It / Could Not Be Read}}, and Two Controls for Progress" ("Could Not Be Read" only if both sets were not read).

Line 141: "Measuring Size Error Shared by Two Lines of Metric Depth Models: Benchmarks, Two Controls, and a Ruler That Was Not Good Enough"

### Fs2
**Where:** Slot table, lines 31 to 39

**Problem:** SET_R, SET_Y, PLACE_R, PLACE_Y, TAU and DATE are used but not defined. If both sets are refuted, both open or both not read, nothing says which one is SET_R or SET_X. So somebody would choose after the result.

**Fix:** New row: "| SET_R, SET_X, SET_Y | R = the refuted set. X = the set that holds (B, C). Y = the other one. If both sets have the same word, Wanderland comes first. In 'refuted + open' and 'refuted + not read', R comes first |"

New row: "| TAU, DATE | τ_total of that set, as in the registered plan; the date of the owner's answer in DECISIONS.md |"

### Fs3
**Where:** Line 34, N and "({{N}} places)" for Wanderland

**Problem:** The 105 Wanderland units are 60-minute capture groups made from 168 scenes. No location is published, so how many places are truly separate is unknown (DATASET_CANDIDATES.md). "105 places" says more than we know. It is also not fixed whether N is the listed or the used number when up to 5% are lost.

**Fix:** "N: the number used. Wanderland: '{{N}} capture groups', TruckScenes: '{{N}} places'. If some were lost: '{{used}} of {{listed}}'." Fixed sentence under Table 2: "A place in Wanderland is a group of scenes recorded without a gap of more than 60 minutes."

### Fs4
**Where:** Line 39 (SHORT)

**Problem:** (1) The plan prints three lower bounds for M3, but "the corrected c" does not say which one. (2) A bound of .148 would print as "was .15, and .15 was needed". The same can happen with an upper bound of .248 and the limit .25.

**Fix:** Add: "For M1 it is the place part after correction for the ruler, for M3 the lowest of the three bounds. If a rounded number equals .15 or .25, print three digits."

### Fs5
**Where:** Line 56, limits: "It holds on {{both / one / neither}}."

**Problem:** In C and D1 this hides the refutation. It would read "It holds on one" or "It holds on neither".

**Fix:** "{{A: It holds on both. / B: It holds on one; on the other it was not shown (or could not be read). / C: It is refuted on one and holds on the other. / D1: It is refuted on {{one / both}} and holds on none. / D2: It was not shown on either (or could not be read).}}"

### Fs6
**Where:** Line 65, P3 prefix: "In C, D1 and D2"

**Problem:** Line 45 says that after an open result, exposed photos may be named only with "on photos seen before". Ending B has an open set, but B is missing here.

**Fix:** "In B, C, D1, D2 and E its last sentence ... begins with 'On photos seen before,'."

### Fs7
**Where:** Line 27, run allowed above .025

**Problem:** (1) "One ruler bound was {{TAU}}" has no form for both bounds above the limit. (2) The sentence opens 5.2, but after a refutation the plan wants "the general claim is refuted" first. (3) The abstract would not say that we broke our own stop rule. (4) Row 20 ("no run: a ruler bound above .025") then fits as well as rows 21 to 25. (5) x6_score.py stops above .025, so it would need a change first.

**Fix:** "If the owner allows a run although a bound is above .025, endings A to D count and row E does not. The first paragraph of 5.2 ends with: '{{The ruler bound of {{SET}} was {{TAU}} / The ruler bounds were {{TAU}} and {{TAU}}}}, above the limit of .025 that we had set. We ran the test anyway. This was decided on {{DATE}}, before any depth model had seen these photos.' The abstract gets, after P1: 'We ran it although {{one / both}} of our ruler bounds broke our own limit.'"

### Fs8
**Where:** Line 148, ending E

**Problem:** (1) If both bounds are above the limit, only one TAU is printed. (2) "a test at a bound of .03 would have passed on both sets in about 3 of 100 runs" fits only a bound near .03, and it clashes with line 156, which bans what the test "would have shown". (3) The bound is not taken from "their sum": the parts are squared, added, and the root is taken. (4) The second laser exists for trucks only.

**Fix:** (1) "'On {{SET_Y}} it was {{TAU}}, also above the limit.'" (2) "When we redrew exposed sets as if they were the new ones, both sets passed in about 10 of 100 runs at a bound of .025 and in about 3 of 100 at .03. [E]" and line 156: "any sentence on what the test would have shown on these photos". (3 and 4) "from the second laser (trucks only, up to 40 m); the root of the sum of their squares; the 95% bound, total and place part". Add the rows of plan section 5, "Printed beside".

### Fs9
**Where:** Lines 120 and 135, AGREE on both sets: "This was not our claim"

**Problem:** Half 1, errors that rise and fall together from place to place, was one half of our claim.

**Fix:** "In both sets the lines agree from place to place, and averaging still gains. This is only the first half of our claim, and we do not count it as a pass."

### Fs10
**Where:** Line 90, "one kind of place and one kind of camera"; line 78, "At new places of two kinds"

**Problem:** Wanderland holds indoor and outdoor places, so "one kind of place" is false if SET_X is Wanderland.

**Fix:** Line 90: "So the result stands for {{SET_X}} and its camera only. We do not say that the two lines share size error in general." For line 78, see the replacement above.

### Fs11
**Where:** Line 117 and line 118, ending D1

**Problem:** For an open second set the plan wants "'not shown', with the numbers". The text gives only the bounds that fell short, not c, c_place and the rank correlation; the same goes for the refuted set in line 116. Line 118, "New places did not bear it out", reads an open or unread set as a "no".

**Fix:** Line 116, after HALF, and line 117, after "it was not shown.": "c is {{C}}, c_place {{CP}}, the rank correlation {{RK}}."

Line 118: "We had written the claim after seeing exposed photos. The new places of {{SET_R / both sets}} speak against it."

### Fs12
**Where:** Line 46 ("Reasons") against line 5 and line 38

**Problem:** "Reasons: none, except 'possibly', and only if a row ... (its section 9) shows it" allows a sentence that has no slot and no closed list, although "nobody writes, only fills in". OFFSET, the only "possibly" in the file, comes from section 8, not 9.

**Fix:** "**Reasons:** none. The only 'possibly' is OFFSET."

### Fs13
**Where:** Section 3 and all 5.2 texts, against PAPER_DRAFT.md lines 173 to 185

**Problem:** The file does not say whether the new 5.2 replaces the whole draft section. "What this means in practice", {{SET_AVERAGES}}, {{SQUARED_SHARE_PASS}} and Figure 1 are written for a pass and would be loose slots in D1 and D2. {{CONTROLS_NEW}} also has no filling for a set not read: the code makes no such table for it.

**Fix:** Add to section 3: "The 5.2 of an ending replaces the whole draft section 5.2. Only Table 2 with its fixed sentences stays, plus one line per set that was read: 'Gain around the set averages: {{…}}%'. 'What this means in practice' and Figure 1 are dropped. For a set not read, {{CONTROLS_NEW}} says: 'No table for {{SET}}: it could not be read.'"

### Fs14
**Where:** PAPER_DRAFT.md line 124, which the endings leave unchanged

**Problem:** "78 places over 1 km apart, in 57 map cells" is out of date. After D57 the plan has 75 places in 55 cells.

**Fix:** "75 places over 1 km apart, in 55 map cells of 5 × 5 km", to be counted once more after the truth rules.

## Checked and fine
I enumerated 33 states per set: not read, plus every mix of M1, M2, M3, half 1 refuted and half 2 refuted. That gives 1,089 ordered pairs.
- **Key:** every pair gets exactly one ending (A 1, B 16, C 48, D1 960, D2 64). There is no gap and no overlap among A to D. The order not read, refuted, holds, open agrees with plan section 7 and with x6_score.py.
- **"Less than the 29%":** true wherever it is printed (A, B, C), because M3 needs a lower bound of c of at least .15. D1 and D2 do not print it as a result.
- **GAIN, "lower number first":** correct, because the smallest corrected c is never above c.
- **Ending A, abstract and 5.2:** word for word the plan's claim, apart from the missing cameras. The limits (other cameras, further lines, cause) match the plan.
- **Ending B:** title, abstract, contribution 1 and conclusion have the other set in the same sentence. Only 5.2 does not.
- **Endings C and D1:** \"The general claim is refuted\" comes first in the abstract and in 5.2, with half and set.
- **AGREE** has the plan's words. **OFFSET** keeps \"possibly\".
- **Numbers that agree with plan, rulings or draft:** .15, .25, .025, 60 and 30, 5%, 29%, 3 of 100 at .03, -.32 (KITTI), .69 (iBims-1), 16.5 [5.2, 27.6].
- **Banned words:** \"same mistakes\", \"today's best models\", \"ceiling\", \"vanish\", \"independent\", \"confirmed\", \"lens repair\" and \"recent models\" do not appear. \"stops\" appears once, for the stop rule, which is fine.
- **Places:** the two US cities and southern Germany are supported by DATASET_CANDIDATES.md.

## Not checked
- Whether the rows \"wide originals\" and \"trucks without 40 to 80 m\" can be made at all. NOTES_score.md says that x6_truth.py makes no truth for the wide originals. If so, that slot also needs the filling \"were not scored\".
- The area counts of the 75 truck places (50, 13, 10, 1, 1). I took them from OPEN_POINTS.md and did not recount.
- The numbers in code/lead_x10/avg_vs_lines.out.txt. I read the output only. The file is new and not committed.
- The numbers inside P2 and P3, all [E] numbers of the draft, and the literature.
- Whether my shares hold on real data. They come from made-up errors with the functions of x6_score.py (uncommitted version): 200 runs per world, 600 draws, τ_total .02, τ_place .015. They show that a case can happen, not how likely it is.
- Rare states, such as a set that holds all marks and is refuted, need very narrow intervals. I treated them as possible because the plan names them.
- No photo, laser or depth file was opened. No repo file or git state was changed, and the cluster was not used.
- Scripts: /private/tmp/claude-501/s/926784174036/scratchpad/endings_a/enum.py, /private/tmp/claude-501/s/926784174036/scratchpad/endings_a/sim.py and /private/tmp/claude-501/s/926784174036/scratchpad/endings_a/assemble.py

# Reader 2: loopholes
The key is sound, but the text around it still leaves room to choose after seeing the numbers.

**Four worst open choices**
1. L5 allows any new sentence, in any place, with a dated note.
2. L46 allows a "possibly" reason picked from more than a dozen side rows.
3. CONTROLS_NEW comes from the same run and has no fixed filling.
4. The draft has no fixed version, and it holds softer rival endings.

**What a tired reader of title and abstract would wrongly believe**
- **A:** Metric depth models in general share their size errors, and averaging beats the best model by the printed percent.
- **B:** The claim is shown and the second set is still to come. In fact the claim needed both sets and is not shown.
- **C:** There is no shared error on the refuted set. That is false if only half 2 fell. "Gains more than 21%" also sounds like a success.
- **D1:** The known finding that models fail on the same photos is refuted, though it is our own claim. The conclusion adds that averaging "still pays", which can be false.
- **D2:** Both sets were judged, even if one lacked predictions. The abstract also says "we could not show it" without saying what "it" is.
- **E:** The lasers of the two data sets are bad. If the real reason is too few places, title, abstract, contribution and conclusion are all false.

**Before registration:** apply the 16 must-fix points together with D61, then freeze this file and the draft in the registering commit.

## Must fix
### L1
**Where:** PAPER_ENDINGS.md L35 (GAIN); used in L71, 75, 78, 84, 88, 92, 98, 103, 106, 122 and Table 2 (L60)

**Problem:** Exact words: "GAIN | \"x to y\": from c as measured, and from the lowest corrected c of M3." Two holes. (1) "13 to 15%" looks like the uncertainty, but both ends are point values. L34 demands an interval for c, not for the gain. (2) The sentences say averaging "lowers" or "gained" with no reference. The plan (D61, commit ca96229) now names the pooled error and the word "cut". This file still has the old claim. On KITTI the cut is 42%, yet the average is 3% worse than the Uni line alone.

**Fix:** Row: "CUT | 'x to y% [lo, hi]', with no further % sign. x comes from c as measured, y from the lowest corrected c of M3. lo is the lower end of x's 95% interval, hi the upper end of y's, both as the scoring code prints them." In every ending: "the root mean square error of their average lies only {{CUT}} below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean". Never "gain", "helps" or "pays". Table 2 column: "Cut below the pooled error, %".

### L2
**Where:** PAPER_ENDINGS.md L5

**Problem:** Exact words: "A sentence that is not here, in the protocol or in the draft needs a dated note that says it was added after the result." This is the widest hole. Any new sentence is allowed anywhere, even in the abstract, and nothing says the note is printed. "The draft" has no fixed version. Sections 1 to 4 are not on the list of unchanged text (L56). Draft lines 420 to 426 hold softer rival wording, such as "do not share enough of their error".

**Fix:** "'The draft' means PAPER_DRAFT.md in the commit that registers the plan. Its sections 1 to 4 are fixed too. Its own abstract middle, 5.2, first conclusion paragraph and the endings in Appendix B are void. A new sentence about the test may stand only in 5.2 and begins in print with 'Added after the result:'. It never goes into title, abstract, contributions, tables or conclusion. WHY_SHARED, OBJECT_SWAP and FIG_VIEWS are filled before the run or deleted."

### L3
**Where:** PAPER_ENDINGS.md L46

**Problem:** Exact words: "**Reasons:** none, except \"possibly\", and only if a row that the protocol already lists (its section 9) shows it." Section 9 lists more than a dozen rows (indoor, distance, trucks without 40 to 80 m, lines without MoGe-2, ten pairs and so on). After a bad result one of them will nearly always offer an excuse, and the author picks it after seeing the numbers.

**Fix:** "**Reasons:** none. Every row of the protocol's section 9 goes into one supplement table, for both sets, whatever it shows. 5.2 points to it with one sentence: 'The rows we had listed beforehand are in Table S1; none of them can change the result.' No row is quoted anywhere else, except the notes under Table 2." OFFSET stays, because section 8 of the protocol gives it.

### L4
**Where:** PAPER_ENDINGS.md L56

**Problem:** Two faults. (1) "In 5.3 to 5.6 nothing depends on the ending." is false. {{CONTROLS_NEW}} in 5.5 is filled from the same run and has no list of fillings. After D1 or D2 the author could pick the nicest row of section 9a and make it the story. (2) "It holds on {{both / one / neither}}." hides a refutation in the limits: endings B and C both read "It holds on one".

**Fix:** (1) "In 5.3 to 5.6 one slot depends on the run. CONTROLS_NEW is always: 'Tables S2 and S3 give every row for both sets, as measured and with the truth moved nearer and farther.' No single row is quoted in the text, title, abstract, contributions or conclusion. In E the sentence about the run on new places is deleted with its slot." (2) "Our claim {{holds on both / holds on one and was not shown on the other / holds on one and was not judged on the other / is refuted on one and holds on the other / is refuted, and holds on neither / was not shown on either}}."

### L5
**Where:** PAPER_ENDINGS.md L65 (P3), against L45

**Problem:** Exact words: "In C, D1 and D2 its last sentence, \"Part of the error is shared between the lines\", begins with \"On photos seen before,\"." After a refutation the last words of the paper would say that the error is shared after all. L45 forbids exactly that. The sentence is also not true in general: on DIODE with the camera c_place is −.52 [−.78, −.15]. The new P3 from D61 names the sets, but it still ends on exposed photos where the lines agree.

**Fix:** "In A to D2 the paper ends before this sentence, and before its longer version from review point 7 ('On photos seen before, the errors of the two lines rise and fall together ...'). Both are deleted. The numbers stand in Table 4."

### L6
**Where:** PAPER_ENDINGS.md L96 (title C) and L110 (title D1)

**Problem:** Title C, "Shared Size Error in Metric Depth Models: Refuted on {{SET_R}}, Present on {{SET_X}}", is false if only half 2 is refuted. Then the lines may agree strongly from place to place, as on KITTI (c_place .69). Title D1, "A Refuted Claim about Shared Errors", does not say whose claim. The next lines of the abstract say that models "are known to fail on the same benchmark photos", so a tired reader believes that finding is refuted.

**Fix:** C: "Our Claim about Shared Size Error in Metric Depth Models: Refuted on {{SET_R}}, Held Only on {{SET_X}}". D1: "Our Claim about Shared Size Error in Metric Depth Models Is Refuted at New Places, and Two Suggested Controls".

### L7
**Where:** PAPER_ENDINGS.md L52 (P1, all endings A to D)

**Problem:** Exact words: "with a rule that was fixed before any model saw a photo." P1 never states the claim and never explains c. So "The general claim is refuted" (C, D1), "We could not show it" (D2) and "c = ..." have nothing to refer to. In B to D2 the abstract also never says that the camera is unknown. "Before any model saw a photo" is more than we know, because other people may have used these photos.

**Fix:** Take the new P1 of review point 9 (it has "with the camera unknown") and end it: "with a rule that was fixed before we ran any model on these photos. Our claim was that the lines share part of it on both sets, so that the error of their average lies less far below their pooled error than the 29% expected from unrelated errors with zero mean. The shared part c is 1 for equal errors and about 0 for unrelated ones."

### L8
**Where:** PAPER_ENDINGS.md L36 (HALF)

**Problem:** Exact words: "averaging the two lines gains more than 21% (upper bound of c: {{UP}})". A refutation reads like a success, because 29% is not beside it. Only an upper bound is shown for the refuted set, while the other set gets c with its interval in the same abstract. At c just under .25 the value is 20.9%, so "more than 21%" is not exact.

**Fix:** Half 1: "the two lines share less than a quarter of their size error from place to place (c_place = {{CP}})". Half 2: "the two lines share less than a quarter of their size error overall, so the error of their average lies more than 20.9% below their pooled error, close to the 29% of unrelated errors (c = {{C}})". L41: "20.9% is the cut at c = .25".

### L9
**Where:** PAPER_ENDINGS.md L37 (AGREE), L120, L135

**Problem:** Exact words: "averaging still gains {{GAIN}}%." (1) If c_place is refuted while M1 and M2 hold, the paper says "share less than a quarter from place to place" and "agree from place to place" together. The scoring code drops AGREE there; this file does not. (2) "Not a pass" is written only when it happens in both sets, although the code prints it for every such set. (3) L120 repeats the good half once more: "in both averaging still gains".

**Fix:** Row: "AGREE, for a set where M1 and M2 hold, c_place is not refuted, and M3 fails or c is refuted | 'The lines agree from place to place; their set averages are {{a}} and {{b}}; the root mean square error of their average still lies {{CUT}} below the pooled error. This is not a pass.'" Delete L120 and L135.

### L10
**Where:** PAPER_ENDINGS.md L114 and L122 (D1)

**Problem:** Protocol section 8 asks for the refutation "with the half and the set". The D1 contribution and conclusion name neither, so readers think both halves fell. Instead the conclusion has an optional good-news line: "For a user it means that averaging the two lines still pays". That can be false: with line errors .15 and .08 and a correlation of .1, the cut is 26% but the average is 11% worse than the better line. It also gives 16.5% without the open comparison with the best single model.

**Fix:** L114: "A test, fixed in advance, that refutes our own claim that two model lines share size error from place to place and that averaging them therefore brings less. On {{SET_R}} {{HALF}}." L122: "The general claim is refuted: on {{SET_R}} {{HALF}}. {{On {{SET_Y}} {{HALF}}. / On {{SET_Y}} it was not shown. / On {{SET_Y}} it was not judged.}} [F] What remains is a check on photos that were then new to us: a fixed average of four models had 16.5% [5.2, 27.6] less size error than the model we had named in advance [F], but it is not shown to beat the best single model there (8.1% [−8.2, 21.1]) [P]. We also suggest two controls for a claimed gain in size. [E]"

### L11
**Where:** PAPER_ENDINGS.md L84, L88 to 90, L92 (ending B)

**Problem:** Nothing says that the claim needed both sets, so B reads as "shown, second set pending". L88 gives the good set in a sentence of its own, but protocol section 8 wants the other outcome "in the same sentence". "the same test {{was not shown}}" is wrong in sense. "Open does not mean absent: the upper bounds are in Table 2" leans one way only, and is false for a set that was not read. "Could not be read" hides that models gave no prediction.

**Fix:** Add in L84, L88 and L92 after the sentence with both sets: "The claim needed both sets, so it is not shown." L88 start: "On {{SET_X}}, {{PLACE_X}}, the two lines share part of their size error from place to place, while on {{SET_Y}}, {{PLACE_Y}}, this {{was not shown / was not judged}}." Then the numbers of each set. Replace "Open does not mean absent ..." by "This neither shows nor refutes the claim there." Replace "could not be read" everywhere by "was not judged, because {{n}}% of its places lacked a prediction". L90, add: "One passing set is weak evidence: when we redrew exposed sets as new ones, at least one of the two passed in about {{ODDS}} of 10 runs. [E]" Fill ODDS before registration, from the rerun with 75 truck places.

### L12
**Where:** PAPER_ENDINGS.md L100 and L106 (ending C)

**Problem:** L106, "We expected two ... lines ... to share size error wherever we looked", is not true. The plan itself says that at least one set is refuted in about half of the redraws, and KITTI and RELLIS-3D would refute the claim. "must be measured on the kind of place where they will be used. A number from one benchmark does not carry over" is a general law from two sets. It also names place as the cause, although L104 says the test cannot tell. L100 softens ("in the way we had stated") and says "the claim holds" on one set, although the claim needs both.

**Fix:** L100: "A test, fixed in advance, that refutes our general claim: on {{SET_R}} {{HALF}}. On {{SET_X}} alone all three conditions hold." L106: "We had claimed that two separately developed lines of metric depth models share part of their size error on both sets. The general claim is refuted: on {{SET_R}} {{HALF}}. All three conditions held on {{SET_X}} only (c = {{C}}), and one passing set is weak evidence. [F] The two sets differ in place, camera, range and laser, and the test cannot say which of these matters."

### L13
**Where:** PAPER_ENDINGS.md L71, L75, L78 (ending A)

**Problem:** Protocol section 8 allows the claim only "naming both sets and cameras". Ending A names no camera. Its abstract gives no c and no number of places, though B to D2 do, so a small shared part could pass unseen. L78 says the lines "got the size wrong together". That is close to the banned "same mistakes", and it sounds like all of the error. "Averaging them still helps" has no reference.

**Fix:** L71 and L75: "With the camera unknown, two separately developed lines of open metric-depth models (MoGe and Uni) share part of their size errors from place to place, in sign and size, on both sets: Wanderland (centre cuts of fisheye photos from a handheld scanner, {{N}}, c = {{C}}) and TruckScenes (the two front cameras of a truck, {{N}}, c = {{C}}). The root mean square error of their average therefore lies only {{CUT}} (Wanderland) and {{CUT}} (TruckScenes) below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean. This does not say that averaging beats the better line. [F]" L78 start: "At new places of two kinds, with the camera unknown, two separately developed lines of metric depth models shared part of their size errors from place to place (c = {{C}} and {{C}}). The error of their average lay {{CUT}} and {{CUT}} below their pooled error, not 29%."

### L14
**Where:** PAPER_ENDINGS.md L128 and L132 (D2), with L13

**Problem:** By the key, a pair such as "open + not read" or "not read + not read" goes to D2. D2 has no words for a set that was not read. Its text would then say "neither set met the conditions, and neither refuted the claim" about a set that was never judged. The author would have to invent a sentence after the run.

**Fix:** L128: "We could not show this. {{Per set, Wanderland first: 'On {{SET}} ({{N}}) c is {{C}}, which neither meets our conditions nor refutes the claim.' / '{{SET}} was not judged, because {{n}}% of its places lacked a prediction.'}} [F]" L132: "The claim was not shown. {{Per set, Wanderland first: 'On {{SET}}, {{PLACE}}, c is {{C}}, c_place {{CP}}, the rank correlation {{RK}}. {{SHORT}} {{AGREE or OFFSET}} This neither shows nor refutes the claim there.' / 'On {{SET}}, {{PLACE}}, the claim was not judged. {{SHORT}}'}} [F] (Table 2)"

### L15
**Where:** PAPER_ENDINGS.md L20 and L139 to 156 (ending E)

**Problem:** (1) If a set has too few places, only 5.2 changes. Title ("a Ruler That Was Not Good Enough"), abstract, contribution ("It stopped ours") and conclusion ("because our ruler was not exact enough") would then be false. (2) The third stop, fewer than 20 ruler places (protocol section 5), is missing. (3) .025 is a limit on an upper bound, so "not good enough" says more than we know about other people's lasers. (4) L148, "would have passed on both sets in about 3 of 100 runs", gives only the worst of three odds. (5) "The photos have not been shown to any depth model" is true only of us.

**Fix:** L20: "no run: a ruler bound above .025, the ruler checked at fewer than 20 places, or a set under its minimum of places". New slot WHY, all that apply: "the upper bound of our ruler error was {{TAU}} on {{SET_R}} (measured value {{VALUE}}), and we had set .025 as the limit" / "we could check the ruler at only {{n}} separate places of {{SET_R}}, and we had set 20 as the minimum" / "after the depth checks {{SET_R}} had {{N}} separate {{groups / map cells}}, and we had set {{60 / 30}} as the minimum". Title: "Do Metric Depth Models Share Size Error at New Places? A Planned Test We Did Not Run, Seven Benchmarks, and Two Suggested Controls". Abstract from "We planned": "We planned a test on two new sets with laser depth, with rules fixed in advance. We did not run it: {{WHY}}. We have shown these photos to no depth model, and the question stays open at new places." Then the seven-benchmarks sentence. Contribution 1: "A plan, fixed in advance, for testing this at new places, and a check of the depth ruler that uses no depth model. We did not run the test: {{WHY}}." Conclusion start: "We could not test at new places whether two lines of metric depth models share size error: {{WHY}}." L148 odds: "With exposed sets redrawn as new ones, both sets passed in about 20, 10 and 3 of 100 runs at bounds of .02, .025 and .03, so the test was hard to pass even within the limit. [E]" (update after the rerun). Add: "P2, contributions 2 to 4 and P3 also stand in E."

### L16
**Where:** PAPER_ENDINGS.md L27

**Problem:** Exact words: "endings A to D stay, and 5.2 begins with: \"One ruler bound was {{TAU}}, above the limit ...\"". Our own stop rule would have been overridden, but someone who reads only the abstract still reads "with a rule that was fixed". Two bounds above the limit are not covered either.

**Fix:** "Endings A to D stay. The abstract (right after P1), the end of 3.4 and the start of 5.2 then say: '{{One ruler bound was / Both ruler bounds were}} {{TAU}}, above the limit of .025 that we had set. We ran the test anyway. This was decided on {{DATE}}, before we ran any depth model on these photos.'"

## Should fix
### Ls1
**Where:** PAPER_ENDINGS.md L69, L82, L126 (titles A, B, D2)

**Problem:** A, "Share Size Errors from Place to Place", reads as a law about all of the error. B, "Open on {{SET_Y}}", sounds as if that set was not tested yet, and is wrong for a set that was not read. D2, "A Test That Could Not Show It", blames the test alone.

**Fix:** A: "Two Lines of Metric Depth Models Share Part of Their Size Error: A Test on Wanderland and TruckScenes". B: "How Much Size Error Do Two Lines of Metric Depth Models Share? Shown on {{SET_X}}, {{Not Shown / Not Judged}} on {{SET_Y}}". D2: "Do Metric Depth Models Share Size Error? A Test at New Places That Neither Showed nor Refuted It, and Two Suggested Controls". If a set was not judged, the D2 title says "Did Not Show" instead of "Neither Showed nor Refuted".

### Ls2
**Where:** PAPER_ENDINGS.md L44 and L58

**Problem:** "a refuted set comes first" fixes the order only in C and in D1 with one refuted set. In A, D2 and D1 with two refuted sets the author can put the nicer set first. L58, "in the order of section 2", is unclear.

**Fix:** L44, add: "Otherwise Wanderland comes first, except in B, where the set that holds comes first in the text." L58: "Table 2 always has Wanderland first."

### Ls3
**Where:** PAPER_ENDINGS.md L31 to L39

**Problem:** "if it applies" can be read as "may be left out". An author would print OFFSET or AGREE when it helps and drop it when it does not. For a refuted set (L102, L116) only AGREE is offered, although "only M3 holds" can also happen there.

**Fix:** Add under the slot table: "A sentence marked 'if it applies' is printed whenever its condition is true, and never otherwise." In L102 and L116 write "{{AGREE or OFFSET, if it applies}}" for the refuted set too.

### Ls4
**Where:** PAPER_ENDINGS.md L33 and L34

**Problem:** "N | places" leaves the unit open. For Wanderland it could be 168 scenes or 105 capture groups. For trucks the 55 map cells that carry the interval stay hidden. The places also carry no distance range, although bands may be cut before the run.

**Fix:** N: "{{n}} capture groups" for Wanderland, "{{n}} places in {{m}} map cells" for TruckScenes, counted as used. Never scenes or photos. PLACE_X, add at the end: ", {{range left after the cut, today 0.5 to 30 / 2 to 80}} m", plus the camera words of ending A.

### Ls5
**Where:** PAPER_ENDINGS.md L39 (SHORT)

**Problem:** "The lower bound of ... was {{value}}, and .15 was needed." With two digits .148 prints as ".15", so a failed mark looks like a pass. The same happens at .25. The scoring code prints two digits.

**Fix:** Add: "A bound within .005 of .15 or .25 is printed with three digits."

### Ls6
**Where:** PAPER_ENDINGS.md L60 to L63 (Table 2 and its note)

**Problem:** The result column has no fixed words. The note "the mark(s) … change to …" can rescue a failed set right under the table. Missing: the average against each line alone (new in protocol section 9), trucks without 40 to 80 m ("say so if this changes a mark"), and places left out.

**Fix:** Result column: only "holds", "refuted, half 1 / half 2 / both halves", "not shown", "not judged". Note: "With the true camera, c is {{C}} and {{C}}. On the wide originals {{no mark changes / mark(s) … would change}}; on trucks without 40 to 80 m {{the same two fillings}}. None of this changes the result. The root mean square error of the average is {{…}} and {{…}}% lower than that of the MoGe line alone, and {{…}} and {{…}}% lower than that of the Uni line alone (with 95% intervals; a minus sign means higher). {{n}} and {{n}} listed places had no prediction and are left out."

### Ls7
**Where:** PAPER_ENDINGS.md L104, and D1 (L116 to 117)

**Problem:** "On {{SET_R}} the three conditions hold as well, because c lies between .15 and .25." The reason is wrong if c_place is the refuted value. D1 has no such sentence, although a refuted set can hold all marks there too.

**Fix:** In C and D1: "{{If all marks also hold on a refuted set: 'On {{SET_R}} the three conditions hold as well, because all of the interval of {{c / c_place / both}} lies between .15 and .25. By our rule the refutation counts.'}}" In D1 also print "c is {{C}}, c_place {{CP}}, the rank correlation {{RK}}" for each set that was judged.

### Ls8
**Where:** PAPER_ENDINGS.md L118 (D1)

**Problem:** "We had written the claim after seeing exposed photos. New places did not bear it out." This suggests that the exposed photos supported the claim. Two of the ten sets already spoke against it.

**Fix:** "We had written the claim after seeing exposed photos, although two of those ten sets, KITTI and RELLIS-3D, would have refuted it. [E] New places refuted it too."

### Ls9
**Where:** PAPER_ENDINGS.md L133 (D2)

**Problem:** "The sets had {{N}} and {{N}} places and ruler bounds of {{TAU}} and {{TAU}}." At this spot it is a hidden excuse (too few places, poor ruler), although L46 forbids reasons.

**Fix:** Delete the sentence. N stands in Table 2 and the ruler bounds in section 3.4. Keep: "The question stays open."

### Ls10
**Where:** PAPER_ENDINGS.md, missing (protocol section 10)

**Problem:** A candidate method may be scored in the same run. No ending has a word for it. After a refutation the author could turn the paper into a paper about that method.

**Fix:** Add to section 2: "If a candidate method is scored in the same run, its wording for pass and fail is added here before the run. Otherwise it is named only in the supplement."

### Ls11
**Where:** PAPER_ENDINGS.md L3

**Problem:** "To be committed before any depth model sees a fresh photo" does not say which version counts. The file must still change (D61), so a later edit could pass unseen.

**Fix:** Add: "The version in the commit that registers the plan is frozen. Section 4.2 of the paper prints that commit, and any later change is listed in the paper."

## Checked and fine
- The key is complete. Every pair of the four words (holds, open, refuted, not read) leads to exactly one ending.
- The order "not read, refuted, holds, open" matches the scoring code. For a set that is not read, the code computes nothing.
- Refutation comes first and counts even if all marks hold, as in protocol sections 7 and 8.
- 1 − √(1.25/2) = .209 is right. c = 0, .15 and .50 give 29, 24 and 13%.
- 16.5% [5.2, 27.6] and 8.1% [−8.2, 21.1] match rows N043 and N051 of NUMBERS.md.
- The rules "both sets get the same numbers in the same table", "open is never no" and the list of unused words are good. My points only close what they leave open.
- D61 already accepts part of four of my points, but PAPER_ENDINGS.md does not have them yet: the reference for the cut, deleting "still pays" in L122, the last sentence of P3, and "the claim needed both sets" in B. New here is what remains open after D61, for example the missing interval for the cut and the new P3 still ending on exposed photos.

## Not checked
- The repo moved while I read (ac58916 to ca96229, D61). I used the new protocol text. PAPER_ENDINGS.md and PAPER_DRAFT.md were unchanged. If the driver revises them now, line numbers may shift.
- I read PAPER_DRAFT_REVIEW.md with its longest paragraphs cut off, so a point there may already cover one of mine.
- I did not run the scoring code or recompute the odds (20, 10 and 3 of 100; 7 of 10). They were made with 78 truck places and must be rerun with 75 before printing.
- I did not recompute c, c_place or the comparison with the better line. I took them from CLAIM2_RULING.md and the lead's stored output. My example with .15 and .08 is made-up arithmetic.
- I did not check outside papers, the ruler scripts or D1 to D45.
- I opened no photo, laser or depth file, did not use the cluster, and changed no repo file or git state.

