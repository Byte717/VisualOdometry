# Proposal: a ruler check that can say "badly wrong"
2026-12-24, second version, repaired after `REVIEW.md`. The lead did not pass the first one (D121). Nothing was changed in the plan or in the code of the run, and no fresh photo, laser file, mask, table or drawing was opened. Numbers are **measured on made-up scenes** unless marked (q) quoted or (e) estimated.

# PART 1. For the owner
**When this matters.** The lead advises to stop the main test (`OWNER_PAGE.md`). If you do, there is nothing to decide here. Otherwise please decide before any ruler number is made.

**You would lift a rule.** Your plan says that no rule may change after the dry run. The dry run is over, and we know its faults and their sizes. A yes to 1, 2 or 3 lifts that rule once, for a stricter one.

## What is wrong
A misplaced laser makes all models look wrong in the same way, like a shared mistake. So we first measure how wrong the laser is. This check has two holes:
- **Far off** (over about 15 cm): it finds a wrong place nearby and reports a small error.
- **A little off:** it compares the wrong way round. Example: laser 6.6 cm off on foot, truth off by 3.4%, check says .9%, limit 2.5%. The run would be allowed.

**My first version did not work well enough.** It closed only the first hole, missed the known fault on foot, and stopped a right truck laser in nearly all runs of the reviewer's scenes.

| Known fault (sizes q) | Question of decision 2 | Check today | With decision 1 |
|---|---|---|---|
| Foot, 6.6 cm | misses it | misses it* | **stops the run** |
| Trucks, 4.4 cm too low | misses it | allows it, rightly: truth off by about 1% | the same |
| Trucks, photo 20 ms late | **stops the run** | sees it, stops some runs; truth off by up to 2% | the same |

*On the two opened walking photos that could be asked it did see it (3.4 and 2.6%, q). So it is not reliable.

## Decision 1. Read the check the other way round as well?
**I recommend yes.** The larger of the two results counts, against the limit you already have.
- **Reason:** the known fault on foot then stopped all 300 made-up runs, before none. A right laser was never stopped (600 runs).
- **Strongest reason against:** I found this while testing with the known fault, and nobody has checked it. But it brings no new limit. If most walking scenes have the fault, it ends the test, and rightly.

## Decision 2. Ask first: does the laser lie on this photo at all?
**I recommend yes, as a coarse alarm.** A photo says yes if the laser's outlines fit better at the filed place than 20 to 40 cm or 2 to 4 degrees away. No run if more than one ruler place has no yes, if one place's laser fits nowhere, or if more than half of the photos of one camera say no. On foot also if more than 9% say no.
- **Reason:** a laser 25 cm off, or of another place, got a wrong yes in 0 to 3% of photos.
- **False stops with a right laser:** trucks 0, 45 and 56% of sets in three made-up worlds with a ring laser like the real one, 0 with a denser one; foot 0, 0, 0, 24 and 66% in five.
- **Scored photos** get the question too. On trucks only "more than half" stops there; a few misplaced places are just printed.
- **Strongest reason against:** it may well stop a good test. But a false stop only costs the result; a missed fault may print a false claim.

## Decision 3. Should two people look at the drawings of all ruler photos?
**I recommend yes.** These photos are never scored. They look, apart, for people whom only the laser caught, and for mirror images in wet roads. One such group of 31 on foot, or more than 2 of 26 truck places, means no run. If they see the laser beside the things, everything halts and you are asked.
- **Reason (q):** such people in 5 of 104 groups let a false claim pass in 11% of runs.
- **False stops:** not measured; about 1% if a reader wrongly marks 1 group in 100, 20% at 5 in 100 (e).
- **Strongest reason against:** finding none in 31 groups still allows up to 9% of all groups (q).

## Decision 4. If one set fails, does the whole test end?
**I recommend yes.** The good set stays closed; the plan already forbids running it alone. Another set in its place would be an easier rule, so I do not propose it.
- **Strongest reason against:** the trucks alone could honestly refute the claim.

## What stays, and what nobody sees
The claim, marks, limits (.03 and .025) and the one look at the ruler error stay. The trial on four scenes gets two more test shifts and one more line. Not seen by any check: a wrong scale of the laser, errors along the line of sight, one bad place in a set.

---

# PART 2. For the lead
## A. Sentences for PROTOCOL.md
Letters in brackets: the decision that each sentence needs. **All of them lift "No limit, filter width, band edge or rule may change" (section 5, dry run); none may be used without the owner's yes to exactly that.**

**A1 [1, 2], section 5, first paragraph.** Replace "Only part (a), which needs nothing but the laser, is also read from the scored photos. There it can only raise τ." by:
> Two things are also read from the scored photos, both without a depth model: part (a), which needs nothing but the laser and can only raise τ, and the question before the fit, which can only stop the run.

**A2 [1], section 5 (b).** Replace "the cloud is shifted, turned and timed to fit photo edges best." by:
> the cloud is shifted, turned and timed to fit photo edges best, searched near the given place: soft limits of 15 cm along each axis, .6 degrees about each axis and 30 ms, and a very small pull to zero. So (b) measures small misplacements and cannot report a large one; the question before the fit is meant to stop those. (b) is read in two ways, always at the same pixel: the nearest points of the fitted cloud against the filed cloud, and the truth's own cells against the fitted cloud. The second is the error that a score sees. τ is computed with each, and the larger one counts, for τ_total, for τ_place and in every band. A run that the first reading alone, with its own cut bands, does not allow is not allowed either.

**A3 [2], section 5, new paragraph before "Cells and masks".**
> **The question before the fit: does the laser lie on this photo?** It is asked of every ruler, motorway and scored photo that has truth, at the given place, before (b). The score of a place is the mean, over the laser's outlines, of how strongly a photo edge of the same direction lies there (`edge_score`, blur 2 pixels at 800 wide). Outlines on or beside people and vehicles are left out, as in (b).
> *Near places, 33:* the given one; 5 cm in 26 directions (axes and diagonals); .25° both ways about each axis.
> *Far places, 7,780:* shifts of 20, 25, 30 and 40 cm in the 26 directions, each with 69 small corrections (none; 5 cm in 26 directions; .25° both ways about each axis; 5 cm both ways along an axis together with .25° both ways about an axis), if the whole shift is 20 cm or more; turns of 2, 3 and 4° about 26 axes, each with 13 corrections (none; 5 cm both ways along an axis; .25° both ways about an axis); 25 cm in the 26 directions with 1° both ways about each axis.
> *A photo says yes* if the best near place scores at least as high as the best far place (question 1) and at least 1.3 times the mean of the far places (question 2). With under 50 outlines it cannot be asked. It then has no (b) either.
> *Shares* are taken over the photos that can be asked: photos averaged in a scene, scenes in a place, places equal. Exactly at a limit passes.
> *A set stops, before τ is computed,* if for its ruler photos (i) more than 1 place has no photo that says yes, places lost through missing files and places where no photo can be asked included; (ii) at one place with a photo that can be asked none passes question 2; (iii) more than half of the photos of one truck camera, or on foot of the first, the middle or the last photos, say no; (iv) on foot, more than 9% of the photos say no; or (v) the question could be asked at fewer than 20 places.
> For the scored photos (iii), (iv) and (v) hold as well, and on foot (i) with more than 5 of the 104 groups. On trucks the scored places without a yes are counted and printed; they stop nothing.
> A place whose photos all lost their truth has no (b) that the question would have to protect. It is named and printed, not counted as a no. A place that is in no list, or an empty table, stops the program.
> No photo, scene or place is taken out for a no. A reader or a found cause does not turn a no into a yes. Motorway photos are printed only.

**A4 [2, 3], section 5, "No run".** Add after "too many scenes are missing (next paragraph)":
> - the question before the fit stops the set, in its ruler or its scored photos;
> - the readers find passers-by or mirrored points above the limit (paragraph "Readers").

**A5 [3], section 5, new paragraph after "Missing scenes".**
> **Readers.** Before τ is computed, two readers, who do not see each other's answer, look at the laser drawn on every ruler photo. On foot: do person-high laser points cover more than a tenth of the photo where the photo shows nobody? Trucks: do laser points on the road, over more than a tenth of the photo, have the colour of much farther things? If the two differ, a third reader, who does not know their answers, decides. One capture group with such a photo, or more than 2 truck places, means no run. Smaller ones are counted and printed. Nothing is filtered afterwards. If a reader sees the laser beside the things for any other reason, the photo is written down and shown to the third reader; if he sees it too, everything halts before τ, as after a "wrong" in the dry run, and the owner is asked. Before the first real drawing each reader judges 20 made-up ones, 10 of them with a trail, and needs 18 right.

With it, **"Order", step 3:** "nobody looks at a photo or a value" gets the addition "(the readers see drawings of ruler photos in step 4)". **Step 4:** "Nobody opens them" becomes "Nobody opens them; the readers see drawings of ruler photos only, and no value".

**A6 [4], section 5, new paragraph after "Readers".**
> **One set fails.** If one set has no run, neither set is run. The other set stays closed: no model sees it, and nothing is said about how good it looked. A test on one set alone, or with another set in the place of the one that failed, is not part of this plan.

Section 3 ("a third set may join only before registration ... it must then pass too") stays as it is. My first version let another set *replace* a failed one. That was an easing and is gone.

**A7 [2], section 5, dry run.** Replace "(left, right, up, down)" by "(left, right, up, down, ahead, back)". Add a line to the list:
> - the question before the fit (yes, no, or cannot be asked).

After "If only a check says no and no fault is found, this is written down and nothing is changed." add:
> A reader's "wrong" keeps its effect, whatever this or a later question says.

**A8 [1, 2, 3], section 5, order.** Step 3, after "error messages are printed": "The answers to the question before the fit are stored, not printed." Step 4, new last sentences:
> Then the readers' answers are committed. Then the question before the fit is read once, for ruler and scored photos together; its output file has one fixed name and is committed whatever it says. τ is not computed if it says stop.

**A9 [2], section 3.** After "nothing is registered and the owner is asked." add: "The question before the fit has its own limits for scored photos (section 5)."

**A10 [2, 3], section 8, row "No run".** Add: "; the laser did not lie on the photographed things; the laser held passers-by whom the photo does not show, or points mirrored in the road".

**A11 [1 to 4], section 11, new bullet.**
> - **Second reading of (b), question before the fit, readers: added after the dry run, when the faults of D112 and D117 and their sizes were known, and before any ruler number existed.** For this the owner lifted the rule of section 5 that nothing changes after the dry run, on SLOT (date). *Harder:* all three can only stop the run or raise τ. *Second reading:* it was found while testing with the size of the known fault on foot; it brings no new limit. In made-up scenes a cloud 6.6 cm off had a true error of .017 to .034; the first reading let every run pass, the second stopped every run, and a right laser was never stopped. *Question:* a laser 25 cm off or of another place got a yes in 0 to 3% of made-up photos; the known faults on foot (6.6 cm) and in the height of the truck laser (4.4 cm) get a yes in .96 and .77 and are not noticed. A right laser was stopped in 0 to .67 of made-up sets. *Not seen:* a wrong scale, errors along the line of sight, a common shift of about 5 cm (10 cm ahead passes in more than half of the photos), one bad place in a set, a few bad places among the scored truck places. No passer-by among 31 groups still allows up to 9% of the groups.

In the same section replace "On foot τ_total shows a shifted or turned camera, but not a wrong scale" by "On foot τ_total shows, with both readings of (b), a camera shifted by up to about 10 cm or slightly turned; larger errors are left to the question before the fit. A wrong scale shows in neither"; keep the rest.

## B. Sentences for RUNBOOK.md
- **Header [3].** "only step 2 shows drawings" becomes "only step 2 and the readers of step 4 see drawings, never of a scored photo".
- **Step 2 [2].** Nothing changes for a reader's "wrong": **stop, ask the owner.** "Only a check says no and no fault is found: write it down, go on" stays.
- **Step 4a [3], after `missing`, `list`, `hashes`:** "`python $C/x6_truth.py draw <root> $B/ruler_<set> $W/drawings_ruler`, for both ruler sets only. Two readers, apart, answer the question of section 5. Their two lists go into `groups/ruler_readers.csv`; commit."
- **Step 4b [2]:** "`python $C/x6_tau.py gate $B $G > $L/gate 2>&1`, ONCE. `back ruler_gate.json`, commit it whatever it says, `send`. **STOP: no run, `tau` is not started, every slot stays empty; ask the owner.** Drawings of ruler photos may then be opened to look for the cause. No answer is changed."
- **Step 5 [2, 3]:** first sentence: "Only if `ruler_gate.json` says GO and the readers' list is within the limit."
- **Step 7, no decision needed:** `counts=` for `x6_odds.py`, and the old odds in section 11 of the plan: see `ODDS.md`, "For the lead".

## C. Every limit and where it comes from
| Limit | Reason or made-up data |
|---|---|
| second reading of (b) | no new limit: .03 and .025 of the plan |
| 50 outlines | the number that `fit()` already needs |
| near: 5 cm, .25° | errors that belong to (b). The first reading does **not** handle them in every direction (table 1); with the second one it does on foot |
| far from 20 cm on | beyond the 15 cm that (b) can search. An unseen error begins to turn the verdict at 12 to 18 cm on foot (q, `advice_need.md`) |
| small corrections on every far place | without them 25 cm down passed in 11 of 30 cluttered photos that also had a small error; with them in 0 of 60 fresh ones |
| 1.3 × mean | right clouds failed it in 0 of 80 scenes (q, `advice_gate.md`), in 1 of 216 photos of my first worlds and 1 of 542 of the reviewer's; the laser of another place fails it in 35 to 75% of photos on foot and 77 to 97% on trucks |
| 9% on foot | 25 cm hide about .10. A share s of such places hides .10·√s, which is .03 at 9% (e). My first limit, 10%, gives .032 and was not strict enough by its own reason |
| no such share on trucks | a right ring laser gets a no in 18% of the reviewer's photos. There 10% stopped .99 of right sets and 1.00 of wrong ones, so it told nothing |
| half of one camera, or of one position | the gate adviser's rule. It never stopped a right set, and always one with one camera 25 cm off |
| 1 place; 5 of 104 | the plan's own limits for lost places |
| no count for scored truck places | 3 of 75 stopped a right set in 0, 0, .88 and .96 of draws |
| 20 places | the plan's own minimum for the ruler |
| "fits nowhere" at one place | that is another place's laser: truth off by about .3 (q, `tau.md`) |
| a tenth of the photo | below it the score moved by .011 or less (q) |
| 1 of 31 groups | is about 3 of 104 groups; 2 to 5 already matter (q) |
| 2 of 26 truck places | is about 6 of 75. Seven wet places changed no verdict; 15 halved the right refutations (q) |
| 18 of 20 drawings | guessing gets there in 2 of 10,000 tries (computed) |

## D. What the code must do
1. **Second reading.** `parts()` stores for (b) also `change(fitted cloud, r, cells(filed cloud))`, at the distance of the truth's own cells (`readings()` in `proto.py`). `x6_tau.py` gets a second column for (b), as it has two for (c), and takes the larger of all readings. The run is also asked with the first reading alone, with its own cut bands. The average fitted move per camera, position and lens set, already stored under `fit`, is printed with τ, in no bound: it helps to find a cause.
2. **`x6_truth.py`:** take the lines of `fit()` that find and mask the outlines into one function `outlines()`, used by `fit()` and by the question. Add `places()`, `laid()`, `peak()`, `yes()` from `proto.py`. `truth` calls `laid()` for every 65° cut with truth, without points on the truck itself, with the mask of the fit, and stores n, near, far and mean in truth.jsonl. It prints none of them. `dry` gets the two moves and the new line. New command `draw`: `draw()` for ruler photos only; it stops if a scene stands in a scored list.
3. **`x6_tau.py gate`:** `stops()` from `proto.py`, on truth.jsonl, `groups/ruler_missing.csv` **and the lists of expected places**. It writes `ruler_gate.json` once and refuses to overwrite it. It prints GO or STOP with the reasons, the shares, the places without a yes, the places without truth, the photos that cannot be asked, and all this by camera, lens set and stored size. Place names only with a STOP. For scored photos only counts.
4. **`x6_tau.py tau`** refuses to start without that file, with STOP in it, or if its hashes of truth.jsonl and code are not the present ones.
5. Cost: .2 to .5 s of computing per photo up to 816 pixels wide for the question; the second reading is one more `change()`. Not measured at 1,516.

`proto.py` in this folder is a working prototype on made-up scenes. It took 18 s on this Mac, imports `x6_truth.py` and changes nothing.

## E. Made-up tests that must pass
1. The moved code gives the same n, near, far and mean as `proto.py` on its three scenes (to .0001), its 18 photo answers, 6 second readings and 23 set cases (among them: empty table, 19 and 20 places left, a place in no list).
2. **Second reading:** clouds shifted up and back, and down and ahead, on foot: it misses the true error of the photo's median by under .01 each time. The present self-test `t_shift` cannot see the fault: it compares (b) with a "real change" that is read the same wrong way round.
3. `outlines()` returns exactly the outlines `fit()` used before, with and without a mask; the first reading and all old self-tests give the same numbers.
4. Whole chain on a made-up base: right cloud: GO. Two places 25 cm down: STOP, and `tau` refuses. One truck camera of two 25 cm ahead: STOP. One place with another place's laser on trucks: STOP. One place 25 cm off: GO, and it is counted. All places 5 cm up and back on foot: GO, and `tau` says no run.
5. A band that only the second reading cuts, with a rest under .025, while the first reading alone gives no run: no run.
6. A second `gate`, a changed truth.jsonl, a missing gate file, `draw` on a scored scene: each stops.
7. `truth` prints no answer, share or place.
8. The 20 drawings for the readers are made by code with a fixed seed; the key is opened after both have answered.

## F. The lead may decide alone
With a made-up test and a review, because none of it moves a limit:
- how the code is split, file names, memory use, and a faster way with the same numbers;
- the sign of `lean`, in the code and in its made-up world together (D110);
- **to look at:** `parts()` gives `fit()` the cloud with points on the truck itself still in it, while the dry-run check leaves them out (read in the code, effect not measured);
- **to look at:** part (c) also takes the other laser's cells and not the truth's own (read in the code, effect not measured). If it matters, the same second reading would need the owner;
- the counts passed to `x6_odds.py`, and shares printed by camera, lens set and size;
- in `PAPER_ENDINGS.md`, a cause for slot WHY: "at {{n}} of {{N}} places of {{NAME}} the laser did not lie on the photographed things, and we had set {{limit}} as the limit". Ending E also says "We therefore measured it first"; that is false if the run stops at the dry run or at the question.

**Needs the owner:** any other limit, any change of near or far places, taking out a photo, or going on after a STOP.

## G. What was measured
All on made-up scenes, ln depth. "True" is the middle error of a photo's truth, root mean square over photos. "Today" is (b) as the code reads it, "own cells" is the second reading.

**Table 1. The two readings of (b).** Each entry: true / today / own cells.

| Scenes (photos) | right | known fault on foot | same size, opposite way | 5 cm back |
|---|---|---|---|---|
| reviewer's, fresh seeds (72) | .007 / .008 / .008 | .034 / **.009** / .028 | .012 / .025 / .010 | .023 / .004 / .022 |
| third adviser's (42) | .004 / .006 / .006 | .017 / **.005** / .023 | .007 / .019 / .006 | .010 / .004 / .011 |
| `proto.py` (16) | .004 / .004 / .004 | .023 / **.009** / .023 | .008 / .021 / .007 | .018 / .007 / .018 |
| judge's, 12 things (8) | .000 / .002 / .001 | .016 / **.008** / .025 | .014 / .026 / .008 | .006 / .001 / .008 |
| judge's, 32 things (8) | .000 / .002 / .003 | .018 / **.007** / .024 | .015 / .024 / .006 | .014 / .002 / .017 |
| reviewer's, shaken / night / 380 pixels (20 each) | .009 / .008 / .009 | .038 / **.010** / .029 to .030 | not run | not run |

- **Why.** A misplaced cloud makes two errors. One changes its sign with the direction of the shift. The other is always "too near", because near points always win a cell; laser noise adds to it. A score sees their sum in the direction of the known fault. Today's reading turns the first one round and keeps the second, so it sees the difference. In the reviewer's scenes both are about .015 (computed from the averages, -.030 with the known fault and .000 the opposite way), so almost nothing is left.
- **So it is not the fit.** In 20 of the reviewer's photos the fit found the known shift (about -2.6, +4.1, +4.4 cm), and (b) stayed near .006. A perfect fit would give the same.
- Photo by photo the second reading misses the true value by .001 to .010 in the first three rows, today's by .008 to .035. In the judge's squares its worst miss is .018.
- Trucks, true / today / own cells: 4.4 cm too low .011 / .016 / .013 (reviewer's), .012 / .011 / .008 (third adviser's). 28 cm late .017 / .020 / .013 and .019 / .031 / .018 (`proto.py`).
- **25 cm off defeats both:** on foot true .066, today .012, own cells .012. That is why decision 2 exists.

**Table 2. Whole sets through `x6_tau.tau()`** (100 sets each; (a) = .004 and (c) = .003 guessed). Share stopped by the plan's own .025: today / second reading alone / larger of the two.

| Every place has | true error | reviewer's | third adviser's | `proto.py` |
|---|---|---|---|---|
| Foot: right, or 4 cm in random directions | .004 to .015 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Foot: the known fault | .017 to .034 | 0 / 1.00 / **1.00** | 0 / 1.00 / **1.00** | 0 / 1.00 / **1.00** |
| Foot: the same, opposite way | .007 to .011 | 1.00 / 0 / 1.00 | .49 / 0 / .49 | .99 / 0 / .99 |
| Foot: 5 cm back | .010 to .023 | 0 / .98 / .98 | 0 / 0 / 0 | 0 / .14 / .14 |
| Foot: 25 cm down | .002 to .063 | 0 / 0 / 0 | .48 / 0 / .48 | 0 / 0 / 0 |
| Trucks: right | .001 to .002 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Trucks: 4.4 cm too low | .001 to .012 | .04 / 0 / .04 | 0 / 0 / 0 | 0 / 0 / 0 |
| Trucks: 28 cm late | .001 to .018 | .30 / 0 / .30 | 0 / 0 / 0 | 1.00 / .29 / 1.00 |

- **Why both and not only the better one:** in the opposite direction today's reading stops sets that the second would let go. Dropping it would make the plan easier.
- τ_total with the known fault on foot: today .013, .008, .012; second reading .035, .029, .030; true .034, .017, .023. In the third adviser's scenes the stop is therefore stricter than the true error asks for.
- With a right laser the second reading cuts at most .1 more bands per set.

**Table 3. How often the question stops a set** (500 draws, real numbers of scenes per place). First number: ruler photos. Second: scored photos.

| | Trucks: reviewer's rings | third adviser's rings | pairs, rings | dense laser | Foot: reviewer's | cluttered | third adviser's | pairs | poor |
|---|---|---|---|---|---|---|---|---|---|
| scenes behind it | 91 | 24 | 30 | 48 | 124 | 40 | 24 | 40 | 20 |
| **right laser: false stop** | **.56** / 0 | **.45** / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | **.24** / .03 | **.66** / .67 |
| *right laser, my first rule* | *.99 / .96* | *.46 / .88* | *.28 / 0* | *0 / 0* | *0 / 0* | *0 / 0* | *0 / 0* | *.24 / .03* | *.63 / .38* |
| all 4 cm and .2° off | .74 / 0 | 1.00 / .07 | .34 / 0 | 0 / 0 | .02 / 0 | 0 / 0 | .92 / 1.00 | .45 / .33 | 1.00 / 1.00 |
| the known shift (6.6 cm; 4.4 cm) | .55 / 0 | - | - | - | .03 / 0 | - | - | - | - |
| 28 cm late everywhere | 1.00 / 1.00 | - | - | - | | | | | |
| 1 ruler place 25 cm down | .83 | .78 | .02 | .09 | .06 | .01 | 0 | .62 | .91 |
| 2 ruler places 25 cm down | .98 | 1.00 | 1.00 | 1.00 | .86 | 1.00 | 1.00 | 1.00 | 1.00 |
| 6 scored places 25 cm down | **0** | **0** | **0** | **0** | .70 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1 ruler place with another laser | .91 | - | .84 | .88 | .42 | .41 | - | .71 | .92 |
| one camera or position 25 cm down | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |

- On foot the 9% rule makes the scored photos of poor walks stop more often than my first rule did (.67, before .38). That is the price of the stricter rule.
- **On trucks the "2 places" rule tells little** where the laser is made in rings: it stops .45 to .56 of right sets. I keep it because it is the only one that sees single bad places. The "half of a camera" rule never stopped a right set.
- A right ring laser gets a no in 18% of the reviewer's truck photos (170 that could be asked). That is why trucks have no 9% rule.
- For the whole run both sets and both kinds of photos must pass, so the chance of some false stop is higher than any single entry.

**Table 4. Answers per photo.** Share of yes in my first scenes (with those of the advisers) | in the reviewer's own.

| Laser is | Foot | Trucks |
|---|---|---|
| right | 197 of 200 / .99 | 181 of 192 / .82 |
| 4 cm and .2° off | 186 of 202 / .96 | 155 of 192 / .74 |
| the known shift | - / .96 | - / .77 (4.4 cm), .03 (late) |
| 10 cm side; down; ahead | 2; 17; 49 of 84 / .01; .21; .78 | 17; 22; 40 of 72 / .08; .30; .53 |
| 15 cm side; down; ahead | 0; 15; 5 of 60 / .00; .08; .05 | 2; 4; 11 of 48 / .03; .12; .05 |
| 25 cm side; down; ahead | 0 of 84; 2 of 200; 1 of 199 / .00; .02; .00 | 0 of 72; 0 of 192; 1 of 192 / .00; .03; .02 |
| of another place | 1 of 173 / .01 | 0 of 168 / .00 |
| right, a passer-by crosses at 3; 6 m | 23; 24 of 24 | |
| right, road mirrors beyond 10; 20 m | | 21; 23 of 24 |

The last two rows show that the question is blind to these faults. That is why decision 3 exists.

## H. Looked at and not proposed
- **A limit in cm on the average fitted move** (the reviewer's suggestion). It does show the known fault. But no plan sentence gives such a limit, and everybody who could choose one, me included, knows the real sizes. The second reading does the same work with a limit that was fixed before. The average move is printed as a help.
- **Reading (b) with the plan's 10% scatter** (`advice_need.md`). I tried it as the cure: with the known fault it gave .014 for a true .033. It does not cure this fault.
- **15% instead of 9% on foot.** The first version offered it to the owner. It does not follow from the harm, so the offer is gone.
- **A search in a wider box:** right clouds then jump to a wrong place in 4 of 106 photos on foot, and used in τ it cuts a good band in 43% of right sets (q, `advice_wide.md`).
- **A code count of mirrored road points:** tried on a flat road only.

## I. Weak points and how this was made
- **Nobody has checked the second reading.** I found it, explained it and tested it. If it is wanted, somebody else should rebuild it first.
- **I knew the real fault when I found it.** The scenes with the "known fault" use its size. No limit was fitted to it, but the idea came from it.
- **Table 2 gives every place the same fault.** I did not test a set where only some places have it. If the true error of such a set is small, passing is right; near the limit I do not know.
- **On real photos today's reading did see something:** .034 and .026 on the two opened walking photos that could be asked (q, `after_misfit/size.md`). My scenes do not explain this. So real photos may behave differently from all made-up ones.
- How many useful outlines real photos have is not known. The false stops of the question hang on it. They may be near 0 or above one half.
- All worlds are boxes, posts, tiles and bushes. Chances of a set rest on 14 to 124 scenes, so they are good to about .1 to .2 (g).
- The "half" rule was tested by truck camera and by first, middle and last photo, not by lens set.
- A cloud 10 to 20 cm off lies between the two checks. At 10 cm ahead more than half of the photos say yes. The box of (b) stays, so (b) may then report too little. Whole sets at these distances were not run with the second reading.
- (c) was not tested with a second reading: the roof laser is thin, and I had no made-up scenes for it.
- **The set rules have now changed three times,** always on made-up scenes. The 9% and the "half" rule come from the harm and from the gate adviser; leaving out the 9% on trucks and the count on scored trucks was decided after I saw the false stops in table 3, and the same scenes were used to report them.
- `proto.py` was changed while the lead committed the folder (c92497a). That commit holds a half-finished state of it.
- Scripts: `/private/tmp/claude-501/s/926784174036/scratchpad/ruler_repair` (`rep3.py`, `look3.py` table 1; `hard.py`; `jud.py`; `sets.py` table 2; `gates3.py` table 3). A scratch folder; copy them if they are to be kept. The scripts of the first version are in `scripts/`.
