# Review of the proposal "does the laser lie on the photo?"
2026-12-24, one reviewer who wrote none of it. Reviewed: `PROPOSAL.md` (sha256 b124a054...), `proto.py`, `ODDS.md`, `code/x6_odds.py` (sha256 db50062a...). Only this file was written. No fresh photo, laser file, mask, table or drawing was opened.
**[M]** measured by me on made-up scenes, **[Q]** quoted, **[C]** calculated, **[G]** guessed.

## Answer
**The proposal is not ready for the owner. The odds program is ready.**

- **The idea works for what it was built for.** A laser 25 cm off, or of another place, gets a wrong yes in 0 to 3% of my photos.
- **It misses the fault that we know on foot.** The 6.6 cm fault gets a yes in 96% of photos. Part (b) does not show it either. The page says that the ruler error has to catch it.
- **It stops a right truck set nearly always in my scenes** (.96 of runs). Table 2 of the proposal says .00 to .44.
- **Two sentences make the plan easier** (A6, A7), and one rule that is being broken is not named.
- **There is a simpler and sharper alarm:** the average move that today's fit already finds and nobody reads.

If the owner stops the main test, as the lead advises, none of this is urgent.

## Must be changed before the owner reads it
**1. The last sentence on the page is wrong.** It says: "The faults we now know of are 4 to 6 cm. It would mostly not notice those; the ruler error has to catch them."

| Known fault (sizes from `OWNER_PAGE.md`, D112) | New question says yes | Truth is off by | Part (b) says |
|---|---|---|---|
| Foot, 6.6 cm slanted | .96 of photos | **.034** (.008 with a right laser) | **.009** (.008 with a right laser) |
| Trucks, 4.4 cm too low | .77 (.82 with a right laser) | .011 (.002) | .015 (.011 with a right laser) |
| Trucks, photo 20 ms late at 14 m/s (28 cm) | **.03** | .012 | .020 |

All [M], ln depth, root mean square over photos. The yes column rests on about 170 photos (trucks) and 372 (foot), the other two on 72 and 96.
- **Foot: neither check sees it.** From (b) alone the bound would be about .011 [C], so the run would be allowed with a truth that is .03 off.
- **Trucks: the page leaves out the third known fault,** the photo that is up to 30 ms late. The new question does notice that one. With half of the scenes 28 cm late, the set stopped in every run.
- For trucks D117 already says that part (b) does not see the 4.4 cm.
- "A harmless 4 cm" does not fit `OWNER_PAGE.md`, where 6 cm on foot is 2 to 3.5% against a limit of 2.5%. It is harmless only if every photo is off in another direction.
- The same claim stands in table C ("errors that parts (b) and τ can handle").

**2. The false stops on trucks are understated.** The only truck world without false stops ("cluttered") has a laser of about 109,000 points per photo in random directions. The ring pattern in the project's own notes gives about 20,000 [M]. The two worlds with rings gave .28 and .29 to .44.

| My trucks, ring laser | Right laser, set stops | All photos off by 2 cm and .1° |
|---|---|---|
| street with cars | .54 | .63 |
| open road | 1.00 | .99 |
| yard with containers | 1.00 | 1.00 |
| mixed | **.96** (.81 with a 15% limit) | **.99** |

- The dense laser is part of the cause: in 30 of my scenes a right laser got a yes in 47 of 56 photos with rings and in 54 of 57 with 110,000 random points.
- On foot I found no false stop at all (0 of 400 runs), also at night, with blur and at 380 pixels.
- **Text for the page:** "On trucks a right laser was stopped in 0 to 96% of made-up runs, in 28% or more wherever the laser was made in rings, as our notes describe the real one. On foot in 0 to 61%." "Where photos show few outlines" is not the whole reason.

**3. A7 can undo the dry run.** Its last sentence says: "Whether the laser lies on the photos of a set is decided later, by the question before the fit on all its ruler photos."
- Two readers said "wrong" for 7 of 9 real photos (D102). This sentence lets somebody say that the later question decides instead.
- That question is known to say yes to the walking fault. The present dry-run check, with the two new moves, says no to it in .88 of photos [M].
- **Strike the sentence,** or write: "A reader's 'wrong' in the dry run keeps its effect, whatever the later question says."

**4. The page does not say that a rule is lifted.** Section 5 of the plan: "After the dry run ... No limit, filter width, band edge or rule may change." The dry run has taken place, and the faults and their sizes are known.
- The owner may lift this rule for a stricter one, but must be asked in these words.
- A11 must say "added after the dry run, when the faults of D112 and D117 were known", not only "before any ruler number existed".

**5. A6 is an easing and is not named as one.** Today a third set may *join* and must then pass *too* (section 3). `audit_silent/oneset.md` says it: nothing allows a set to *replace* another. A6 allows this after a stop, for "a corrected or another set", as often as time permits.
- The kind of place nearly decides the result (`after_misfit/review_fairness.md`). So whoever picks the new set picks the odds after seeing data.
- **If the owner wants it, A6 needs:** the order of sets written before the misfit, and no other; corrections only from the makers, not fitted by us and not told our numbers; one try per set; every stop printed in the paper; a line "Easier" in section 11.
- The real question for decision 3 is this one. "Do not test one set alone" is already the plan.

## How often it is right: my own scenes [M]
Own ray caster: 7 kinds of place, 75 different worlds, 247 scenes counting the light and the small photos, 650 photos. Turned boxes, posts, slat fences, leaves, painted fronts, moved cars with a mask; day, shake and night. The answers come from the scores of `proto.py` itself.

| Laser is | Foot, yes | Trucks, yes |
|---|---|---|
| right | .99 | .82 |
| 2 cm, .1° off / 4 cm, .2° off | .98 / .96 | .76 / .74 |
| 10 cm side / down / ahead | .01 / .21 / .78 | .08 / .30 / .53 |
| 15 cm side / down / ahead | .00 / .08 / .05 | .03 / .12 / .05 |
| 25 cm side / down / ahead | .00 / .02 / .00 | .00 / .03 / .02 |
| of another place | .01 | .00 |

- Light matters little for a right laser: foot .98 to 1.00, trucks .85 by day, .82 with shake, .79 at night. Small photos (380 pixels) give the same as large ones.
- Trucks in the street: .88 with moved cars masked, .97 without a mask, because the mask takes outlines away.

| Set on foot (real numbers of scenes per place) | Stops |
|---|---|
| right; all 4 cm and .2° off; **the known 6.6 cm fault** | .00; .00; **.01** |
| 1 place / 2 places 25 cm down | .07 / .84 (proposal: 1.00 in all worlds) |
| 2 places 25 cm ahead | 1.00 |
| 1 place with another laser | .41 |
| every place 10 cm down, or ahead | 1.00 |

For trucks such a table says little, since right sets stop too.

## A simpler rule that does more
**Read the move that the fit finds.** It is already stored with each photo (`fit` in the notes) and never read. Averages over places [M]:

| | Fitted shift: side, down, ahead (cm) | Chance error of the average |
|---|---|---|
| Foot, right laser | +.1, .0, +.1 | .1 or less |
| Foot, known fault (right answer -2.7, +4.1, +4.4) | **-2.6, +4.0, +4.2** | .1 or less |
| Trucks, right laser | +.2, -.1, .0 | .5 or less |
| Trucks, 4.4 cm too low | +.2, **-2.7**, .0 and .05° | .5 or less |
| Trucks, 20 ms late | time +11 to +13 ms, ahead -2.0 | |

- **Why (b) hides what the fit knows:** (b) is the median change over cells, and it lags behind the change of the photo's median. On foot the fault moved the truth by .024 and (b) by .010. Laser noise then pushed (b) the other way by .007, down to nearly 0.
- **Beyond the box** (15 cm and more) the fit can no longer reach the right place by its design; I did not measure how it fails there. The outline question is strong there, so the two should fill each other's gap.
- **The same idea with the outline scores:** add the score curves of all ruler photos, each truck camera apart, and ask where the best common place lies. A right laser never stopped a set (0 of 200 runs, both sets). 4.4 cm low, 6.6 cm slanted, 10 cm down and 10 cm ahead always did (limit here: 2.5 cm to the side or down, 5 cm ahead).

**Suggested rule, for the owner like any other:**
1. **Common fault:** no run if the average fitted move of a truck camera, of a lens set or of a whole set is over a limit. Print it with the ruler error.
2. **Single places:** no run if more than 1 ruler place has no photo that says yes (as proposed).
3. **The 10% share** may then go. It causes most of the false stops on trucks (.96 with it, .43 without). It is needed only if one photo of three is wrong everywhere on foot; averaging first, middle and last photos apart would cover that (not tested).

The limit must come from the harm in made-up scenes. Everybody who read D112 or D117, me included, knows the real sizes, so the page must say so. Rule 2 alone still stops .43 of right truck sets, mostly in the yard with few outlines (7 of the 9 places without a yes).

## Smaller points
- **Empty data mean GO.** `stops()` lets an empty table pass (share "nan", no reason to stop). Places whose photos all lost their truth vanish: 20 of 31 places left, still GO. Give it the list of expected places, add both as tests to part E, and say in A3 how such places count.
- **Scored photos get the same question but a weaker limit.** One truck camera wrong at all 75 places: GO. The page should say so, or the share should count there too.
- **10% does not follow from the harm either:** .10 x root(.10) is .032, above .03. 9% follows. So "it follows from the harm and 15% does not" is not a reason.
- **"What stays: the trial on four scenes"** is not quite true: A7 adds two moves and a line to it.
- **Readers:** say what happens if a reader sees that the laser is off for another reason. Order 3 and 4 of the plan ("nobody looks at a photo", "nobody opens them") must change with A5.
- **A2** "The question before the fit stops those": better "is meant to stop those". At 10 cm ahead most photos pass.
- **Page:** 747 words, clear and well ordered. "7,780 places" can go. The three decisions are the owner's. Missing are the lifted rule (point 4), the replacement set (point 5) and the closing date as a blank to fill in.

## What I checked and found right
- `proto.py`: 18 of 18 and 15 of 15, 13 s. It changes nothing.
- I recounted most answers of table G1 from the stored files: they agree. Nothing in the files or notes suggests that a scene was left out.
- Calculated numbers: .46, 18 of 20 drawings (2 in 10,000), readers 1% and 20%, up to 9% of groups, .020, .020 and .022.
- The rule can only stop the run (apart from points 3 and 5). The second change of the rule is told openly.

## The odds program: ready
- **Old settings give the old text, byte for byte** (10 runs at four taus; 6 runs with four different taus and the old counts typed in).
- **The new numbers follow from the text** [C]: trucks (.72 + 0 + 0)/3, foot (1.00 + .98 + .90 + .78 + .23 + 0 + 0)/7. Together .133; one or both .66; refuted .68. Without FIORD .12, .63 and .68. My own 60 runs gave .15 (+-.01) and .68.
- Counts from a slots file work; wrong counts, unknown options and impossible cells stop it.
- Placing FIORD on foot is reasoned from camera and places, and both versions are printed.
- **To do for the lead:** runbook step 7 needs `counts=`, and section 11 still has the old odds. `ODDS.md` names both.

## Limits of this review
- My scenes are simple too. My truck yard is harsh: 7% of truck photos have under 50 outlines, all of them there. Real photos may lie between the proposer's worlds and mine.
- 30 to 31 scenes per kind of place, but only 10 to 11 different ones, each in three lights. Chances for a set are good to about .1 to .2 [G].
- My walking laser has 1.2 cm of noise. With less noise (b) would show a little more of the fault, about .010 of .024.
- Part (b) and the fitted moves were measured on 36 to 48 scenes. I did not run the whole chain up to τ.
- I read D112, D117, `OWNER_PAGE.md` and parts of two reviews in `after_misfit/`, but nothing in `fault_hunt/`.
- **Slips:** for some minutes three or four of my processes ran instead of two, and two runs took about 100 seconds.
- Scripts and stored scores: `/private/tmp/claude-501/s/926784174036/scratchpad/rev_ruler` (`w.py` worlds, `run.py`, `ana.py`, `setsim.py`, `simple.py`, `pool.py`, `b.py`, `move.py`, `dense.py`). A scratch folder; copy it if it is to be kept.

## After the review
2026-12-24, by the proposer's side; written after I had tested each point. Nobody has checked this part. All numbers are **measured on made-up scenes** unless marked (q) quoted. Tables: `PROPOSAL.md`, part G.

**In short:** all five blocking points hold. The check that I had recommended did not work well enough, and the owner's page now says so. Looking for the reason behind point 1, I found a fault in part (b) itself: it is read the wrong way round.

| Point | Done or rejected | Why |
|---|---|---|
| **1. Last sentence of the page is wrong** | **Done.** The page has a table of the three known faults | Confirmed on fresh scenes: true .034, (b) .009. |
| 1a. The cause: "(b) lags behind" | **Not taken over** | The fit finds the shift. But (b) compares the fitted cloud with the filed one at the fitted cloud's cells; a score sees the filed cloud's cells. With the known fault two errors then cancel instead of adding. Read at the truth's own cells, the same fit gives .028. This held in all six groups of scenes that I tried |
| 1b. "On foot neither check sees it" | **Softened** | True in all made-up scenes. But on the two opened walking photos that could be asked, today's (b) read .034 and .026 (q, `after_misfit/size.md`). So: not reliable, rather than blind |
| **2. False stops on trucks understated** | **Done.** Rule changed, new numbers on the page | Confirmed: my rule stopped .99 of right sets in the reviewer's scenes. The 9% rule is now for foot only. Trucks still stop falsely in 0 to .56 of draws, through the "2 places" rule; the page says so |
| **3. A7 can undo the dry run** | **Done** | The sentence is struck. New: "A reader's 'wrong' keeps its effect, whatever this or a later question says." |
| **4. The lifted rule is not named** | **Done** | The page asks for it in these words; A11 says when the faults were known |
| **5. A6 is an easing** | **Done, and further than asked** | An easier rule may not be proposed at all. The clause about another set is gone, not only fenced in |
| A limit on the average fitted move | **Rejected as a rule, kept as a printed line** | Its limit in cm would be chosen by people who know the real sizes. The second reading of (b) finds the same fault with the plan's own .025: it stopped 300 of 300 made-up sets with the known fault and 0 of 600 right ones |
| Drop the 10% share | **Done for trucks, kept for foot** at 9% | On foot it is the only rule that sees a third of the photos wrong by chance: 1.00 with it, .17 to .79 without |
| Judge first, middle and last photo apart | **Done** as "more than half of one camera or position" | It never stopped a right set, and always one with one camera or position 25 cm off |
| Empty data mean GO | **Done** in `proto.py`, with tests | Confirmed. `stops()` now gets the list of expected places, needs 20 that can be asked, and refuses unknown places |
| Scored photos have a weaker limit | **Done** | Confirmed: one camera wrong at all 75 places was GO. It is now a STOP. A few bad scored truck places are only printed, because 3 of 75 stopped right sets in up to .96 of draws. The page says so |
| 10% does not follow from the harm | **Done:** 9% | .10 x root(.10) = .032 |
| 2 places 25 cm down: .84, not 1.00 | **Done** | .86 in my draws |
| "What stays" | **Done** | The two test shifts and the new line are named |
| Reader sees another misfit; order 3 and 4 | **Done** in A5 | Everything halts before τ, and the owner is asked |
| A2 "stops those" | **Done:** "is meant to stop those" | |
| "7,780 places" on the page | **Done:** only in A3 now | |
| Closing date as a blank | **Not needed** | It belonged to the clause that is gone |
| Odds: runbook step 7, section 11 | **Nothing changed** | `ODDS.md` names both for the lead. `ODDS.md` and `x6_odds.py` are as you reviewed them |

**What is still weak:** the second reading was found by one person who knew the real fault. The truck rules were loosened against my first version after I saw the false stops, and tested on the same scenes. Real photos may have more or fewer useful outlines than any of these worlds.

**Slips:** one script took 97 seconds. For short moments a third small process ran beside two. I read about the first 600 characters of `fault_hunt/readers.json` (text answers, no drawing) and used nothing of it.
