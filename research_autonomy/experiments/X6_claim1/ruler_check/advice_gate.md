# Advice: a gate before part (b)
2026-12-23. One adviser; nobody has checked this. After my main measurements I read part of `advice_need.md`; nothing here rests on it. Made-up scenes only. No fresh photo, laser file, mask, table or drawing was opened; no rule or code was changed. All numbers are **measured** on made-up data unless marked quoted, estimated or guessed.

## Answer
1. **A gate works, if it is asked at the given place and before the fit.** It notices a cloud 25 cm off in 92 to 100% of photos, in every direction, and the laser of another place in 97 to 99%.
2. **"Ahead" is seen badly mainly because the check never tries a move ahead.** Today's dry-run check says yes for 87% (trucks) and 61% (foot) of photos 25 cm off ahead. With the two moves of 30 cm ahead and back added: 0%.
3. **It does not see everything.** 10 cm passes in 11 to 70% by direction, 15 cm ahead in 23%, and one or two bad places in a set can stay under the limit.
4. **Biggest doubt:** how often it says "no" to a right cloud on REAL photos is not known.

## Proposal, for the owner to decide before the ruler step
**The number.** The project's own `edge_score`: the mean of how well the laser's outlines lie on photo edges of the same direction (blur 2 pixels at 800 wide). Same outlines and same mask for people and vehicles as `fit()`. It needs 50 outlines, as now.

**The places.**
| | Places | Count |
|---|---|---:|
| Near | the given place; 5 cm in 26 directions (axes and all diagonals); .25 degrees both ways about each axis | 33 |
| Far | 20, 25, 30, 40 cm in the same 26 directions, each alone and with .25 degrees both ways about each axis; turns of 2, 3, 4 degrees about 26 axes; 25 cm with 1 degree both ways about each axis | 962 |

**A photo says yes if both hold:**
- Question 1: the best near place scores at least as high as the best far place.
- Question 2: the best near place scores at least 1.3 times the mean of the far places. (Is there a peak at all?)

**The set stops before any tau is computed, and the owner is asked, if one of these holds:**
- the share of "no" is above **10%** (photos averaged in a scene, scenes in a place, places equal);
- at any single place no photo passes question 2. This happened in none of 80 scenes with a right cloud or a small error, and with another place's laser in .86 (trucks) and .47 (foot);
- more than half of the photos of one truck camera or of one lens set say no (not simulated).

**No way round it.** No photo or place is dropped for a "no", because dropping lowers tau. A place where no photo can be asked counts as no. Readers may look at the drawings to find the cause, but may not turn a "no" into a yes. The dry-run check stays as it is, with the two moves ahead added; the new dry run also prints this gate.

**Why 10%** (estimated). At 25 cm too low on foot the truth is off by .101 at 2 to 4 m and (b) says .018 (quoted, `tau.md`), so about .10 stays hidden. A share s of such places hides .10 x root(s). That stays under the plan's .03 for a band only up to s = 9%.

## Chance of "yes" per photo
Fresh scenes, made after the rule was fixed: 44 streets (88 photos, two truck cameras) and 38 yards on foot (76 photos, 62 with enough outlines). Every wrong cloud also has a small error of its own (4 cm and .2 degrees on average). With 0 of 88 the true share may be up to 4%, with 0 of 62 up to 6%.

| Right or nearly right cloud | Trucks | Foot |
|---|---|---|
| exactly right | .97 | 1.00 |
| 4 cm and .2 degrees off | .91 | .97 |
| 6 cm and .4 degrees off | .64 | .77 |

| Wrong by | Trucks: 10 cm | 15 | 25 | 40 | Foot: 10 cm | 15 | 25 | 40 |
|---|---|---|---|---|---|---|---|---|
| side | .36 | .11 | .00 | .00 | .11 | .02 | .00 | .00 |
| down or up | .43 | .11 | .05 | .08 | .24 | .10 | .08 | .00 |
| ahead or back | .57 | .23 | .03 | .01 | .70 | .23 | .03 | .00 |
| slanted | .56 | .17 | .00 | .01 | .37 | .10 | .02 | .00 |
| laser of another place | .01 | | | | .03 | | | |
| turn of 1 / 2 degrees | .07 / .01 | | | | .42 / .16 | | | |

- **The judge's scenes** (10 of his open squares): right 10 of 10, small error 10 of 10; 25 cm off 1 of 60; 15 cm ahead 4 of 20; another place 0 of 10.
- **Harder pictures** (first version of the rule; half the contrast, more blur, 3 cm laser noise): right 82 of 82, small error 75 of 83; 25 cm ahead 3 of 50 on trucks, 5 of 30 on foot. With half of the outlines useless a right cloud still gets .92 to .99, with 70% only .46 to .84.

## Chance that the set stops by the share alone (limit 10% / 15%; real numbers of scenes per place)
| Case | Trucks, 26 places | Foot, 31 places |
|---|---|---|
| all exactly right | .01 / .00 | .00 / .00 |
| **all with a small error (4 cm, .2 degrees)** | **.38 / .05** | .00 / .00 |
| all 6 cm and .4 degrees off | 1.00 / 1.00 | .99 / .86 |
| all 10 cm off, any axis | 1.00 / 1.00 | 1.00 / .99 |
| 2 places 25 cm ahead, rest small | .98 / .58 | .26 / .00 |
| 4 places 25 cm ahead, rest small | 1.00 / 1.00 | 1.00 / .45 |

One truck camera 25 cm off everywhere gives a share of about .5, so it stops. The bold row is the price of 10%: trucks with only small errors would stop in 4 of 10 cases. 15% avoids most of that, but overlooks more bad places on foot. I advise 10%, because it follows from the harm.

## How badly is "ahead" seen, and what helps?
| | Trucks: side / down / ahead | Foot |
|---|---|---|
| outlines that 25 cm carries clearly off their edge | .45 / .16 / .11 | .88 / .71 / .48 |
| place found along the axis in one scene, small errors only: 10 cm or more off | .04 / .04 / .17 | .00 / .00 / .05 |

- **Helps: moves ahead in the check.** This is the main cure.
- **Helps: adding scenes, if all share the fault.** The summed score of 5 scenes finds a shared 15 or 25 cm to within 5 cm in at least 98% of draws, ahead too. Print it per camera and lens set, to find a cause. It is no stop rule.
- **Helps a little: adding the photos of one scene.** 15 cm ahead: yes falls from .22 to .12 on trucks, stays .25 on foot. The two truck cameras both look ahead. On foot the three photos help only if the fault lies in the world, not in the camera (reasoning).
- **Does not help:** only the nearer half of the outlines, the half farthest from the centre, or the half that "ahead" moves most. Sizes of things I did not test.
- **Diagonals matter.** With moves along the axes only, a level slanted shift of 25 cm passed in 28% (trucks) and 30% (foot).
- **Do not ask after the fit.** Then 25 cm ahead passed in .83 (trucks) and .60 (foot; 18 and 15 photos): the fit walks part of the way and looks good there.

## What it does not see, and limits
- A wrong scale; passers-by and mirrored points (not tested); a wrong photo time only as a shift ahead (at 14 m/s 18 ms are 25 cm).
- One or two bad places. M2 and the band limits stay the guard there. The box of `fit()` is not repaired either.
- **I changed the rule once.** The first version passed 25 cm too often when small errors were mixed in (down .27 on trucks). I added the small turns to the far places, fixed the rule again, and only then made the scenes of the main tables.
- My scenes are boxes, posts, tables, balls and tiles, with no moving things, no masks and no fit of the time.
- **Cost:** .1 to .2 s of computing per photo, about 15 lines in `parts()`, one stop in `x6_tau.py`, made-up tests (right, 25 cm each way, another place, one camera of two) and a review.
- **A possible extra, stricter still:** run the same gate on the scored photos and print only the share of "no". It needs no depth model, but a rule for it must also be set now.

Scripts: `/private/tmp/claude-501/s/926784174036/scratchpad/gate_adv` (`w.py`, `w2.py`, `w3.py` worlds and score; `run3.py`, `final.py` main tables; `RULE_FIXED.txt` when each version was fixed).
