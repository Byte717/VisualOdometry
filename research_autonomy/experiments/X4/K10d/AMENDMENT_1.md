**Lead, 2026-12-23:** accepted: not built.

**AMENDMENT 1 to K10d: not built. Written before any code or score. It rules over the driver's text.**

**Status.** No PASS, no KILL, no number. Dropped on paper, never counted as tested.

**Reasons**
1. **Second look.** K7 fitted blur against 1 / ensemble depth with a free corner. Where all edges lie on one side of the focus plane, that is K10d's line fit, on the same 23 photos and maps.
2. **K7 already rules out a PASS in practice.** Taking its laser-shape spread (.088) out of .252 leaves about .24 from shape, and .12 at the low end of its interval. Scene val_0006 alone moved by .36 when the laser's shape was used. Repeated here, with all other scenes perfect, it gives .36 / sqrt(23) = .075, above .06.
3. **KILL and "between" have the same consequence.** Adding iBims-1 changes nothing while ZEDD must pass too.

**Rulings**
- **Sources with an unknown offset per photo are parked on K7's evidence.** The Holopix50k request stays withdrawn, K10b is not built, X3.11 is parked, K33 is not run.
- **X2.1 stays open only for rigs without re-centring,** read as a median ratio. Next step: K10c under its own ruling. This replaces "next step K10d" in D37. K5's "between" is still no support.
- X1.15 stays closed.

**Reopening** needs a new registered test outside ZEDD:
- at least 30 places with 12 px m x (1/P5 - 1/P95 of laser depth) >= 4 px;
- least squares both ways between 1/laser and 1/ensemble depth, free offset;
- error = ln(slope) - median ln(ensemble / laser depth), sample sd;
- PASS <= .06 with both fits, KILL > .12 with both;
- a separate mark for matching error, frozen before real pairs are fetched.

A random offset is no control: a free offset absorbs it.

**What this shows.** Only that K10d could not have supported re-centred pairs, not that they are useless: K7 is one camera, 23 scenes. A PASS would have shown only that the shape suffices with perfect matching. A KILL would have repeated K7.

**No PASS becomes easier.**

## Judge's note

**Decision:** do not build. The attacker is right that ZEDD is a second look, but his repair keeps ZEDD as a condition. The outcome would then almost surely be KILL or between, and he himself says these have the same practical result. So his iBims-1 arm only adds work.

**What I checked:** I used only K7's published numbers in RESULT.md and result.json.
- Shape part of K7's spread: .24, with .12 at the low end of the interval.
- One scene off by .36 gives .075 over 23 scenes, or .065 if the others share an offset of .05. Both miss the .06 mark. This assumes a fit over all pixels errs like K7's fit on edges, which I cannot prove without the forbidden look.
- If the true spread were .08, a PASS would come up in 5% of draws, as the driver says.

**Not verified:**
- The cluster login has expired, so I ran no simulation. The attacker's 98% KILL and under .5% PASS in K7-like worlds rest on his run alone.
- His KILL rate of 87% at spread .135 is higher than the 74% I get for normal errors. The ruling does not depend on it.

**For the lead:** D37 names K10d as the next step for X2.1 and needs a correcting line. K10c is no longer blind (D31), so X2.1 has no blind test left at the moment.
