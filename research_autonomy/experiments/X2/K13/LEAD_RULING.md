# K13: the lead's answer to three questions (2026-12-23 14:19 EST, before any scored photo is fetched)
**Yes to all three, each with conditions.**
1. **Part B runs without part A.** D60 dropped part A because the robots file of the photo site forbids it; part A did not fail. No made-up A.json: replace the check in the script by an explicit switch that writes "part A not run, D60" into the result file. A PASS then says only that the chain from stop sign to size works with laser distance and exact focal on US stop signs. It opens no prototype; X2.4 stays parked. KILL, INCONCLUSIVE, SIZE CLASS NEEDED and NOT READ keep their meaning.
2. **The two points may be aimed at the plate instead of the box centre.** One formula from box position, facing and point count, never from the box size. Chosen on spare signs only, using ONLY the octagon overlap, the share of usable signs and the picture (do the points sit on the plate). Never a sign size, S or a map depth. At most three rules are tried, and all are listed with their shares. If a size on a spare sign was already seen, say so.
3. **The shape check against a merged ALL WAY plaque is allowed:** limit -.10 in ln, the same for fronts and backs, computed without any size. Report how many signs it removes, and the results without it beside the main ones, report only.

**Order.** Write `AMENDMENT_2.md` (what changed, why, what was seen on spare signs, whether a mark gets easier). Self test on the changed script. Then stop. The change is read by the lead, checked by someone who did not write it, and committed. Only then: fetch, count, score once. No mark, count limit (60 signs, 20 fronts) or list order changes.

## Second answer of the lead (2026-12-23 15:14 EST, before any scored photo is fetched)
- **Amendment 2 is accepted.** I read every changed line; somebody who did not write it checked it (`CHECK_AMENDMENT_2.md`: ready, no blocking point).
- **Aims:** more than three rules are on record, against my limit of three. Accepted, because all are listed, none was chosen by a size, and the chosen one is a single formula. The margin (8 of 16 against 6 and 6) is thin and is said so in the result.
- **The result must also say:** removing merged signs can hide 36 inch signs if signs with a plaque are larger more often. So the numbers without the shape check stand beside the main ones.
- **Order:** fetch, masks, count, maps, scoreB, each once, in the normal folder. md5 of `masks.jsonl` and `maps.jsonl` written down after each step. Nobody opens the pictures of the scored signs before the score.
