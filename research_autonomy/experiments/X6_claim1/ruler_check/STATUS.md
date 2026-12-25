# Ruler check: where this stands
**2026-12-24, by the lead (D121, D123). Nothing in the plan, the runbook or the code of the run was changed. Needed only if the owner does NOT stop the main test.**

- **First version: not passed** (D121, `REVIEW.md`). The question "does the laser lie on this photo?" said yes to the known fault on foot in 96% of made-up photos and often stopped right truck sets.
- **Second version: `PROPOSAL.md`, repaired after the review. Kept ready, not sent.** All five blocking points are taken up. The page says that a rule of section 5 would have to be lifted by the owner.
- **New finding of the repair: part (b) of the ruler error is read the wrong way round.** It compares the fitted cloud with the filed one at the fitted cloud's cells, but a score sees the filed cloud's own cells. With the known fault on foot two errors then cancel. I ran `proto.py` myself: truth off by -.020, read today as +.006, at the truth's own cells -.020 (second scene -.022, +.005, -.023); 18 of 18 photos, 6 of 6 readings, 23 of 23 limits as wanted. By the proposer's runs the second reading stops 300 of 300 made-up sets with the known fault and 0 of 600 right ones, with the plan's own limit.
- **Before any use:** somebody who did not find it must rebuild the second reading on scenes of their own; it was found by one person who knew the real fault. Part (c) may have the same fault (read in the code, not measured).
- **What it means for the present state:** it confirms that the ruler error as coded could have let a wrong walking truth pass. The stop came from the readers of the dry run, not from this number. My advice to stop the main test does not change.
- `ODDS.md`, `code/x6_odds.py`: accepted (D121). Section 11 of the plan still holds the old odds.
- `scripts/`: copies from the scratch folder for the first version; they expect their old paths.
- **Slips told by the agents:** one adviser stopped another adviser's running loop with too broad a name pattern (that adviser's results are complete: 24 seeds per set); for short times more processes than allowed ran; one read the first 600 characters of a file of text answers and used nothing of it.
