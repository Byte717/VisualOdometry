# X11: the deciding program (A) against the second calculation (B)
A = `code/x11/stage2.py` with `marks.py`, not touched. B = `rebuild.py`.

**Real rows (`ordinary`, `target`, `tune`, `edges`, copied first): A and B agree on every item.** No other reading of the open rules, alone or in 1,400 combinations, changes how step 9.6 comes out there.

## Made-up worlds
- 325 worlds of 13 kinds, 904 sets of final runs, 2,000 races. After the repairs of B only 1 and 2 below are left; without the rounding noise of 1, no choice or word differs. Before them the grouping word differed in 95 of 1,281 sets.
- 200 worlds whose answers can be written down: both programs hit all but one ratio (a long round is scored late).

## Differences
| What | Who is right | Helps whom |
|---|---|---|
| 1. A score equal to the target can count as below it (last binary digit) | **A at fault**, small | nobody |
| 2. A crashes if V1 was dropped in Stage 1c and a cut version wins | **A at fault**; cannot happen, V1 is in | nobody |
| 3. Without a lower target, A's sentence reads as if neither kind of groups reached one; the rule says "not both" | **A at fault**, text only | hides whichever did better |
| 4. Ordinary run crossing T after 3,900 u counted as a hit | B, repaired | ordinary |
| 5. One long round passes two measuring points: "halves disagree" | B, repaired | coupling |
| 6. No "never FAILS" for speed (A5); crash if a run broke down in the start phase; rounding | B, repaired | random; nobody |
| 7. A run that broke down: the others decide (A) or halves disagree (B) | both allowed, A3 speaks for A | B's: coupling |
| 8. Halves in 9.6: mean of four seeds (A) or every run (B) | both allowed, Stage 1c uses means | B's: coupling |
| 9. "Due before the target": begun before it (A) or its share of W (B) | both allowed | either |
| 10. Next values: in turn, seed 1 first (A) or all at once on four seeds (B) | both allowed | nobody |
| 11. R2 at a lower target: next values where CP was offered them (A) or only in the version best after the edges (B) | both allowed, B1's reason speaks for A | B's: coupling |
| 12. Exact ties | rules silent | nobody |

Nothing found in A favours coupling or random groups against the written rules.

## Cures
1: leave it; no target in force on the real rows is hit. 3: the lead writes "no target that **both** reached". 7 to 12: B now follows A; the other readings of 7, 8, 9, 11 and the order in 10 stay under the word `readings`.

## Limits
In 7 to 12 agreement shows clean code, not that the reading is the only one. The race has no stored rows. A reserve of 40 was not compared.

## Files and command
Run `rebuild.py FOLDER checks`. For the words, save what `stage2.py words real` prints as `words.txt` in that folder.
