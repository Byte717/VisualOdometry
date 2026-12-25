# Check of Amendment 2 and the reserve of 84
2026-12-24. `stage2.py` cfab7741506d. Made-up numbers; noise is a guess.

**Verdict: `ordinary` may start; 84 is enough. One gap against coupling groups (CP) stays at a lower target. `stage2.py` can be cured only now.**

## Findings
1. **Size.** 3,400 random worlds: nothing refused, at most 72 runs before the race.
2. **Who goes without?** At the full target nobody (2,394 worlds). At a lower target (991 worlds) R2 has a next value that CP wants and lacks in 13 to 32%; the reverse in 4 to 7%. Main cause: the test may go on in a third version, where `edges` gave CP and R1 nothing, but `more` gives R2 its values.
   - Built world, true gain 20%: R2 / CP 1.00, **FAILS**; without R2's extra values 1.20.
   - Random worlds with that gain: this alone hides it in 14 of 727 (2%). Tuning luck: about a third.
   - **Cure:** in `more`, next values for R2 only in versions where CP was offered them. Or later in `marks.py`: UNCLEAR if one side uses a next value the other wanted and never ran.
3. **Equal arms.** Full target: R1 / CP 1.004, R2 / CP 1.001 (+-0.003, true work): no lead. Lower target: 1.02 and 1.03, because CP picks the version. The best random arm is 2 to 5% ahead of CP. All random arms look 10% worse by luck in 2% (full) and 7% (lower).
4. **`ordinary`, `target`, `tune`:** same rows with 40, 84 and no file. `edges` writes nothing before it refuses.
5. **`freeze`** stops for R1, R1b, R2 and LS. OR is never refused.
6. **Text.** B2 is unfair to CP: if only CP goes without, FAILS is not barred (true gain 20%: ratio 1.00 with 40, 1.20 with 84). B1 should name point 2. The number of final seeds can move (28 of 600 worlds). Cost and "covered by the approved plan" are right.
7. A cut-off `edges` accepts a changed `reserve.json`: commit it at once.

## Not checked
GPU, real images, real training, the race, all of `marks.py`.
