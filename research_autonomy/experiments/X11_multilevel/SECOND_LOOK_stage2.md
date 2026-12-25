# Second look at stage2.py and marks.py
2026-12-24, independent. `stage2.py` 288ffc3e75c3, `marks.py` 0c94b50ce911. Made-up numbers and images only.

**Verdict: commit yes; do not start `ordinary` while `RESERVE` is 40.** The old blocking findings are cured, but the cure of R1 can give a false WORKS.

## New, blocking: "the next H for all or for none"
If random groups ask for H 512, coupling groups (CP) do not, and the runs do not fit, random groups go without. Made-up world, all arms equal at their best settings (CP H 32, random H 512):

| | R1 / CP | R2 / CP | Grouping |
|---|---:|---:|---|
| before the repair | 1.00 | 1.20 | FAILS |
| now, reserve 40 | 1.20 | 1.20 | **WORKS** |
| now, reserve 76 | 1.00 | 1.00 | FAILS |

It can happen here: in Stage 1b CP did worse in longer rounds (exact step). The missing value is only printed.
**Cure:** `RESERVE = 76`. In 100 random worlds nothing was refused (with 40: in 94), and `stage2_test.py all` passes in a copy with 76. SPEC 9.5 says 40, so it needs an amendment and (SPEC 13 e) the owner's yes.

## Old blocking findings: cured, shown by runs
- **R1, F7:** true gain of 20%: 1.09, FAILS before; 1.20, WORKS now.
- **R2:** identical arms: equal settings in all 76 runs at a lower target.
- **R3, F2:** real tiny net, V1, H 512: points 1, 3, 4; good halves agree, one bad point does not.
- **R4, F1:** `words` refuses changed marks and a changed freeze file.
- **R5, F3:** wrong race names are refused.

My own ranking agrees with every setting and next value (100 and 80 worlds).

## Smaller
1. `words` accepts a changed `score.1.json` (WORKS became UNCLEAR) and, if the test ends in `edges`, a changed `edges.1.json` (FAILS became UNCLEAR). Commit both at once.
2. At a lower target best settings often lie at an untried edge, also with 76. The printed reason can then be wrong.
3. One of my 24 planted faults passed: next values in `more` chosen at the lower target. The code is right.

## Tests
All pass: 5, 10 and 8 checks; 81 and 30 planted faults noticed. Digest 487ba6d78afb20ad. Commit by name: other tasks have files here too.

**Not checked:** GPU, cluster, real images, a race, R9 with 84.
