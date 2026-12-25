# X35 blind recount (2026-12-25)

One agent wrote `recount.py` from RULES §4–5, `results/run1/records.jsonl` and `results/run1/plan.json`. It did not see analyze.py, its output, marks.json or RESULT.md.

It agrees with `analyze.py` to the 4th decimal on all of:
- K1: L-F − S-F = +0.0856 [0.0622, 0.1141];
- K2: L-F − mean(L-R) = +0.1822 [0.1358, 0.2486];
- P1: 1 − L-F/L-U = −1.8785 [−2.3813, −1.4294];
- the control: distance 0.4881 → 0.1072, gain [0.3119, 0.4539]; recovery 0.9352 [0.8469, 1.0130]; after/M′ 0.9907 [0.9790, 1.0019];
- the wreck flags: L-F 3.47× full, S-F 2.51×;
- 0 skipped steps, and all arms in arms_done.

**Mark:** KILL.

**The recount's note:** in the control, the student starts below M′'s AbsRel, so the recovery denominator is negative in every redraw. Recovery here means moving to M′'s larger error, and the two-sided ratio form passes independently.
