# K26, amendment 1 (2026-12-23, judge's ruling accepted by the lead before any code or score)

**AMENDMENT, 2026-12-23, before anything was scored for this test. It replaces points 2 and 3 of X3.4 and the K26 row in section 7.**
- **K26 is withdrawn. X3.4 gets no prototype.** It counts as killed on paper, not as a tested failure.
- **Why.** `load` in `train_c1.py` drops every photo with |error| >= 1 before training and before stop scoring. K26 would measure photos with error .3 to 1, which were kept and trained on. A high share there cannot show that the removed photos would help.
- **Saved data cannot repair it.** Stop places lost 29 full photos for error alone: 24 in MetricScenes, whose labels are not exact, and 5 in PanoInfinigen, from 4 places. The other rendered families lost none.
- **Size of the change.** Training would get back 137 full photos from rendered families: 1.4% of S0's draws, or 1.8% if configuration c wins. This does not prove that the gain is small.
- The share of error above .3 opens or closes no idea.
- Constant loss weight is no longer part of X3.4. It needs its own dated kill test.
