**Lead, 2026-12-23:** accepted. Built after the cluster login is back.

**AMENDMENT 1 (K25), before any K25 code or score. Overrules `X3_ideas.md`, X3.2.**

**Two models, two separate verdicts**
- **A** = equal average of the weights of b0, b1 and b2.
- **M** = midpoint between A and untouched MoGe-2.
- Files: the three `best.pt`, whatever their step, averaged in 32-bit. Never `last.pt`, a0, c0, S0 runs or a subset.

**Photos.** Dev rows of the Block B panel: 330 photos, 198 sites, ten families. Unknown camera, raw metres, preparation of `c1_panel.py`. New error = MoGe-2's stored `e_med` + new ln S - frozen ln S, both at 1,200 tokens. Filter by id before inference. Not allowed: `c1_eval.sh`, `train_c1.py gate`, judge photos, gate sites, `results/r4/c1`. Rerun b0 to b2 on these rows.

**Constants.** One per model (each seed, A, M, MoGe-2): `c1_score.shift` on that model's errors on all full stop views, stored-error basis for all.

**Gain** = 1 - new / old macro abs(e). Photos, sites and families equal; 95% interval from 10,000 paired draws of sites. "Seeds" = mean of the three seeds' errors, not of their predictions.

| Model | Compared with | PASS | KILL |
|---|---|---|---|
| A | seeds | raw *and* after constants: each ≥ 3%, interval above 0 | either < 1% |
| M | seeds *and* MoGe-2 | all four gains ≥ 3%, intervals above 0 | any < 1% |

Between: "not shown". One look, no other mixing weight.

**Print only:** A against MoGe-2; average of the three outputs; seed disagreement; each family; all without KITTI and without HAMMER.

**A PASS** allows a later run to name that output *before* training. It is not a prototype pass, not evidence for mark F, does not change C1's verdict, and gives no C2 candidate (R4 ruling A7). A's PASS does not say that A beats MoGe-2.

**A KILL:** for A, seeds differ too little for averaging to matter in this recipe. For M, halfway back is not worth using. Neither says that C1's training is useless.

**Direction.** Harder for M (MoGe-2 added). For A unchanged; the constant guard is only spelled out.

## Judge's note

**Build.** Small script, one review, one look.

**Checked by formula, not by simulation** (cluster login lapsed)
- **M's hole is real.** If C1 changes MoGe-2's errors at random by .2 to .5 of their typical size, M beats the seeds by 3 to 11% although it is .7 to 3.4% *worse* than MoGe-2. MoGe-2 must be a second baseline.
- **M can still pass honestly.** If C1 repairs 20% of the error but adds .5 of random change, M gains about 5% over the seeds and 6% over MoGe-2.
- **A:** a 3% gain needs two seeds to differ by about .42 of the typical error. Below about .24, a KILL is certain.
- **Mark F:** averaging seeds adds only about .2% to the five-model ensemble at a seed noise of .3.
- b2's best step is 1,360; b0's and b1's are the last step. `best.pt` is what C1's gate loaded.

**Rejected:** MoGe-2 as a baseline for A. A asks only whether averaging helps. If C1 is bad, that rule would record a KILL for the wrong reason. The line is printed instead.

**For the builder**
- `train_c1.py gate` also scores gate sites, and `panel` runs a whole set. Write a loader for role `stop` (v = 0) and dev rows, as K5 did.
- Self test: averaging one file three times returns that file; M with MoGe-2 as A returns MoGe-2.
- Copy the three `best.pt` files to shared storage; I saw them only on ilab1's local disk.
- FIORD has 2 dev sites and HAMMER 4, each a tenth of the score. Say so beside the interval.
