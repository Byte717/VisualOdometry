**Lead, 2026-12-23 12:45 EST:** accepted, before any code or score.
- **K16's "When" line is replaced:** an X5.2 STOP, HOME STOP or FAIL does not close K16, X2.8 or X2.9. K16 stays on hold; after X5.2 the lead decides by cost and chance, in writing, whether it is built. The same holds for X1.11, X3.3, X3.12 and X3.13: they keep their own tests.
- **X4.1** (D44) is not "closed if X5.2 fails" either. It is parked: it shares X5.2's photos and start, and has no cheap test.

**AMENDMENT 1 (K44, X5.2), 2026-12-23, before any code or score. Where it differs from the text below, this box rules.**

**Words**
- e, e_K: MoGe-2's error with its own and with the true focal. L = e − e_K. a = a branch's ln S_new − ln S_frozen.
- *Home*: the 673 `stop_clean` photos (`k23_photos.json`; 147 sites, five families).
- *Dev half*: the Block B panel's dev photos of the seven sets (257 photos, 163 sites).
- *Slopes*: fit a = −b_lens·L − b_size·e_K on home site means. Subtract family means, divide all three by the family's sd of e_K; sites equal, families equal. 90% interval, 2,000 site draws.

**True focal.** `infer` with `fov_x` = index field `fov`, otherwise as C1's targets. Target = ln S_frozen − e_K. Never multiply depth by a focal ratio.

**Gate K44.** The old dev-half comparison is dropped and not computed. Use C1's saved corrections at home, mean of three seeds.
- **GO:** family-equal mean |L| ≥ .03 and b_lens interval above 0.
- **STOP:** otherwise. X5.2 is not run.

**X5.2, seed 0 first.** Compare the last steps of X5.2 and S0 at home, same seed and length.
- **Go on:** b_size at least .10 above S0's, paired interval above 0.
- **HOME STOP:** otherwise. No seed 1, no dev-half score.

**Then seed 1 and P2s on the dev half**
- Ensemble's focal: rerun MoGe-2 with the panel's `f`, giving e_F. Error = e_F + a.
- |e| is averaged over an arm's seeds. "Best of six" = lowest macro |e|, chosen separately for raw, after constants, and on stop sites.
- Constants: `shift` in `c1_score.py`, on all 1,129 full stop photos, with the focal source used on the dev half. So the four members must run there.
- **PASS:** P2s (1) to (3), unchanged. **FAIL:** anything else, no third seed.
- True-focal scores of all arms: reported, never deciding.

**Easier:** a run is no longer stopped because C1 learned size. **Harder:** HOME STOP is new. P2s marks do not move.

**What a result shows**
- GO: C1 learned some lens repair at home. Not that a lens-free target helps.
- STOP: too little lens repair to matter. Nothing about size.
- HOME STOP: without lens error in the target, this recipe did not read size better.
- PASS: better on exposed photos. Needs a fresh test.
- FAIL: no gain shown. Never "the data are the limit".
- STOP, HOME STOP and FAIL close X5.2 only. "Fail closes …" is deleted: X1.11, X3.3, X3.12, X3.13, X2.8, X2.9 keep their own tests. K16 stays on hold until the lead decides.

**Cost at 700 steps:** 2.2 GPU hours up to the home look, 4.2 at most.

## Judge's note

**Verdict:** worth starting, but in two stages. I expect most runs to end at the home look, after about 2.2 GPU hours. My estimate of a PASS is about 2%.

**The real question behind X5.2** is whether lens error in the target stops the branch from learning size. If it does not, a lens-free target only removes the lens part and adds no size.

**What I checked with my own made-up data**
- **Small network, C1's loss, AdamW, clipping:** the size slope on unseen sets was .21 to .25 with lens error in the target and .20 to .22 without. So size was not crowded out. This was a small network trained from scratch, not the real encoder.
- **Worlds that match C1's filed audit** (within-set slope .11, set slope .40), assuming no crowding out:
  - X5.2 truly gains 5% or more in 5 to 6% of them. It passes P2s in about 1%.
  - The written gate runs the prototype in 84% of them. That is 70% where X5.2 helps and 84% where it does not, so it does not sort the cases.
- **The home look:** the .10 mark is met in about 0.1% of draws without crowding out and 77% with it. It keeps 98% of the PASSes in the worlds with crowding out. If crowding out is real, P2s passes in about 20%.

**Attacker's claims that hold**
- S never sees the focal, and a wrong focal adds a distance (`moge/model/v2.py`).
- The written gate says GO for noise (90% in my draws) and for a constant (88%). It says STOP in 87% when both parts are learned.
- The ZEDD and RELLIS-3D numbers match the file.

**Attacker's amendments**
- **A1 rejected.** Its lens gate on the dev half runs the prototype in 90% of the matched worlds. GO is rarer where X5.2 helps (52%) than where it does not (73%).
- **A2 kept in a cheaper form,** on stop photos only. The .03 mark is a judgement, not a measured value.
- **A3 and A4 kept.** "Dev half" was already defined in `X1_ideas.md`, line 7.
- **A5's softer kill rule rejected.** It adds work and changes no decision. The true-focal scores are still reported.
- **A6 kept.**
- **One weak source:** "within .013 on six of seven sets" is a note the driver could not trace (`X5_ideas.md`, section 8). Do not cite it as filed evidence.

**For the lead**
- D40 and K16's "When" line say that an X5.2 fail closes K16. This box removes that basis, so please rule on K16 again.
- The home look needs S0's `last.pt` for seed 0, at the length chosen by D34.
- At 1,000 steps the cost is about 2.9 GPU hours to the home look and 5.6 at most.
- The time for running the four members on 1,129 stop photos (.3 h) is my estimate. K23 part C needs 402 of the same photos, so share that run.

**Limits**
- The spreads and the chance of crowding out in my worlds are guesses. The directions are more solid than the rates.
- I did not rerun the attacker's best-of-six power table.
- I computed no statistic on real predictions. I read filed summaries and counted photos and sites. No repo file was changed.
- I ran light Python jobs one at a time, each under a minute.

Scripts: /private/tmp/claude-501/s/926784174036/scratchpad/k44judge (`gate.py`, `cond.py`, `both.py`, `learn.py`, `home.py`, `rise.py`).
