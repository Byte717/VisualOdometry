**Lead, 2026-12-23:** accepted. Not built now: the driver parked EgoWalk and X2.1 (`X5_ideas.md`, 2.6). It runs only if X2.1 comes back.

**AMENDMENT 1 to K10c, before any code or ensemble score. Where it differs from `X4_ideas.md`, this box rules. K10c can no longer PASS. It can only kill.**

- **Dropped:** fitted against stated height. It was seen before the freeze (D31) and decides nothing. Stated heights are approximate: 10 values for 239 walks. A .5 px stereo shift changes depth at 10 m by .107, the fitted height by at most .005. In section 7.1, "K10c measures exactly that" and the "For free" point are void.
- **Order:** run only when K5's final verdict is filed and is not KILL.
- **Photos:** from each of the 239 walks, the 2 stored frames with the lowest sha256 of `x4:k10c:<walk>/<six-digit frame>`. No replacement.
- **Pixels:** stereo depth 1 to 4 m. A photo is unusable only if these are under 10% of its pixels.
- **Number:** e = median over these pixels of ln(ensemble depth / stereo depth). The frozen four-model ensemble (mean log depth) sees RGB only, camera unknown. Walks count equally, photos equally within a walk. c = weighted median of e. A = weighted mean of |e − c|.
- **KILL:** A < .040, the old spread of .05 for normal errors. **Otherwise "not killed". NOT READ:** 120 or more of 478 photos unusable. One run.
- **Makes a KILL easier:** A replaces the standard deviation. Two broken photos (|e| = .5) would lift a true .04 above .05; with A it takes nine.
- **By hand, normal errors:** a true .045 is killed in over 99% of draws, .055 in about 1%.
- **Reported only:** c, unusable photos, standard deviation. Marks .04 and .08 fall away.
- **A KILL shows** that one constant brings the ensemble within 4% on average at 1 to 4 m. It closes EgoWalk for X2.1, not X2.1.
- **"Not killed" is no support.** The rest may be stereo error, or one chest height to learn (stated heights spread only .0375 in ln). An EgoWalk prototype may be queued; P2s alone judges it.
- **X2.1 training on EgoWalk** uses only 1 to 4 m pixels until its far metre is checked otherwise.

## Judge's note

Build, low priority. It is a small filter in front of a 3.1 GPU hour prototype.

**Attacker's claims I checked**
- Confirmed by exact geometry: fitted height hardly reacts to a stereo shift (.0049 at .5 px and 20 degrees tilt), while depth at 10 m is off by .107. A .3 px shift gives .020 at 3 m and .066 at 10 m.
- Confirmed from the metadata: 239 walks, 12 stored frames each, 10 stated heights, 102 walks at 1.21 m, about 4.2 effective groups. The dataset card calls the heights approximate.
- Confirmed by hand: his kill rates at true .04, .055 and .06.

**What I changed**
- The standard deviation becomes a mean absolute deviation. Otherwise two broken photos out of 478 block every KILL.
- His note that K5's KILL waits for the C1 audit is out of date. C1's RESULT.md gives a within-set slope of .11 on the benchmarks, above K5's limit of .10. So K5 should end as BETWEEN, and K10c can run once K5's `verdict` step is filed.

**New limit:** stated heights spread only .0375 in ln. A model can therefore win on EgoWalk by learning one chest height, which need not help elsewhere.

**Not done:** the iLab login closed during my work, and only the owner can reopen it. My two simulation scripts did not run. The marks rest on hand calculation with normal errors plus the attacker's simulations. I did not check his 'all depths' table or the inlier-skipping numbers. The .2 GPU hours is my estimate (478 photos, four models), up from .1 in the driver's text.

I did not open the fitted heights and computed no real prediction.
