# K7 (X1.15): does lens blur give scale if everything else is known?
**KILL.** Scored once, 2026-12-23 11:02 EST. The spread of the log scale is .252; the mark allows .20. By the specification this ends the idea ("this is the easiest possible version, so failure ends it").

## Question
Given the true aperture, the true focal length and a sharp F16 frame of the same view: does the extra blur of the F2.8 frame, fitted against 1 / relative depth from the ensemble, give the scale of the scene?

## Data and protocol
- 23 ZEDD scenes, the dev half of the Block B panel. The judge half stayed closed.
- F16 and F2.8 frames of focus run 5 (focus at 3.08 m; this number was **not** given to the method).
- Shape: the stored four-member ensemble map (no intrinsics given to the models). Truth: laser depth, read only after the fit.
- Error = ln(S from blur / S true). No alignment to truth.
- CPU only, 2 minutes. Code `code/x1_blur.py`, md5 91670730946ec06bc587763745c17919, unchanged since the review.
- Intervals: 95%, 2,000 redraws of the usable scenes.

## Verdict against each mark
| Mark | Value | Interval | Met? |
|---|---|---|---|
| Sd of log scale at most .20 | **.252** | .149 to .328 | **No: KILL** |
| At least half of the scenes usable | 18 of 23 (78%) | - | Yes |

## Other numbers (report only, they decide nothing)
18 usable scenes.

| Quantity | Value | Interval |
|---|---|---|
| Mean error of the blur scale | +.145 (too far) | +.037 to +.265 |
| Median error | +.180 | - |
| Robust sd (from the median deviation) | .136 | .054 to .384 |
| Sd with the **laser's** shape, same edges | .088 | .033 to .130 |
| Sd, ensemble shape minus laser shape | +.164 | +.100 to +.215 |
| Mean error with the laser's shape | +.096 | +.060 to +.141 |
| Ensemble's own scale error, sd | .218 | .150 to .266 |
| Mean absolute error: blur / ensemble | .231 / .201 | difference +.031, -.058 to +.127 |
| Stricter gate (adds a 6% shape error): 12 of 23 kept, sd | .273 | .149 to .358 |

**After the fact, not planned:** two scenes carry the failure, val_0006 (+.73) and val_0008 (+.57). Without them the sd is .182 on 16 scenes. I found this only after the score, so it does not change the verdict. The method did not see it coming: its own error estimate was .027 for both, and the stricter gate kept both.

## What it shows
- **The blur itself is measured well.** With the laser's shape the sd is .088, and the fitted focus distance has a median of 3.11 m against the listed 3.08 m (middle half 3.06 to 3.21 m).
- **The shape is the weak part.** Same edges, same blur: only the shape changes, and the sd goes from .088 to .252. In the two worst scenes all accepted edges lie nearer than the focus plane, so only one arm of the V is seen and nothing holds its corner in place. That this is the reason is my reading of the pictures, not a test.
- **No gain over what we have.** Even with aperture, focal length and a sharp frame given, the blur scale is not better than the ensemble's own scale on the same scenes.
- **Its own error estimate is not reliable:** 10 of 18 scenes are more than two of their own sd away from the median error.

## What it does not show
- Not that blur carries no scale. With an exact shape it does, on this lens.
- Not a precise value. The interval for the sd includes .20, so this is a kill by the fixed rule, not proof that the true spread is above .20.
- Nothing about other focus settings, or about a known focus distance. That would be a different test.
- Nothing about phones or single photos. One camera, one lens, 23 scenes. Those cases are harder.
- The constant +.10 with the laser's shape is unexplained. An effective aperture about 9% smaller than 50 mm / 2.8 would give it; I did not test this. The mark is on the sd, so it plays no part.

## Deviations and choices
- No deviation from the specification's marks. One look. The run finished at the first try (exit 0).
- The specification left these open; they were fixed in NOTES.md before scoring: only the 23 dev scenes, focus run 5, the meaning of "usable", the 50 mm lens, plain sample sd as a point value.
- "Usable" and the simpler gate were chosen after seeing four pilot scenes that are not scored here. The verdict is KILL under both gates.
- The review had no blocking point, so no code was changed.
- Our self test was easier than real shape errors: the reviewer's made-up rooms with 5% smooth shape error had already given sd .302.
- In val_0006 blur goes up to about 45 px, more than the 41 px matching window. This may add error there (err +.37 even with the laser's shape).
- NOTES.md calls the scenes indoor rooms. A few are outdoors (for example val_0033, 0034, 0035).

## Files
- Here: NOTES.md, result.json, pilot.json, check.log.
- Cluster, `results/x1/K7`: score.json (per scene), one picture per scene, sheet.jpg, score.log.
