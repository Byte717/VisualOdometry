# Block B result (2026-12-23): all three scale sources stopped at Stage 1
Question: does any source that uses only the RGB photo give scale errors different enough from the frozen ensemble's to improve it?
Data: 100 development images (10 per family), unknown intrinsics, no alignment. Rules: PROTOCOL.md, Amendments 1 and 3. Stage 2 was never run; the judge half stays unscored for these sources.

| Source | Coverage | Spread ratio (limit 1.5) | Correlation (limit .3) | Verdict |
|---|---|---|---|---|
| B1 inserted person or door | .55 | 1.39 [.98, 1.88] | **.63** [.45, .75] | stop: correlation |
| B2 photo comparisons, Molmo3-4B | .98 | **3.34** [2.55, 4.99] | .19 [-.09, .40] | stop: spread |
| B2 second model, Qwen3.5-9B | 1.00 | **3.85** | .19 | stop: spread |
| B3 real objects with size ranges | .32 (floor .30) | **1.82** [1.50, 2.42] | **.79** [.57, .89] | stop: spread and correlation |

Earlier versions, reported and not deciding: B1 first delivery 1.76 / .23, literal rules 2.07 / .10, people only .96 / .84; B3 version 1 2.87 / .56. Each is also stopped.

## Second check (three independent agents, own code, told to overturn the stops)
All three stops stand. No single image or family changes a verdict; 11 of 55 (B1), 37 of 98 (B2) and 11 of 32 (B3) hand-picked images would have to go.
- **B1.** Drawn objects carry some real scale (a fixed-share control is far worse: 2.5 / .41), but their size error is .24 in logs even with true depth and focal, larger than the ensemble's own error (.16). Correlation of the proposed correction with the ensemble error is -.12 [-.46, .21]. Within families it is -.45, found after the fact, and it fails when a family is left out.
- **B2.** The ensemble itself orders photos better than both models: 93.8% of 2,138 photo-reference pairs against 88.8% (Molmo) and 85.3% (Qwen); where it disagrees with Molmo it is right 168 times to 61. Placement is wrong by a typical factor of 1.6. One real construction fault (sky pixels in the ensemble's centre distance) moves the ratio only from 3.34 to 3.25. Both models also fail the zoom control.
- **B3.** The correction leans the wrong way (+.36 with the ensemble's error). Two causes: the ensemble's focal and depth errors move together (.70), so object sizes look right although depth is wrong; and confident wrong sizes (standing tables called .70 to .75 m). With the true focal it still stops (1.31 / .57).
- **Best single weight, fitted on the same images (optimistic, exploratory):** +1.3%, +1.2% and +1.2%, against +1.0% for a constant shift. With one family left out all three are worse than the ensemble.

## Reading notes
- The correlation rule is not independent of the spread rule: a source with no information has correlation 1/ratio. The rule therefore asks for a correction that opposes the ensemble's error.
- Stage 1 images were seen while B1 and B3 were repaired, so these are development results, not a fresh test. The repairs made both sources look better on spread, and they still stop.
- **Conclusion allowed:** these three sources, as built, do not improve this ensemble. Not allowed: "no RGB-only cue can".
