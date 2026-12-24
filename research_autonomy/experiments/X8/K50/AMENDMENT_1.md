# K50: ruling, filed before any code

**K50, AMENDMENT 1 (2026-12-23, before any score). Rules over X8, section 3.**

- **Question.** How much of the ensemble's error inside a set does a small head repeat that has another trunk *and* sources no member lists?
- **Heads.** DINOv2 (378 px) on A and on B; SigLIP 2 on A and on B (**head 4**). No other trunk. K3's recipe, five seeds, predictions averaged.
- **A, "listed by two or more members":** ARKitScenes, Argoverse 2, Hypersim, TartanAir V2. **B, "listed by no member":** PanoInfinigen (692 train places), MetricScenes places without any MegaDepth frame (566). Stop if B's counts differ. No CARLA (6 towns, a third of the weight). Heads stop on their own stop places.
- **Number.** Share = b/a from p = c + a·t + b·E within sets; K3's code, weights and 2,000 place draws; exposed dev half.
- **Deleted:** the floor and its marks.
- **Marks, head 4 only:**
  1. *"Repeats at least half of the average's error inside sets"*: lower end ≥ .50, and point value without HAMMER and ZEDD ≥ .50.
  2. *"Repeats at most .625 of it"* (X7's limit for a 5% gain at relative error 1.25): upper end ≤ .625, and point value without these two ≤ .625.
  3. Both met: both sentences. Neither: number and interval only.
- **Not read, no sentence:** K3 not scored, or its MoGe-2 control's share has a lower end ≤ 0. K3's spread limit is not used.
- **Reported, no verdict:** all four shares, DINOv2-on-A minus head 4, head spreads; each also without HAMMER and ZEDD.
- **Easier than before:** mark 1 if the photo is the true cause; mark 2 if heads share only their own weakness. Otherwise harder.

| Made-up true share (head spread / average's) | Mark 1 | Mark 2 |
|---|---:|---:|
| 1.00 (1.2; 1.7) | .98; .85 | 0; 0 |
| .75 (1.5) | .37 | 0 |
| .50 (1.5) | .03 | .17 |
| 0 (1.5) | 0 | .90 |

- **Mark 1 shows:** at least half survives a change of trunk and sources. **Not** that the photo is the cause: ruler errors count too (.06 alone gives about .17; .31 without HAMMER and ZEDD).
- **Mark 2 shows:** at least .375 of the error is not repeated. **Not** that a strong model would differ or help.
- **Neither** covers set averages or the effect of being listed: A and B differ in kind, and MetricScenes was filtered with MoGe-2.
- **Paper:** if read, one sentence with number and interval, marked exposed, never support for claim 1.
- **Run:** after K3, one logged look, code reviewed; dropped above 1 GPU hour.
