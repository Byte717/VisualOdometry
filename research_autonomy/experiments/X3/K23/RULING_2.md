# K23, ruling 2: the photo match decides nothing
**Lead, 2026-12-23 13:13 EST, before any score of K23.** In `code/x3_autopsy.py`, `crops`, the condition `q > .99` can stop job `c` on a correctly cut photo. The reviewer of K44 saw 1 of 19, 2 of 19 and 1 of 17 correct cuts of demo photos below .99, the lowest at .972 (`experiments/X5/K44/NOTES.md`). K23's pilot had .996 at least, on 24 photos only.
- r is computed, stored and printed. It decides nothing.
- The exact checks stay: field of view and size in `crops`; MoGe-2's own error within .01 on **every** photo in `moge`.
- No mark, photo list or rule of the test changes. The changed script is reviewed and committed before the score (D47).
