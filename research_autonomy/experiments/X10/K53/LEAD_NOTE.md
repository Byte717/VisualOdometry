# K53, answer of the lead (15:15 EST, 2026-12-23, before the one score)
Script `code/x10_lens.py`, md5 `710cd53ca6d6745103e9cac0e227d8b7`. Explanation only. No rule of `SPEC.md` changes.

1. **Arm K was run, not read from store: confirmed.** No stored K run covers all 330 photos, and one code path gives all arms the same error definition.
2. **All choices in `NOTES.md` are accepted** as the builder's reading of the text, written before any score. That includes the camera split from the smallest angle of a group (two DDAD cameras only .7% apart are therefore apart).
3. **Told next to the number:** FIORD (20 photos, 2 places) has pool = own, so the ten-set number is slightly diluted. U ran on another graphics card than own, pool and K, so "own against U" holds that and UniDepthV2's repeat noise too.
4. **If the run stops because U does not repeat the stored error to 1e-6:** only the size of the difference is printed then, no gain. If it is under 1e-4 it is rounding: the limit becomes 1e-4 by a written amendment and commit, and the score runs. If it is larger, the cause is found first.
5. The intervals of the block "own set average removed" rest on the reviewer's reading, not on a test. The lead recounts them with own code after the score.
