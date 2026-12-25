# X14: result (2026-12-24)

One count, always printed. Key sha256 b5561cca..., the same before and after the reading. Rules: `SPEC.md`; readers' slips: D134; counts: `result/table.txt`.

- **Fits: NYUv2, iBims-1, DIODE** (5 photos each, all right by both readers, all planted faults found).
- **Cannot be judged: KITTI, DDAD, RELLIS-3D, ETH3D, HAMMER, ZEDD, FIORD.**
- **Does not fit: none.** On RELLIS-3D both readers called 3 of 13 photos wrong (2 in the second count) but found only 1 of 4 planted faults each. With one more found by each, the word would have been "does not fit, by a size that matters" (share 1.86, in the second count .31; border .25). On FIORD 1 of 4 photos (about 5 px, too little to matter); in a second photo of that building, with a planted move up, both saw a move to the left that nobody had planted.
- KITTI and DDAD: all 13 photos right by both, but size 1, the size that matters there, was found in only 2 of 4 readings.

**What it means for the paper.** The check passes only sets where an up-down misfit of 55 pixels or more would be needed, so it takes away little doubt. Where a small misfit would be enough, it could not decide. It cannot see a wrong distance along the ray on any set. Nothing we claim gets stronger.

**Trust.** The two readers gave the same verdict on 123 of 130 drawings and both missed the same 8 of 40 planted faults, so they are close to one witness. On NYUv2 the program's common move is 4 px, just under the limit of 4.8. The lead counted the answers a second time without `count.py`: same numbers.

**A lesson.** We foretold "cannot be judged" for RELLIS-3D and most likely DDAD. It also came out for KITTI, ETH3D, HAMMER, ZEDD and FIORD. With 4 planted faults per set, one or two missed ones decide the word.
