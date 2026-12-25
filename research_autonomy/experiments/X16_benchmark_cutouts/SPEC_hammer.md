# Is HAMMER's focal length right? Rules, written before any pair of photos is matched
2026-12-24 (time: the commit). Exposed photos, CPU only, no depth model. Asked because every one of 23 published runs with the true camera is too far on HAMMER, and DIODE's camera file had been wrong (X15).

**Seen before:** the file gives 1322.8 x 1318.2 px for photos of 1856 x 832; MoGe-2 reads a lens about 17% shorter from these photos, but it does so on KITTI (19%) and DIODE (14%) too, where the focal length is right. So that reading decides nothing.

**Idea.** Take photo A with its measured depth and a neighbour B of the same recording. With a guess s times the file's focal length (both directions alike), lift the matched points of A to 3-D, solve for the pose of B, and see how far the points land from their matches in B. A wrong focal length cannot be hidden by the pose when the camera turns. (Under a pure shift it can: then the pair says nothing and is not usable.)

**Pairs.** HAMMER: every photo with the next one and the one after next in its recording, all 29 recordings, 7 scenes. Control, ETH3D without the three locked scenes: every photo with the next one and the one after next in name order. SIFT, ratio .75, matches both ways; depth of A at the match must exist and must not jump by more than 2% to its neighbours.

**Best focal length of a pair:** ln s from -.60 to .60 in steps of .02; pose by RANSAC (threshold 4 px, at the guess) and refinement; miss = median distance over ALL matches kept at the first step (inliers of the fundamental matrix, 2 px), the same points for every s.

**Usable pair:** at least 60 points; smallest miss at most 2 px; best s not at the edge of the range; the miss at ln s .15 away on both sides at least 1.3 times the smallest.

**Verdicts** (per pair |ln s| <= .05 counts as "within 5%"; places equal):
- The control must hold first: at least 20 usable ETH3D pairs in at least 4 scenes, at least 80% within 5%. Otherwise: "the check does not work", nothing is said about HAMMER.
- HAMMER needs at least 20 usable pairs in at least 4 of 7 scenes, otherwise "cannot say".
- **Right within 5%:** at least 80% of usable pairs within 5%, and the middle of the scenes within 5%.
- **Wrong:** at most 20% within 5%, and the middles of all scenes on the same side.
- Otherwise "cannot say".

**What it can change.** If wrong: every number with the true camera on HAMMER is in doubt and is given without HAMMER too. If right: the shift on HAMMER is not the focal length in the file; the paper says only that.

**Change after the first start (same evening).** The control finished. The run on HAMMER stopped after 582 of 1,463 pairs, because OpenCV raised an error where it found no epipolar fit at all. Such a pair now counts as "no epipolar fit", a class that the program already had; nothing else changed, and HAMMER was run again from the first pair. Two looks at the unfinished file came before this change (after 364 pairs: 112 usable, 98 of them within 5%).
