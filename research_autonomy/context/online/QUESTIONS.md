# Questions for the one chat that may search online
2026-12-24, by the lead of the paper. Written before any search. Nothing here was looked up. [M] = from memory, may be wrong. The answers go into one new file, `ANSWERS.md`, in this folder.

Order = value for the paper. If time runs short, stop after question 3 and say so.

## 1. Is the one-constant control known?
Has any earlier paper compared depth models that predict metres from one photo after giving the older or weaker one a single global constant (a factor, or a shift in ln depth) fitted on *other* data? Or said that a gain in metric depth is mostly a global bias?
- **Own thoughts:** `ONE_CONSTANT_own_thoughts.md` in this folder.
- **Used in:** title, first contribution, section 2, section 5.5 of `reports/PAPER_DRAFT.md`.

## 2. References
Authors, full title, venue, year for: DDAD (arXiv 1905.02693), HAMMER (2205.04565), ZEDD (2603.26658), RELLIS-3D (2011.12954), FIORD (2504.01732), ARKitScenes (2111.08897), Argoverse 2 (2301.00493), Hypersim, MetricScenes, PanoInfinigen, TartanAir V2, CARLA, SigLIP 2. Say so if a number does not belong to the name.
- **Used in:** slot DATA_REFERENCES at the end of the references; S1 and S3 name the last six.

## 3. How exact is the measured depth of the old data sets, by published figures?
For KITTI, DDAD, NYUv2 and, if easy, HAMMER, ZEDD, iBims-1: (a) error of distance or of scale of the sensor, (b) error of the camera's place and direction against the sensor, in cm, degrees or pixels, (c) any published correction or known fault. We need the source and what exactly was measured.
- **Why:** if the measured depth were off from place to place by .034 (DDAD) or .053 (NYUv2) in ln depth, that alone would give the whole agreement of the two model lines from place to place; on KITTI .041 would give most of it (section 5.3, Table 4).
- **Own thoughts.** Such an error is a wrong *distance*, the same for a whole place. At 20 m, .034 is about 70 cm; on NYUv2 at 3 m, .053 is about 16 cm. A laser is good to a few cm [M], and a camera set a few cm wrong along the view moves the distance by the same few cm. A first Kinect is off by a few cm at 3 to 4 m [M], and mostly in the same way in all rooms, which cannot make a scatter *between* places. So I expect published figures several times too small to explain the agreement. That would help the paper, so it needs the most care: a figure for the sensor alone does not cover faults of single drives, of the time stamps, or of the files as the benchmark holds them. Look first for reports that speak *against* my expectation.
- **What the answer may change:** at most one or two sentences in sections 5.3 and 6. It proves nothing about single places.

## 4. Have the makers corrected or explained anything?
- MAN TruckScenes and Wanderland: any correction, notice, new version or known fault on how the laser fits the photos (project pages, repository, dataset card, paper versions). Wanderland's repository announced in spring 2026 that its data had known faults and that a repaired version would come; the notice is gone. What did it say, and did a repaired version come?
- **Own thoughts:** an answer to our two public questions of today is not to be expected yet. Read only.
- **Used in:** section 5.2 and slot MAKERS. A correction does not restart our stopped test; that is the owner's choice.

## 5. Two source facts to read again
- arXiv 2407.07462, appendix A.2: do the makers write that laser and photo can be expected to match only in a scene that stands still? (Our words, section 5.2.)
- Livox Mid-360 user manual, page 17: does the motion sensor sit at x 11.0, y 23.29, z -44.12 mm in the frame of the points? (Used in our notes only.)
- **Own thoughts:** two of our readers saw both before; I expect both to stand.

## 6. Small, only if time is left
Licences now: MoGe-2 and UniK3D CC BY-NC-SA 4.0, UniDepthV2 CC BY-NC 4.0 (weights and code may differ)?
