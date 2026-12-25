# X16: how the photos were cut and fed (2026-12-24, D144)

**Why.** A review by other agents (`reasonedIdeas/OTHER_DIRECTIONS_2026-12-24.md`, direction 2; passed on by the team lead) pointed to two possible faults in the paper. Both were checked by reading and by recounts of stored runs. No depth model was run, no reserved, locked or fresh data was opened.

**Answer in short.**
1. **The photos were prepared with the true camera, also in the runs called "camera unknown".** The loader of the MoGe benchmark turns each photo so that the optical axis runs through the middle, cuts it to one shape per set and resizes it. The focal length is not told to the model. The paper did not say so. This holds for the ten sets of Table 4, so also for the 16.5% of Table 1 (turn .6, 1.7 and .1 degrees; 97% or more of the photo left). `cutouts.out.txt`
2. **The harm of the constant with the true camera depends on how photos are fed.** Same 191 photos: −18.8% [−30.3, −8.6] cut (published), +2.5% [−5.4, 10.0] uncut (own older runs). Most of it is KITTI (59% of the photo left). `same_photos.out.txt`
3. **What stays.** With the true camera none of three other models is shown to beat MoGe-2 in either way; with unknown camera the constant helps in both ways. The leads of MetricAnything and FoundationGeo-1.1 with unknown camera are shown on the cut photos only, and come from KITTI.
   *Beside the controls nothing changed:* in both ways none of the three is shown to beat MoGe-2 with the true camera, or MoGe-2 plus the constant with unknown camera (MetricAnything 8.7% [−2.6, 19.0] cut, −10.2% [−25.6, 2.4] uncut). On DIODE the loader changes nothing, so there only the other settings differ: .04 for MoGe-2, .09 for UniDepthV2-L (middle photo). `beside_constant.out.txt`, asked for by the readers of draft 8.
4. **HAMMER's focal length is right** (rules fixed before, `SPEC_hammer.md`): 342 usable pairs, 89% within 5% of the file, scene middles +.00 to +.02; control ETH3D 158 pairs, 100%. The shift of all 23 published runs with the true camera has another cause, unknown.
5. **TUM-Ref** (one office, 215 photos): without the cut the average of four gains 29.4% over MetricAnything, with it 25.2%. `tumref_two_ways.out.txt`

**Correction of the pointer itself.** The review set our old run of MoGe-2 (E020) beside the published `moge2`. The old run is the version with normals (`moge-2-vitl-normal`); its published twin is `moge2_vitl_normal`. Found by the blind recount. Both comparisons lead to the same conclusions; the paper uses the matching pair. First output, against the other version: `same_photos_first.out.txt`.

**Not known when this was written; answered the same evening by X17 for MoGe-2: mostly the cut (`../X17_feeding_steps/RESULT.md`).** Which step makes the difference on KITTI. MoGe-2's own mask (at most .03% of the points), the score rule (.001) and the number of image tokens (.016 and .007) look too small, so the cut is the main suspect. A run with one step changed at a time (40 photos of KITTI) would tell; estimate of the review: about .1 GPU hour. It needs the owner's yes. Whether the gain of Table 1 holds on uncut photos was not measured.

**Checks.** Two fresh agents who were not given the answers: `CHECKS.md`, word for word. The numbers of the first agree with the lead's. The second named the sentences of the paper to correct.

**Slips.** `hammer_lens.py` stopped after 582 of 1,463 pairs on an error of OpenCV; the pair now counts as "no epipolar fit", a class that the rules already had, and the run was repeated in full. The comparisons in points 2, 3 and 5 are after the fact, without rules fixed before.
