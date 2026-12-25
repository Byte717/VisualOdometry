# Two readers of the new sentences of draft 8 (2026-12-24, D144)

Fresh agents, word for word. All points accepted, some in other words. The draft that they read is not kept apart; the quotes show it.

## A. The whole paper

**1 (false).** "On the ten sets of Table 4 no model got the photos as they are stored."

- Fault: False by the paper's own text, in two ways. (1) Our older runs on 191 photos of NYUv2, KITTI, ETH3D and DIODE used the whole photo (5.5, Table S6), and so did the ten ETH3D scenes named at the end of the same paragraph. The closing list of exceptions leaves out the 191 photos. (2) On DIODE the step changes nothing. The closing sentence can also be misread: 'Our runs on ... Argoverse 2 ... used photos without this step' seems to clash with 5.4, where the photos behind the constant (partly ARKitScenes and Argoverse 2) 'were cut around the true optical axis too', because 'of sections 5.6 and S2' seems to belong only to the ETH3D scenes.
- Evidence: same_photos.py docstring: 'Our own older runs ... the whole photo, short side 384'. cutouts.out.txt, DIODE: offset middle 0.00, largest 0.00; share kept 1.00, smallest 1.00; stored 1024 x 768 and target 1024 x 768. Table S5 prints .0 and 100 for DIODE.
- Correction: 'In the numbers of Tables 1, 3, 4 and 5 the models did not get the photos as they are stored (only on DIODE does the step change nothing).' Last sentence: 'The runs of sections 5.6 and S2 on ARKitScenes video, Argoverse 2 and ten ETH3D scenes, and our older runs in Table S6, used photos without this step.'

**2 (false).** "The numbers on benchmarks and on the photos of Table 1 were there before, except for those on truth scatter, on whole drives, on DIODE's focal length and scenes, on one set left out and in S7;"

- Fault: No longer true. The benchmark numbers of S8 (Tables S5 and S6, HAMMER's focal length), the bullet on feeding in 5.5 and the paragraph on the cut in 5.1 are also new. The next bullet in S4 names only 'sections 3.2 and 5.5, S8' and leaves out 5.1.
- Evidence: S8 itself: 'We looked at it, and made the comparisons below, on 24 December 2026, when all results were known.' new_sentences.txt shows the 5.1 paragraph 'The cut.' as new.
- Correction: '... on one set left out, on how photos are cut, and in S7;' and in the next bullet '(sections 3.1, 3.2, 5.1 and 5.5, S8)'.

**3 (false).** "Section 5 uses the version without normals."

- Fault: Contradicted by the new bullet 'How the photos are fed' in 5.5. All its MoGe-2 numbers (18.8%, 2.5%, 17 and 18%, −.001, −.080) belong to the MoGe-2 that also predicts surface normals. The bullet does not say so, and it says 'MoGe-2' right under Table 5, whose MoGe-2 is the other version. A reader will take them for the same model.
- Evidence: same_photos.py: PAIR moge2_vitl = 'moge2_vitl_normal'; same_photos.out.txt: 'MoGe-2 ViT-L with normals'. My count over the published MoGe-2 without normals on the same 191 cut photos gives other values: MetricAnything 21.3 [13.6, 28.6], FoundationGeo-1.1 22.4 [7.7, 35.0], constant with the true camera −18.4.
- Correction: 5.5: '... with other settings, a slightly different score and the MoGe-2 that also predicts surface normals (Table S6).' S8: 'The rest of section 5 uses the version without normals.'

**4 (false).** "In our own runs UniDepthV2 and UniK3D work at their highest resolution level, the other three in full precision and without their own masks."

- Fault: Not true for the older runs of ours that the paper now uses in 5.5 and S8. They used each model's own mask, a shorter side of 384 pixels and about half the points inside MoGe-2, and set no resolution level for UniDepthV2. The uncut runs on the office photos had another mask setting too.
- Evidence: S8: 'in the masks (each model's own)' and 'for the three models outside the Uni line the mask was changed as well'. research_reset/models/foundation_adapters.py, class UniDepthV2, calls infer without a level. tumref_two_ways.py docstring: 'the output mask was turned off together with the cut'.
- Correction: 'In our own runs, except the runs on uncut photos in S8, UniDepthV2 and UniK3D work ...'

**5 (misleading).** "So the answer of both controls can depend on how photos are fed."

- Fault: Says more than the bullet shows. The controls of contribution 1 are (a) the older model plus one constant and (b) both models with the true camera. For (b) the same bullet says the answer to 'does a model lead?' was the same: 'There too none of three other models beats MoGe-2 with the true camera'. For (a), other models against MoGe-2 plus the constant, the paper gives no number on the 191 photos. What changed is the plain comparison with unknown camera, and the harm of the constant with the true camera.
- Evidence: Table S6 has no row over MoGe-2 plus the constant. My count from the stored errors, unknown camera, cut | uncut: MetricAnything 8.7 [−2.6, 19.0] | −10.2 [−25.6, 2.4]; FoundationGeo-1.1 10.0 [−6.3, 23.9] | −22.2 [−44.2, −4.2]. So no lead is shown over MoGe-2 plus the constant in either way.
- Correction: 'So a plain comparison with MoGe-2, and what the constant does with the true camera, can depend on how photos are fed.'

**6 (misleading).** "Another way of feeding the photos can change such a comparison, so a paper should say how it was done (S8)."

- Fault: The conclusion gives the way of feeding as the cause. S8 leaves the cause open. The two ways also differ in the masks and in the score, which are not feeding. Section 6 has the same gap: 'another way of feeding them changed which models are shown to lead'. In 5.5 the other differences are named; in section 6 and in the conclusion they are not.
- Evidence: S8, 'What does it': 'We cannot say for certain; that needs the same photos run again with one step changed at a time, which we have not done', and 'For the other models we have no such records.' The changed leads are those of two of these other models.
- Correction: Conclusion: 'In older runs of ours on uncut photos, which also had other settings, masks and score, some of this came out differently, so a paper should say how photos were fed (S8).' Section 6: 'On 191 photos of four benchmarks older runs on uncut photos, with other settings, masks and score, changed which models ...'

**7 (misleading).** "With the true camera it raises MoGe-2's error on all ten exposed sets, on seven with an interval that excludes 0;"

- Fault: Stands without 'on cut photos', and S8 says the opposite for uncut photos of one of these sets. Two bullets later the paper limits only Table 5 to cut photos, and Table 5 does not hold this ten-set count.
- Evidence: same_photos.out.txt, true camera, KITTI alone, constant: −50.1 [−88.2, −20.4] cut | 36.5 [27.9, 44.7] uncut (N548), printed in S8.
- Correction: 'With the true camera it raises MoGe-2's error on all ten exposed sets, as we cut them, on seven ...'

**8 (unclear).** "On 215 photos of one office from another set, where we have both, the average gains 29.4% on uncut and 25.2% on cut photos (S8)."

- Fault: The set is never named, neither here nor in S8 ('an eighth set published with [1]'). It is missing from section 4.2, which lists the photos used before, although two results now rest on it. Everywhere else the paper speaks of seven benchmarks of [1]. A reader cannot find out which photos these are.
- Evidence: NUMBERS.md N559 and DATASET_PROVENANCE.md call it TUM-Ref, from the published results of [1]. A search of the draft finds no 'TUM' in the text.
- Correction: Add to 4.2: '**One more set** published with [1], TUM-Ref, 215 photos of one office: used only to check our runs and the cut (5.1, S8).' In S8: 'on an eighth set published with [1], TUM-Ref, 215 photos ...'

**9 (unclear).** "The loader of the MoGe benchmark first turns each photo by calculation, so that the optical axis of the camera runs through its middle, cuts it to one shape per set and changes its size."

- Fault: 'The MoGe benchmark' and its 'loader' are not explained anywhere, although the abstract's main limit, contribution 1, 5.5, section 6, the conclusion, S6 and S8 rest on them. A reader may take it for a further benchmark beside the seven, and cannot see why photos of NYUv2 or KITTI pass through it.
- Evidence: All uses of 'MoGe benchmark' in the draft assume it is known; 4.2 does not say that the seven sets were taken from it. DATASET_PROVENANCE.md: 'MoGe evaluation sets, HF Ruicheng/monocular-geometry-evaluation'; cutouts.py reads all seven sets from data/moge_eval.
- Correction: Put before it: 'The makers of MoGe-2 publish test photos and depth of these seven benchmarks in one package, here called the MoGe benchmark, with a program that prepares each photo for a model, its loader. The loader first turns ...'

**10 (unclear).** "**The cut.** All models got the same photos, prepared with the true camera (section 3.2)."

- Fault: 'Cut' already is a defined quantity of the paper: 'cut = 1 − √((1 + c)/2)' in 3.3 ('With c = 0 the cut is 29%'), the last column of Table 4, and 'Gain is the cut in average |e|' in 3.1. Now 'the cut' also means trimming a photo, with percentages of its own ('The cut leaves 59%'), one section before the definition. Under Table 1 the heading reads like the averaging quantity. S2 has both in one sentence: 'On photos that were not turned or cut, giving the true camera ... cuts its size error by 25.3%'.
- Evidence: Sections 3.1, 3.2, 3.3, 5.1, S2 and Table 4 of the draft. The draft's own word rule in its head comment: '"Cut" = against the pooled error of two lines.'
- Correction: Heading in 5.1: '**How these photos were cut.**' In 3.3 after the formula: '(This cut in error has nothing to do with the cutting of photos in section 3.2.)' In S2: 'lowers its size error by'.

**11 (small).** "In all columns the photos had been cut with the true camera (section 3.2);"

- Fault: Given as a fact for all published runs of Table 5; 4.2 does the same ('The models saw cut photos (section 3.2)'). Section 3.2 says 'as far as we can tell', and S8 says it is shown for MoGe-2 only and 'likely' for the other models.
- Evidence: S8: 'We did not read the code of [1]' and 'For the other models it is likely'. same_photos.out.txt compares only MoGe-2, camera unknown, on the seven sets.
- Correction: 'In all columns the photos had been cut with the true camera, as far as we can tell (S8);' and in 4.2 'As far as we can tell, the models saw cut photos (section 3.2).'

**12 (small).** "A fixed average of four models had 16.5% [5.2, 27.6] less size error than the model we had named in advance, on photos that were then new to us. [F]"

- Fault: The limit that 5.1 now puts on this result is missing in the conclusion and in contribution 2. The conclusion brings up the cut only in the next paragraph, about 'photos seen before', and contribution 1 has it for the 18 runs. So a reader will think that the result on new photos is free of it.
- Evidence: 5.1: 'We did not run the models on the uncut photos of these sets, so the gain of Table 1 is shown for prepared photos only.' Section 6: 'For Table 1 we did not measure it.'
- Correction: '..., on photos that were then new to us and had been cut with the true camera (section 5.1). [F]' and the same few words in contribution 2.

**13 (small).** "The turn is .6 degrees on ZEDD, 1.7 on RELLIS-3D and .1 on FIORD, and 97% or more of each photo is left."

- Fault: For FIORD this sounds as if the true camera had hardly touched the photos. S8 says that these photos were themselves cut from fisheye photos with their calibration. Neither 4.2 nor 5.1 says so, and section 6 speaks of FIORD's '92 views' without explaining the word.
- Evidence: S8: 'The photos of FIORD were views of 70 degrees that we had first cut from fisheye photos with their calibration.' cutouts.out.txt: all 92 have the same camera, 1024 x 768, 731.2 pixels.
- Correction: Add after the sentence: 'The photos of FIORD were already views that we had cut from fisheye photos with their calibration (S8).'

**14 (small).** "All 23 published runs with the true camera come out too far on HAMMER"

- Fault: Everywhere else the paper speaks of 18 published runs, and section 1 of 20 runs in [1], 12 of them with the true camera. The number 23 appears only here and is not explained.
- Evidence: results/dimed_errors has 23 runs with the true camera: MoGe-2, the 18 runs set beside it, and four that exist only with the true camera (da3_metric, depthvlm, metric3d_v2_vitg, metric3d_v2_vits), the 'four more models' of section 3.2.
- Correction: 'All 23 published runs with the true camera (MoGe-2, the 18 of section 5.5 and four that we have only with the true camera) come out too far on HAMMER'

Checked: I read the whole of reports/PAPER_DRAFT.md (main text, supplement, comments). I compared every sentence on "unknown camera", the cut, the true camera, our own runs and MoGe-2 versions with sections 3.1, 3.2 and S8, and checked all references to sections and tables. The evidence I used: experiments/X16_benchmark_cutouts/*.out.txt, SPEC_hammer.md, code/x16/*.py, R2/parity.json, R2/PROTOCOL.md, NUMBERS.md N532 to N560, the loader, the code of the older runs (research_reset E020 and its adapters), and code/scale_targets.py. In scratch I counted one thing again from stored errors, with the same draws as same_photos.py: the three models over MoGe-2 plus .0407 on the 191 photos. I also listed the runs behind "18" and "23". I looked at CHECKS.md only after that.

No wrong reference to a section or table was found. The numbers of Tables S5 and S6 and of the new 5.1 and 5.5 text agree with the output files. The older UniDepthV2 runs do not hit the one-pixel fault (sizes 384 x 512 to 1272), and they used 1,321 pixels for DIODE, so 3.2 and S6 hold on these two points. The abstract does not contradict the body, so I propose no change there. Not listed as a fault: the plan of section 4.1 also cut its photos with the true camera (X6_claim1/PROTOCOL.md line 44, "centre cut, 65° wide"), which the paper does not say.

## B. Numbers and logic

**1 (misleading).** "So the answer of both controls can depend on how photos are fed. [E]"

- Fault: Section 5.5. The conclusion does not follow from the bullet. In the bullet the camera control gives the same answer in both ways ('There too none of three other models beats MoGe-2 with the true camera'). For the constant as a control (a model against MoGe-2 plus the constant), neither the bullet nor Table S6 gives any value. What did change is something else: the plain leads without any control, and the harm of the constant with the true camera.
- Evidence: experiments/X16_benchmark_cutouts/same_photos.out.txt, true camera, four sets: MetricAnything -27.9 | -28.8, FoundationGeo-1.1 -30.0 | -3.4, UniDepthV2-L -35.5 | -18.1; none is ahead in either way. My count from the same stored errors and the same draws, camera unknown, over MoGe-2 plus .0407, cut | uncut: MetricAnything 8.7 [-2.6, 19.0] | -10.2 [-25.6, 2.4]; FoundationGeo-1.1 10.0 [-6.3, 23.9] | -22.2 [-44.2, -4.2]; UniDepthV2-L -14.7 [-37.9, 4.0] | -81.4 [-109.0, -59.6]. So beside this control, too, no model is shown ahead in either way. Section 6 already says it rightly ('changed which models are shown to lead, and with the true camera whether the constant is shown to do harm').
- Correction: So the plain leads, and what the constant does with the true camera, can depend on how photos are fed. That none of the three beats MoGe-2 with the true camera held in both ways. [E]

**2 (false).** "On the ten sets of Table 4 no model got the photos as they are stored."

- Fault: Section 3.2. False for DIODE. The loader does nothing to its photos: no turn, no cut, and the size going in equals the size coming out. Table S5 of the paper itself gives .0 degrees and 100% for DIODE.
- Evidence: cutouts.out.txt: 'DIODE: 771 photos ... offset in degrees, middle 0.00, largest 0.00; share of the photo kept, middle 1.00, smallest 1.00; most common camera (1024, 768, 1321.4, 1321.7, 0.0, 0.0)'. The target size in code/x16/cutouts.py is DIODE=(1024, 768). With view() from that file the cut keeps 1023.8 x 768.0 of 1024 x 768 pixels.
- Correction: On the ten sets of Table 4 every photo first went through the loader of the MoGe benchmark; on DIODE this changes nothing (Table S5). The loader turns each photo by calculation, ...

**3 (misleading).** "For the other models we have no such records. [E]"

- Fault: S8, 'What does it', and the paragraph above Table S6. 80 of the 191 photos, one of the four sets, are from DIODE, where the loader changes nothing. There the columns 'cut' and 'uncut' show the same photos and differ only in the other settings. The paper never says so. The same stored runs therefore do show what the other settings alone do, also for the other models. For UniDepthV2-L this is large, so a reader who puts its whole row in Table S6 down to the cut is misled.
- Evidence: Middle size of the change from way (1) to way (2) on the 80 DIODE photos, counted by me from the inputs of same_photos.py, unknown | true camera: MoGe-2 .041 | .029, MetricAnything .043 | .038, FoundationGeo-1.1 .035 | .029, UniDepthV2-L .090 | .075. Mean signed error of UniDepthV2-L there, camera unknown: -.070 against -.155. For no turn and no cut on DIODE: cutouts.out.txt, Table S5.
- Correction: Add after 'They also differ from the published runs in ...': 'On DIODE the loader changes nothing (Table S5), so there only these settings differ; without the camera they move the error by .04 for MoGe-2 and by .09 for UniDepthV2-L (middle photo).' And write 'For the other models we have no such records on KITTI.'

**4 (misleading).** "On the ten sets of Table 4 the photos were first turned and cut with the true one (section 3.2), so an error in a camera file reaches both settings."

- Fault: Section 6. Too general, and against S8, which says that for a photo whose axis lies in the middle the loader gave the same photo for another focal length. A wrong focal length alone then reaches only the setting with the true camera. Only a wrong place of the axis, or a wrong ratio of the two focal lengths, reaches 'unknown camera' in full.
- Evidence: S8: 'with made-up pictures whose axis lay in the middle, the loader gave the same photo for another focal length'. view() in code/x16/cutouts.py, DIODE: focal length 1,321 or two thirds of it gives the same cut, 1023.8 x 768.0 pixels. With the axis off the middle the effect is small: KITTI with a focal length 25% longer keeps .593 instead of .588 of the field.
- Correction: ... so an error in a camera file can reach both settings.

**5 (misleading).** "*In all columns the photos had been cut with the true camera (section 3.2); "true camera" adds the focal length."

- Fault: Note under Table 5. Stated as a fact for all published runs, while section 3.2 says 'as far as we can tell' and S8 says 'We did not read the code of [1]' and 'For the other models it is likely'. On the seven benchmarks this was compared for MoGe-2 only, and only with unknown camera. Contribution 1 ('all on photos cut as the MoGe benchmark does it') has the same gap.
- Evidence: same_photos.out.txt, last block: only MoGe-2, only 'U' lines. experiments/R2/parity.json: the five models of section 3.2 and the MoGe-2 with normals, on TUM-Ref only. Depth Pro, Depth Pro 2, MoGe-3 and the smaller sizes among the 18 runs were compared nowhere.
- Correction: *In all columns the photos had, as far as we can tell, been cut with the true camera (section 3.2, S8); "true camera" adds the focal length.

**6 (misleading).** "and raises it by 15.3% [11.7, 19.7] with the true one, but not in our older runs on uncut photos of four sets."

- Fault: Abstract. 'But not' says that there is no harm on uncut photos. The evidence is only that harm is not shown over the four sets together. By point value the constant raises the error on three of the four sets there too; KITTI alone turns the average. Section 5.5 says it rightly: 'is not shown on the uncut ones'.
- Evidence: same_photos.out.txt, true camera, uncut: four sets 2.5 [-5.4, 10.0]; without KITTI -9.1 [-20.4, 0.9]; KITTI alone +36.5 [27.9, 44.7]. Per set, my count with the same draws: NYUv2 -30.5 [-69.9, -0.3], ETH3D -4.2 [-26.5, 14.0], DIODE -6.6 [-19.4, 3.3].
- Correction: ... with the true one, but not shown in older runs on uncut photos of four sets. (The abstract then has 1,919 characters, counted.)

**7 (small).** "That leaves the cut, which changes the angle of view and the shape of the photo, as the main suspect for MoGe-2."

- Fault: S8. This is a conclusion by exclusion, but one of the three differences that the section itself lists, the masks (each model's own), is not excluded in the text. Only the score and the number of points inside the network are. The stored records do exclude the mask for MoGe-2 on KITTI, so one half-sentence closes the gap.
- Evidence: research_reset/experiments/E020_camera_consistency/records_*.jsonl, n_scored in full_U: on the 40 KITTI photos MoGe-2 is scored on at least 99.97% of the points on which UniDepthV2-L, which has no mask, is scored (middle photo 100%).
- Correction: On KITTI three causes look too small in older records of MoGe-2: its mask hides at most .03% of the measured points, the other score moves its error by .001 on average (40 photos), and ...

**8 (unclear).** "All 23 published runs with the true camera come out too far on HAMMER (the mean signed error is +.104 at least and +.242 for the middle run)"

- Fault: S8. Everywhere else the paper speaks of 18 published runs. A reader cannot tell where 23 comes from.
- Evidence: results/dimed_errors: 23 runs with '_withK'. These are the 18 runs of section 5.5, MoGe-2 itself, and four that exist only with the true camera (da3_metric, depthvlm, metric3d_v2_vits, metric3d_v2_vitg), the 'four more models' of section 3.2.
- Correction: All 23 published runs with the true camera (the 18 of section 5.5, MoGe-2 itself and four that we have only with the true camera) come out too far on HAMMER ...

**9 (unclear).** "They also differ from the published runs in the size of the input (shorter side 384 pixels, about half the points inside MoGe-2), in the masks (each model's own) and in the score"

- Fault: S8. 'Points inside MoGe-2' is not explained, and neither is 'twice as many points inside the network' further down. What is meant is the number of image tokens, which section 2 calls by that name. In S8 'points' also stands for percentage points and for matched points in photos.
- Evidence: score_and_input.out.txt: 'token number: signed error at 3600 minus at 1800'; research_reset/experiments/E020_camera_consistency/model_moge2_vitl.json: tokens 1800. Section 2 of the paper: 'about a third of its image tokens'.
- Correction: 'about half the image tokens inside MoGe-2' and 'twice as many image tokens inside the network'.

**10 (small).** "So the focal length in the file is right to about 2%, far less than the shift, which has another cause that we do not know."

- Fault: S8. The verdict that was fixed beforehand is 'right within 5%'. '2%' is a tighter reading made after the result, from the middle pair of each scene, while single pairs are wider. The text says just before that the rules were fixed first, so the reader takes 2% for their verdict.
- Evidence: SPEC_hammer.md, Verdicts: 'Right within 5%: at least 80% of usable pairs within 5%, and the middle of the scenes within 5%'. lens_hammer.out.txt: 89% within 5%; middles of the scenes +0.00 to +0.02, in steps of .02. lens_hammer.jsonl.gz: 38 of 342 pairs lie outside 5%.
- Correction: So by our rule the focal length in the file is right within 5%, and by the middle pairs within about 2%. This is far less than the shift, which has another cause that we do not know.

Checked: I compared every number in the new sentences and in Tables S5 and S6 with cutouts, same_photos, shared_error, score_and_input, tumref_two_ways and lens_*.out.txt, with R2/parity.json, R2/PROTOCOL.md (Amendment 1) and rows N532 to N560: no wrong number found. I ran same_photos.py again; all of its output came out the same except the block on our own cut-photo runs, whose files are not on this Mac. I also recounted the pairs of lens_eth3d and lens_hammer (158 of 158 and 304 of 342 within 5%; HAMMER with scenes equal also 89%). From the same stored errors I counted, with the same draws, the models against MoGe-2 plus the constant in both ways, the constant per set, and the changes on DIODE. I read the loader and code/scale_targets.py (the statement in 5.4 on the 165 places holds) and tested the cut for other focal lengths with view() from cutouts.py. I checked the conclusions in the abstract, 1, 3.1, 3.2, 4.2, 5.1, 5.4, 5.5, 6, 7, S2, S4 and S8 against these values and against the rest of the paper. I opened CHECKS.md only after forming my own list, apart from one line that a text search showed me earlier. The points are faults of wording and logic; the only false statement is the one on DIODE in 3.2. Nothing in the repository was changed.
