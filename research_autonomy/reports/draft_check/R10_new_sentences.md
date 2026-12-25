# Draft 10, the new sentences read by two fresh agents (2026-12-24)
Reader A: numbers and logic, 22 points. Reader B: a critical outsider, 20 points. Many are the same. **All are taken over**, some in other words. None changes a verdict of X22.

The weighty ones: (1) MetricAnything's lead over MoGe-2 plus the constant is not shown without KITTI either (A4, B3). (2) "The size of the constant is not the reason for the harm" did not follow from its number (A7, B10). (3) c itself changes with the feeding on two sets; the draft spoke of the place part only (B6). (4) The largest Depth Pro 2 was not run on whole photos, and this was not said (B4). (5) The counting program was repaired after the run had begun, before a result was read; the draft said that all programs were fixed before (A3, B12). (6) The help of whole photos on NYUv2 without the camera was told, the new harm on DDAD not (A10, B7). (7) The average of four, named first in our own rules, was left out for the one with the larger gain (A8, B14).

Where the lead's words differ from the proposal: the conclusion joins A11 and B1; S8 adds the harm at .02 and .06 (counted by `code/x22/shared_after.py`); the abstract says "cropped" and "whole photos" and has again 1,920 characters.

Below, both lists as they came. S: sentence, F: fault, R: proposed repair.

A1 [wrong]
 S: Cut: the published errors, counted by the same program as the whole photos; its intervals differ from those of Table 5 by up to .5 because the draws differ.
 F: The number is wrong. Compared by program, all 14 shared cells of Table 5 and Table S7 have the same point values, but interval ends differ by up to .7: FoundationGeo-1.1 with the true camera ends at -1.7 in Table 5 and -2.4 in S7 (.7), UniK3D-L with the true camera starts at -18.6 and -19.2 (.6).
 R: its intervals differ from those of Table 5 by up to .7 because the draws differ.

A2 [wrong]
 S: In our own runs the photos of ETH3D, DDAD and HAMMER were 1,022 to 1,024 pixels wide; the settings for the benchmark that we found are 2,048, 1,400 and 1,664.
 F: Old sentence (note under Table S5) that X22 makes false. In X22 our cut photos of these sets were 2,048, 1,400 and 1,664 wide (code/x22/run.py, SIZE; 'fed' in the records), which is why control C1 gives the published errors back there too.
 R: In our older runs the photos of ETH3D, DDAD and HAMMER were 1,022 to 1,024 pixels wide; the settings for the benchmark that we found are 2,048, 1,400 and 1,664, and the cut photos of our last run (below) had these.

A3 [wrong]
 S: Rules, programs and a forecast were fixed before the run; three fresh agents had read the rules and programs.
 F: Not true for the counting program. The first job started at 21:08:07 (results/x22/log.txt); judge.py was repaired in two points at 21:09:16 (commit 2bc9051), after the third agent had read it. SPEC.md says so itself: 'repaired after the first stage was started and before any of its lines was read'.
 R: Rules, the program of the run and a forecast were fixed before the run, and three fresh agents had read them; two faults that the last of them found in the counting program were repaired after the run had begun and before any result was read.

A4 [misleading]
 S: *With unknown camera* MetricAnything stays ahead of MoGe-2 (14.9% [9.5, 20.2]) and of MoGe-2 plus the constant (7.7% [2.9, 12.4]), the latter not without DDAD, which it lists as training data (1.5% [−4.5, 7.0]).
 F: Incomplete. The lead over MoGe-2 plus the constant is not shown without KITTI either: 5.0 [-.1, 9.9] in after.out.txt, 5.0 [-.1, 10.0] in judge.out.txt; RESULT.md names it. S5 sends the reader to this place for exactly this question, and S8 does not give it.
 R: the latter not without DDAD, which it lists as training data (1.5% [−4.5, 7.0]), nor without KITTI (5.0% [−.1, 9.9]).

A5 [misleading]
 S: That of UniK3D-L is not shown either, with the lower end at 0 within the noise of the draws (9.5% [−.0, 18.1]), and no change is shown (−2.3 points [−5.0, .2]).
 F: SPEC.md, 'What the paper gets': all verdicts, whatever they are, in 5.5 beside Table 5; and where the six sets really run give another verdict, the paper gives both. Section 5.5 leaves out UniDepthV2-L (behind MoGe-2, but only with DIODE; behind MoGe-2 plus the constant) and the comparisons of UniK3D-L and FoundationGeo-1.1 with MoGe-2 plus the constant. They stand only in S8.
 R: Add after this sentence: UniDepthV2-L is behind MoGe-2 (−19.6% [−32.6, −8.1]), but not shown to be without DIODE, which was not run again (−10.6% [−23.6, 1.2]). Over MoGe-2 plus the constant UniDepthV2-L is behind, and UniK3D-L and FoundationGeo-1.1 are not shown ahead. Without DIODE all other verdicts are the same (Table S7).

A6 [misleading]
 S: This hangs on HAMMER, a set with seven places: without it the harm is not shown (1.9% [−1.7, 5.4]).
 F: SPEC.md, verdict 1: 'Always with the single sets beside it that have an interval without 0, in either direction.' Beside the verdict in 5.5 only KITTI is named, four points later. The clear harm on NYUv2, DDAD and HAMMER is only in S8.
 R: Add after this sentence: Set by set it does harm on NYUv2, DDAD and HAMMER and helps on KITTI (S8).

A7 [misleading]
 S: The size of the constant is not the reason for the harm: constants fitted on whole photos of the other sets, without the camera, do harm with it as well (17.6% [13.0, 22.7]).
 F: The number does not support the claim and points the other way. The constants fitted on whole photos are larger (.041 to .071, all but KITTI's above .0407) and do more harm, 17.6 instead of 6.7%. Counted from the records, the harm on whole photos grows with the size of the constant: 1.7% at .02, 6.7% at .0407, 14.6% at .06. What the count does show is that the harm does not come from fitting on cut photos.
 R: The harm does not come from .0407 having been fitted on cut photos: constants fitted on whole photos of the other sets, without the camera, do even more harm with it (17.6% [13.0, 22.7]).

A8 [misleading]
 S: The average of the five models gains 13.4% [8.2, 18.2] over MetricAnything on the whole and 12.4% [7.4, 16.9] on the cut photos.
 F: SHARED_RULES.md, reading 3, names two averages: first the average of the four models of Table 1, then all five. Only the second, with the larger gain, is printed. The first is the paper's own average: 11.2 [3.9, 17.5] whole, 11.5 [4.7, 17.5] cut. Also, 'the average of five models' elsewhere (5.1, S2, S5, S6) is another one, with Depth Pro 2 L and without MetricAnything. I counted both averages again from the records.
 R: The average of the four models of Table 1 gains 11.2% [3.9, 17.5] over MetricAnything on the whole and 11.5% [4.7, 17.5] on the cut photos, that of all five models run here 13.4% [8.2, 18.2] and 12.4% [7.4, 16.9].

A9 [misleading]
 S: With unknown camera the place part of the two lines (Table 4) is shown on the same five benchmarks: NYUv2 .76 [.66, .84], KITTI .49 [.34, .71], iBims-1 .65 [.47, .73], DDAD .46 [.26, .61] and HAMMER .78 [.19, .94].
 F: The interval of HAMMER is not of the kind that Table 4 prints. Table 4 says that HAMMER's interval is exact, from all possible draws (.77 [.04, .94]); this one comes from 10,000 random draws, and the same program gives [.09, .95] for the cut photos. Beside Table 4 it looks as if the lower end rose from .04 to .19. All 823,543 draws give .78 [.12, .94] on whole photos and [.04, .94] on cut ones. The verdict stays.
 R: DDAD .46 [.26, .61] and HAMMER .78 [.12, .94] (exact, as in Table 4).

A10 [misleading]
 S: Even without the camera it hurts on NYUv2 (−8.2% [−15.4, −1.1]) if the photos are cut, but not on the photos as stored (S8); on ETH3D this is open (−6.7% [−22.0, 10.0]).
 F: One-sided. It says that the harm without the camera goes away on whole photos of NYUv2, but not that a clear harm appears on whole photos of DDAD (-10.8 [-13.9, -7.7], cut -.7). Read alone, the sentence suggests that on whole photos no set is hurt without the camera.
 R: Even without the camera it hurts on NYUv2 (−8.2% [−15.4, −1.1]) if the photos are cut; on the photos as stored it hurts on DDAD instead (−10.8% [−13.9, −7.7], S8); on ETH3D this is open (−6.7% [−22.0, 10.0]). Then, for 'Both are from the published run': The values for NYUv2 and ETH3D are from the published run.

A11 [misleading]
 S: On whole photos we ran three of the five again, and only MetricAnything is shown ahead, so a paper should say how the photos were fed (section 5.5).
 F: The word 'so' puts the loss of both other leads down to the feeding. By the wording rules of SPEC.md the paper may say this only where the interval of the change excludes 0. That holds for FoundationGeo-1.1 (-7.1 [-9.6, -4.8]) and not for UniK3D-L (-2.3 [-5.0, .2]), for which the rule asks for 'no change shown either'.
 R: On whole photos we ran three of the five again, and only MetricAnything is shown ahead; the feeding changes the lead of FoundationGeo-1.1, while for UniK3D-L no change is shown. So a paper should say how the photos were fed (section 5.5). (Same words in PAPER_ENDINGS.md, section 11.)

A12 [misleading]
 S: For the published errors on the seven benchmarks we did not read the settings; our own run of MoGe-2 with unknown camera gives the same errors on four of them (S8).
 F: Old sentence in section 6 that says the same thing with an older number. Control C1 of X22 now gives the published errors of five models back on six benchmarks, without and with the camera, to within .0005 (middle photo of 179), also on ETH3D, DDAD and HAMMER, where the older run did not.
 R: For the published errors on the seven benchmarks we did not read the settings; our own runs of the five models of section 3.2 give the same errors on 179 photos of six of them, without and with the camera (S8).

A13 [unclear]
 S: This fits [1], where most of MoGe-2's too-near tendency goes away with the true camera.
 F: The new sentence before it ('On whole photos this is not so: it lowers the error on KITTI') has moved in between, so 'This' now points to the help on KITTI. That does not fit [1]: on whole photos of KITTI MoGe-2 stays too near with the true camera (mean signed error -.086, cut -.000).
 R: The harm on cut photos fits [1], where most of MoGe-2's too-near tendency goes away with the true camera.

A14 [unclear]
 S: The last two parts are later: MoGe-2 on 40 photos of KITTI ("What does it") and five models on whole photos; for the rest no depth model was run.
 F: These are not the last two parts of S8. 'Shared error and averaging' stands between them, and 'The camera of HAMMER' comes last.
 R: Two parts are later: MoGe-2 on 40 photos of KITTI ("What does it") and "Five models on whole photos"; for the rest no depth model was run.

A15 [small]
 S: *Where the changes come from:* mostly from KITTI, where the cut leaves 59% of the photo, and there mostly from MoGe-2 itself.
 F: Not true for one change in Table S7. For UniDepthV2-L with unknown camera the change is -7.7 points with all sets and still -4.1 [-7.1, -.8] without KITTI, so about half of it stays and is still shown.
 R: Add after 'changes by .5 points [−.3, 1.4] only.': For UniDepthV2-L with unknown camera about half of the change stays (−4.1 points [−7.1, −.8]).

A16 [small]
 S: Without KITTI the harm of the constant is 13.9% on cut and 13.3% on whole photos, and the lead of FoundationGeo-1.1 changes by .6 points [−1.6, 3.0].
 F: The first two numbers have no interval, against the paper's rule. And without KITTI FoundationGeo-1.1 has no lead that could change: -4.3 [-18.1, 7.0] on cut and -3.7 [-16.9, 7.2] on whole photos.
 R: Without KITTI the harm of the constant is 13.9% [10.3, 18.2] on cut and 13.3% [9.7, 17.6] on whole photos, and the gain of FoundationGeo-1.1, then not shown in either way, changes by .6 points [−1.6, 3.0].

A17 [small]
 S: On the seven benchmarks the unknown camera accounts for part of the error: with the true camera MoGe-2's size error falls from .141 to .092 (on whole photos from .132 to .098, S8), and without DIODE from .134 to .085.
 F: The numbers are right (after.out.txt), but S8 does not contain .098. It gives only .132 instead of .141, for unknown camera.
 R: In S8, for '(.132 instead of .141)': (.132 instead of .141; with the true camera it is worse, .098 instead of .092).

A18 [small]
 S: So an average over benchmarks can hang on how one of them is cut.
 F: The wording rule of RESULT.md and S8 itself ('We say "fed" and not "cut" in this part') keep 'cut' as the cause for MoGe-2 on KITTI only. This sentence draws a conclusion about averages from the X22 runs, where the number of pixels changes too.
 R: So an average over benchmarks can hang on how one of them is fed.

A19 [small]
 S: As far as we can tell, "unknown camera" photos were cut with the true one too; uncut, one of three leads we reran holds.
 F: 'One of three holds' says that the two others do not hold. The rule in SPEC.md is that 'not shown' never becomes 'no gain'; UniK3D-L has 9.5% [-.0, 18.1] with no change shown.
 R: uncut, one of 3 leads we reran is shown. (One character shorter: the abstract then has 1,919. Same words in PAPER_ENDINGS.md, section 11.)

A20 [small]
 S: As far as we can tell, the models saw photos that had been through the loader (section 3.2).
 F: Old sentence in 4.2 on the seven benchmarks. It no longer holds for all our runs there: in X22 five models saw the whole photos. The sentence before it also names only 'our own runs where we trained a model'.
 R: Except in our runs on whole photos (section 5.5) the models saw, as far as we can tell, photos that had been through the loader (section 3.2).

A21 [small]
 S: But on the ten sets of Table 4 its photo had been prepared with the true camera, so that the optical axis runs through the middle (section 3.2).
 F: Old definition of 'unknown camera' in 3.1. In the runs of 5.5 and Table S7 on whole photos 'unknown camera' is used for photos that were not prepared in this way.
 R: But on the ten sets of Table 4, except in the runs on whole photos (section 5.5), its photo had been prepared with the true camera, so that the optical axis runs through the middle (section 3.2).

A22 [small]
 S: The loader keeps 95% of these photos, but without the camera all five models put the stored photo nearer than the loader's, by .018 to .033.
 F: The two paragraphs of S8 that begin 'That UniDepthV2-L is behind' and 'Set by set,' hold results without a mark. All other paragraphs of this part with results have one.
 R: Add [E] after '.018 to .033.' and after 'none of the four is shown ahead with the true camera.'

A CHECKED: By program: all 56 cells of Table S7 against judge.out.txt. All agree; the four changes over MoGe-2 plus the constant were read by eye in the block VERDICTS. All 14 shared cells of Table 5 against Table S7: point values equal, interval ends compared.

From results/x22/records.jsonl.gz with my own loops: the point values of the constant and of all four models, cut and whole, without and with the camera; MoGe-2's and the four models' own errors on KITTI; the constants fitted with one set left out; the averages of four and of five models over MetricAnything; the exact interval of HAMMER's place part; the sizes of all photos fed. No fed size meets the fault of UniDepthV2's public code, so that sentence in 3.2 stands.

By reading: every new or changed number in the abstract, 1, 3.2, 5.3 to 5.6, 6, 7, S2, S4, S5 and S8 against judge.out.txt, after.out.txt, shared.out.txt, controls_1.out.txt, SPEC.md, RESULT.md and SHARED_RULES.md. Apart from the faults listed, numbers, intervals, signs, units, sets and models agree. The photo counts are right (3,554; 179; 783 and 217 of DDAD; 14 other runs), and so are place part .46 to .78 and 'no change shown on six sets'.

The audit sentence agrees with power_audit/RESULT.md, units.json and classify_out.txt: 43, 31, 17, 12, the larger network among the 12, and most of the 43 in rows of Tables 6 and 7. The HAMMER sentence agrees with ANSWERS.md.

Rules for the wording: kept, except where listed. The paper never says that the count of Table 5 was redone; DIODE is named as not run again; the check without DDAD and iBims-1 is given; the axis is not called the reason. 'Whole' and 'uncut' are used as section 3.2 defines them.

The abstract has exactly 1,920 characters. The times of the counting program's repair come from git and the run log.

Not checked: the page of [42] itself, the blind recount of X22, and older numbers of draft 9 that the new results do not touch.

B1 [misleading]
 S: On whole photos we ran three of the five again, and only MetricAnything is shown ahead, so a paper should say how the photos were fed (section 5.5).
 F: Section 7. It does not say which camera setting it means, and the text before it has just said "none did with the true camera". A reader can take MetricAnything as ahead with the true camera too. Table S7 has it clearly behind there on whole photos (-12.1 [-18.6, -6.7]). The conclusion also leaves out what RESULT.md says openly. On whole photos "none ahead with the true camera" hangs on HAMMER: without that set UniK3D-L leads by 17.7 [11.0, 23.8]. The conclusion names only the case where dropping HAMMER removes a lead (Depth Pro 2), not the new one where dropping it makes a lead appear. So the second control looks firmer than the evidence allows.
 R: On whole photos we ran three of the five again. With unknown camera only MetricAnything is shown ahead, with the true camera none, but without HAMMER UniK3D-L is (17.7% [11.0, 23.8]). So a paper should say how the photos were fed (section 5.5). [This is an "ending:" block, so PAPER_ENDINGS.md, section 11, needs the same change.]

B2 [unclear]
 S: On whole photos we ran three of the five again, and only MetricAnything is shown ahead.
 F: Section 1, contribution 1. It stands right after "none does with the true camera" and names no camera setting. It is true only with unknown camera. With the true camera MetricAnything is 12.1% [6.7, 18.6] behind on whole photos.
 R: On whole photos we ran three of the five again: with unknown camera only MetricAnything is shown ahead, with the true camera none.

B3 [misleading]
 S: *With unknown camera* MetricAnything stays ahead of MoGe-2 (14.9% [9.5, 20.2]) and of MoGe-2 plus the constant (7.7% [2.9, 12.4]), the latter not without DDAD, which it lists as training data (1.5% [−4.5, 7.0]).
 F: Section 5.5. RESULT.md says in the same line "without KITTI 5.0 [-.1, 9.9]" (after.out.txt gives the same). So the lead over the constant is not shown without KITTI either. The paper reports this nowhere: S8 speaks only of the lead over plain MoGe-2, and S5 sends the reader to 5.5 for this very question. On cut photos the lead stayed with every single set left out, so this is a real loss that the reader is not told.
 R: ..., the latter not without DDAD, which it lists as training data (1.5% [−4.5, 7.0]), and not without KITTI, there on the border (5.0% [−.1, 9.9]).

B4 [misleading]
 S: We ran these five, MoGe-2 and four that it is compared with, again on the whole photos of six benchmarks, with rules fixed first; on DIODE the loader changes nothing, and its published errors stay.
 F: Section 5.5. Nowhere does the paper say that the largest Depth Pro 2 was not run on whole photos. It has the biggest lead of Table 5 (23.7%, and 17.1% over the constant) and is one of the only two runs that beat the constant. An outsider reads "only MetricAnything is shown ahead" as if the other winner had dropped out. SPEC.md names this limit ("14 of the 18 runs were not run, Depth Pro 2 among them"). The same sentence also hides that every statement below of the form "hangs on" or "without KITTI/HAMMER/DDAD" was counted after the verdicts. RESULT.md and S8 say so; 5.5 says only "rules fixed first".
 R: We ran these five, MoGe-2 and four that it is compared with, again on the whole photos of six benchmarks, with rules fixed first; what a result hangs on we counted afterwards. On DIODE the loader changes nothing, and its published errors stay. The other 14 of the 18 runs, among them the largest Depth Pro 2, were not run, so the counts "five, two, none" hold for cut photos only.

B5 [misleading]
 S: This hangs on HAMMER, a set with seven places: without it the harm is not shown (1.9% [−1.7, 5.4]).
 F: Section 5.5. Two of the new main answers hang on HAMMER: the harm of the constant with the true camera, and "none ahead with the true camera". The only warning given is "seven places". S8 says something weightier: with the true camera all 23 published runs come out too far on HAMMER, for a cause that the authors do not know. The whole-photo runs repeat it (mean signed error +.17 to +.26 for all five models, judge.out.txt). A constant that moves everything farther must do harm on such a set. The reader of 5.5 needs this to weigh the harm, and does not get it.
 R: This hangs on HAMMER, a set with seven places where all runs with the true camera come out too far and we do not know why (S8): without it the harm is not shown (1.9% [−1.7, 5.4]).

B6 [misleading]
 S: On none of the six sets is a change shown.
 F: S8, "The shared error is there on whole photos too". This is true of the place part only, and the paper never gives c itself on whole photos, although c is its first measure of the shared part (section 3.3) and stands in Table 4. shared.out.txt has it: on NYUv2 c falls from .40 [.24, .52] to .20 [.03, .35]. I counted the paired change with the same program: -.19 [-.25, -.13], so a change of c is shown there. With the true camera c on KITTI goes from -.28 [-.56, .01] to .78 [.73, .83]. That also changes the sentence in 5.3 that c is "clearly above 0 on only four" sets with the true camera. As it stands, the text suggests that nothing about the shared error depends on the feeding. RESULT.md does not mention c either.
 R: On none of the six sets is a change of the place part shown. c itself does change on two: on NYUv2 from .40 [.24, .52] to .20 [.03, .35], and with the true camera on KITTI from −.28 [−.56, .01] to .78 [.73, .83].

B7 [misleading]
 S: Even without the camera it hurts on NYUv2 (−8.2% [−15.4, −1.1]) if the photos are cut, but not on the photos as stored (S8); on ETH3D this is open (−6.7% [−22.0, 10.0]).
 F: Section 5.5, "What the constant does". Only the good half of the finding stands in the main text. On stored photos the harm on NYUv2 turns into a gain (11.4% [5.0, 17.2]), but a new clear harm appears on DDAD (-10.8% [-13.9, -7.7]; on cut photos -.7%). RESULT.md stresses that the equal averages (7.9 and 7.8) hide these two opposite changes. A reader of 5.5 concludes that whole photos remove the harm without the camera.
 R: Even without the camera it hurts on NYUv2 (−8.2% [−15.4, −1.1]) if the photos are cut. On the photos as stored it helps there (11.4% [5.0, 17.2]) but hurts on DDAD (−10.8% [−13.9, −7.7], S8). On ETH3D this is open (−6.7% [−22.0, 10.0]). The values for cut photos are from the published run; our own run gives −8.1 and −8.6% (Table S2). [E]

B8 [misleading]
 S: On whole photos this is not so: it lowers the error on KITTI (below). [E, P] This fits [1], where most of MoGe-2's too-near tendency goes away with the true camera.
 F: Section 5.5, "What the constant does". The new sentence was put between "it raises MoGe-2's error on all ten sets" and "This fits [1]". Now "This" points to the help on KITTI, which is the opposite of what fits [1]: on whole KITTI photos the too-near tendency does not go away with the true camera (mean signed error -.086).
 R: Swap the two sentences: "This fits [1], where most of MoGe-2's too-near tendency goes away with the true camera. On whole photos the constant lowers the error on KITTI instead (below). [E, P]"

B9 [misleading]
 S: For MoGe-2 on KITTI we also know the step that matters: the cut (S8).
 F: Section 5.5 claims a cause more widely than it was shown. The step test (X17) ran on 40 photos and on the MoGe-2 that also predicts surface normals. S8 itself says "Section 5 uses the version without normals". The numbers just before this sentence (.199, .143, .036, .088) are for the version without normals, for which no step was tested. S8 also says that what in the cut does it stays open.
 R: For the MoGe-2 that also predicts surface normals we tested the steps on 40 photos of KITTI: most of the change comes from the cut (S8).

B10 [misleading]
 S: The size of the constant is not the reason for the harm: constants fitted on whole photos of the other sets, without the camera, do harm with it as well (17.6% [13.0, 22.7]).
 F: S8. The conclusion does not follow. The refitted constants are larger (best one over all seven sets .059, against .0407) and do more harm (17.6 against 6.7%). So the size of the constant plainly matters for the harm. What the count shows is something else: the harm does not come from the constant having been fitted on cut photos. RESULT.md has the same wording.
 R: That the constant was fitted on cut photos is not the reason for the harm: constants fitted on whole photos of the other sets, without the camera, do even more harm with it (17.6% [13.0, 22.7]).

B11 [misleading]
 S: As far as we can tell, "unknown camera" photos were cut with the true one too; uncut, one of three leads we reran holds.
 F: Abstract. (1) "one of three ... holds" says that two leads fell. The evidence is "not shown" for both, and for UniK3D-L no change is shown and the lower end lies on 0 (above 0 in 18 of 20 other draws). SPEC.md forbids turning "not shown" into "no gain". (2) Without the paper, "cut with the true one" cannot be understood. Two sentences earlier "cuts" means less error, and there "uncut photos" is used before the reader learns that any photo was cut.
 R: "As far as we can tell, "unknown camera" photos were cropped with the true one too; uncut, one of three leads rerun is shown." And earlier "(whole photos 6.7% [4.0, 9.7], hanging on one set)" for "(uncut photos 6.7% ...". To pay for the 4 characters: "to beat the best of five we ran" for "to beat the best of five models we ran". Counted: 1,917 characters. [PAPER_ENDINGS.md, section 11, needs the same change.]

B12 [wrong]
 S: Rules, programs and a forecast were fixed before the run; three fresh agents had read the rules and programs.
 F: S8. Not true for the counting program. The first jobs started at 21:08:07 (results/x22/log.txt). judge.py was changed at 21:09:16 (commit 2bc9051), and SPEC.md says so: "two in judge.py, repaired after the first stage was started and before any of its lines was read". It is harmless, but a paper that lists its own departures should not claim more than its log.
 R: Rules, programs and a forecast were fixed before the run, except for two repairs to the counting program, made just after the start and before any error was read; three fresh agents had read the rules and programs.

B13 [wrong]
 S: its intervals differ from those of Table 5 by up to .5 because the draws differ.
 F: S8, caption of Table S7. Two ends differ by more. FoundationGeo-1.1 with the true camera has −1.7 in Table 5 and −2.4 in Table S7 (.7), and UniK3D-L with the true camera has −18.6 and −19.2 (.6). The slip is slight and changes no verdict.
 R: its intervals differ from those of Table 5 by up to .7 because the draws differ.

B14 [unclear]
 S: The average of the five models gains 13.4% [8.2, 18.2] over MetricAnything on the whole and 12.4% [7.4, 16.9] on the cut photos.
 F: S8. The headline of the paper is the average of four models (Table 1), and section 5.1 says that for uncut photos there is only one room of TUM-Ref. X22 did count exactly this average on seven benchmarks: 11.2 [3.9, 17.5] on whole and 11.5 [4.7, 17.5] on cut photos (RESULT.md, shared.out.txt). The paper leaves it out and gives another average. A reader will also mix up this "average of the five models" with the "average of five models" of 5.1, which has Depth Pro 2 L and not MetricAnything. Nor does the text say that the mean of signed errors was taken, not the error of an averaged map (SHARED_RULES.md: "close to, not the same as").
 R: The average of the four models of Table 1 gains 11.2% [3.9, 17.5] over MetricAnything on the whole and 11.5% [4.7, 17.5] on the cut photos, that of all five models run here 13.4% [8.2, 18.2] and 12.4% [7.4, 16.9]. Here an average is the mean of the signed errors, which is close to the error of the averaged map but not the same.

B15 [small]
 S: That of UniK3D-L is not shown either, with the lower end at 0 within the noise of the draws (9.5% [−.0, 18.1]), and no change is shown (−2.3 points [−5.0, .2]).
 F: Section 5.5. RESULT.md is more open: the lower end is above 0 for 18 of 20 other seeds, and only the rule fixed first keeps the verdict at "not shown". The count "only MetricAnything is shown ahead" in sections 1 and 7 rests on this line, so the reader should see how thin it is.
 R: That of UniK3D-L is not shown either, but only just: the lower end lies at 0 (9.5% [−.0, 18.1]) and was above it in 18 of 20 other draws; no change is shown (−2.3 points [−5.0, .2]).

B16 [small]
 S: The lead of FoundationGeo-1.1 is not shown (4.2% [−6.8, 13.7]), and the feeding changes it, by −7.1 points [−9.6, −4.8].
 F: Section 5.5. Four models were compared, but the bullet on unknown camera reports three. UniDepthV2-L (behind, -19.6 [-32.6, -8.1], changed by the feeding by -7.7 points) stands only in S8. SPEC.md promised "all verdicts, whatever they are, in 5.5 beside Table 5", and S4 does not list this departure. UniDepthV2-L is also the exception to "mostly from KITTI": without KITTI its change is still -4.1 points [-7.1, -.8].
 R: Add after the sentence on UniK3D-L: "UniDepthV2-L is behind (−19.6% [−32.6, −8.1]), but not clearly without DIODE, which was not run again (−10.6% [−23.6, 1.2])."

B17 [small]
 S: So an average over benchmarks can hang on how one of them is cut.
 F: Section 5.5. S8 says "We say 'fed' and not 'cut' in this part, because the number of pixels changes too", and RESULT.md keeps "the cut" as a cause for MoGe-2 on KITTI only. The averages here include other models, so this sentence names a cause that was not separated for them.
 R: So an average over benchmarks can hang on how the photos of one of them are fed.

B18 [unclear]
 S: That depth was not taken by a sensor: the makers drew it from scans of the objects and the room, placed with a robot arm, and in part, for large things and the background, by hand [42].
 F: S8, HAMMER. It reads as if part of the depth had been drawn by hand, or as if the room had been placed with a robot arm. By ANSWERS.md the depth was rendered by computer from 3D scans. Small objects were placed with the robot arm; large ones and the background were moved by hand until they fitted the photos.
 R: That depth was not taken by a sensor: the makers computed it from 3D scans of the objects and the room. They found the place of the small objects with a robot arm, and moved the large things and the background into place by hand [42].

B19 [small]
 S: Another agent, with rules fixed first, went through 43 tests that our records call killed or failed, most of them those of Tables 6 and 7: 31 have an interval wholly on the failing side of their own bar, but 17 of these tried a weaker stand-in for the idea, such as frozen features or a small network.
 F: Section 5.6. "With rules fixed first" is said, but not that the audit missed its own mark. RESULT.md opens with "KILL", because 72% lies under the 80% that was set for letting the count of rejections stand. The paper elsewhere reports such marks. The number that a reader wants, 14 of 43 that speak against the idea itself, is also left for them to work out.
 R: After "their own bar" insert "(72%; our mark for letting the count stand was 80%)", and after "or a small network" insert ", so 14 of the 43 speak against the idea itself".

B20 [small]
 S: The last two parts are later: MoGe-2 on 40 photos of KITTI ("What does it") and five models on whole photos; for the rest no depth model was run.
 F: S8, first paragraph. These are not the last two parts of S8. After "What does it" come "Shared error and averaging", "Five models on whole photos" and "The camera of HAMMER". A reader looks in the wrong place.
 R: Two parts are later: MoGe-2 on 40 photos of KITTI ("What does it") and "Five models on whole photos"; for the rest no depth model was run.

B CHECKED: I read the abstract, sections 1, 3.2, 5.3 to 5.6, 6, 7 and S8 without the sources first, and also 3.1, 3.3, 3.4, 4, 5.1, 5.2, S1 to S7. Then I checked them against SPEC.md, RESULT.md, SHARED_RULES.md, judge.out.txt, after.out.txt, shared.out.txt, controls_1.out.txt and log.txt of X22, X17 RESULT.md, the audit's RESULT.md, RULES.md and classify_out.txt, ANSWERS.md (HAMMER), DECISIONS D146 to D152 and the git history.

In order: every new whole-photo number in 5.3, 5.5, 6, S2 and S8, and Table S7, was compared by eye with the output files. All agree except the ".5" in the caption of Table S7. The abstract has 1,920 characters; with my wording it has 1,917. The paper says openly that DIODE was not run again, that NYUv2 and most of DDAD are stored as crops, that the harm of the constant hangs on HAMMER, and that a wrong truth would look the same on whole photos. The numbers of the audit sentence (43, 31, 17, 12) are right, and most of the 43 tests do belong to Tables 6 and 7.

Two small counts of my own, on stored records, no model run (scripts in /private/tmp/claude-501/s/926784174036/scratchpad/readers10/: readerB.py, readerB2.py):
1. The paired change of c from cut to whole photos. On cut photos the program gives Table 4 back. Shown for NYUv2 with unknown camera, -.19 [-.25, -.13]. With the true camera it is shown for KITTI, +1.06 [.77, 1.35], and small for NYUv2, +.06 [.02, .10]. These changes are in no result page yet, so another agent should count them before they are printed; the values of c themselves are in shared.out.txt.
2. The truth scatter of Table 4 on whole photos. The picture stays the same: DDAD .033 and NYUv2 .054 would still give the whole place part, KITTI and iBims-1 still not. No fault there.

Not checked: the numbers in 5.2, S1, S3, S6 and S7, the references, and older numbers of Tables 3 to 7 beyond what X22 gives back.

# The repairs, read and recounted once more (22:38 EST)
Agent C read the repaired sentences: 12 points, all taken over, some in other words. The weighty one (C1): that the leads of FoundationGeo-1.1 and UniK3D-L are not shown on whole photos hangs on ETH3D; without it both are ahead. It stood in `after.out.txt` and both the lead and the first two readers had missed it. It is now in sections 1, 5.5, 6 and 7. Agent D counted the late numbers again with a program of its own, without seeing ours: no difference beyond rounding. After these last 12 repairs only the lead has read the sentences again.

C1 [misleading]
 S: The lead of FoundationGeo-1.1 is not shown (4.2% [−6.8, 13.7]), and the feeding changes it, by −7.1 points [−9.6, −4.8]. That of UniK3D-L is not shown either, but only just: the lower end lies at 0 (9.5% [−.0, 18.1]) and was above it in 18 of 20 repeats of the draws. No change is shown (−2.3 points [−5.0, .2]).
 F: Section 5.5, second bullet on whole photos. The repairs now say on which set each verdict hangs: MetricAnything's lead over the constant on DDAD and KITTI, 'none ahead with the true camera' on HAMMER. The same count for these two verdicts is missing. By after.out.txt, without ETH3D both models are ahead of MoGe-2 on whole photos: FoundationGeo-1.1 12.6 [3.2, 20.9], UniK3D-L 17.1 [7.2, 26.2]. UniK3D-L is also ahead without NYUv2, DDAD or HAMMER. So 'only MetricAnything is shown ahead' (sections 1 and 7) hangs on ETH3D, a set with ten places. The paper says this nowhere, and RESULT.md does not either.
 R: Add after 'No change is shown (−2.3 points [−5.0, .2]).': 'Both verdicts hang on ETH3D, a set with ten places: without it both models are ahead (12.6% [3.2, 20.9] and 17.1% [7.2, 26.2]).' (Source: after.out.txt, lines 'without ETH3D'; two new rows in NUMBERS.md.)

C2 [misleading]
 S: With unknown camera only MetricAnything is shown ahead; the feeding changes the lead of FoundationGeo-1.1, and for UniK3D-L no change is shown.
 F: Section 7. (1) It reads as if the feeding changed one of the three leads. It changes two: MetricAnything's lead over MoGe-2 falls as well, from 20.6 to 14.9%, change −5.6 points [−6.9, −4.4] (judge.out.txt, Table S7). (2) 'The feeding' is not explained in this section, and the sentence does not say in which direction the lead changes.
 R: With unknown camera only MetricAnything is shown ahead; its lead and that of FoundationGeo-1.1 are smaller than on cut photos, and for UniK3D-L no change is shown. (An 'ending:' block: the same words in PAPER_ENDINGS.md, section 11, and in code/endings_test.py.)

C3 [unclear]
 S: With the true camera none is shown ahead, but without the set HAMMER UniK3D-L is.
 F: Section 7. At first reading 'the set HAMMER UniK3D-L is' runs two names together, and the verb at the end has nothing beside it. A reader must go back to see which name is the data set and which the model.
 R: With the true camera none is shown ahead; if the set HAMMER is left out, UniK3D-L is. (The same words in PAPER_ENDINGS.md, section 11, and in code/endings_test.py.)

C4 [unclear]
 S: As far as we can tell, "unknown camera" photos were cropped with the true one too; on whole ones 1 of 3 leads rerun is shown.
 F: Abstract. An outsider cannot follow the second half. 'Whole ones' has to be worked out, 'leads rerun' reads like a verb, and 'is shown' has not yet been used in the abstract in the sense of 'interval above 0'. The abstract's own word for that is 'clear' ('did not clearly beat', 'not clearly on two').
 R: As far as we can tell, even "unknown camera" photos were cropped with the true one; uncropped, 1 of 3 rerun leads is clear. (Counted: the abstract then has 1,918 characters. The same words in PAPER_ENDINGS.md, section 11.)

C5 [unclear]
 S: For UniDepthV2-L with unknown camera about half of the change stays (−4.1 points [−7.1, −.8]).
 F: Section 5.5, 'Where the changes come from'. 'The change' has not been given: section 5.5 says only that UniDepthV2-L is behind, and its change of −7.7 points stands only in Table S7. The sentence before is about the harm of the constant, so a first reader takes 'the change' for that.
 R: The gain of UniDepthV2-L with unknown camera still changes by −4.1 points [−7.1, −.8] then, about half of the −7.7 points with all sets.

C6 [unclear]
 S: We ran these five, MoGe-2 and four that it is compared with, again on the whole photos of six benchmarks, with rules fixed first; most of what a result hangs on we counted afterwards.
 F: Section 5.5. The end cannot be read at first go: the object comes first, 'hangs on we counted' runs together, and it is not said that this means counts with one set left out.
 R: We ran these five, MoGe-2 and four that it is compared with, again on the whole photos of six benchmarks, with rules fixed first; most of the counts with single sets left out were added afterwards.

C7 [unclear]
 S: On whole photos the harm of the constant with the true camera falls from 15.3 to 6.7% and hangs on one set, and of three leads that we ran again one is shown (section 5.5).
 F: Section 6, '"Unknown camera" is not a photo from an unknown camera'. This is the fault of points B1 and B2, repaired in sections 1 and 7 but not here. The sentence has just spoken of the true camera and names no setting for the leads. With the true camera none of the three is shown.
 R: On whole photos the harm of the constant with the true camera falls from 15.3 to 6.7% and hangs on one set; with unknown camera, one of the three leads that we ran again is shown (section 5.5).

C8 [small]
 S: What the averages of that run hang on was counted after its results were known.
 F: S4. It now contradicts the repaired sentence in S8: 'we counted afterwards, except for the counts without DIODE, without KITTI, and without DDAD and iBims-1, which our rules had named'. S8 is right (SPEC.md names these counts; they are in judge.out.txt).
 R: Most of the counts on what the averages of that run hang on were made after its results were known (S8).

C9 [small]
 S: c, which also counts the common offset of a set, does change, as we counted later: on NYUv2 it falls from .40 [.24, .52] to .20 [.03, .35], and with the true camera it rises on KITTI from −.28 [−.56, .01] to .78 [.73, .83].
 F: S8. The interval of the change itself is missing (N647 stands in the comment, but its number is not in the text). The two intervals printed for NYUv2 overlap, so a reader cannot see why the change counts as shown. A third shown change is left out: NYUv2 with the true camera, +.06 [.02, .10] (shared_after.out.txt).
 R: c, which also counts the common offset of a set, does change, as we counted later: on NYUv2 it falls from .40 [.24, .52] to .20 [.03, .35], a change of −.19 [−.25, −.13]. With the true camera it rises on KITTI from −.28 [−.56, .01] to .78 [.73, .83], a change of 1.06 [.78, 1.34], and on NYUv2 by .06 [.02, .10].

C10 [small]
 S: The harm does not come from .0407 having been fitted on cut photos: constants fitted on whole photos of the other sets, without the camera, are larger and do more harm with it (17.6% [13.0, 22.7]).
 F: S8. 'Are larger' is not true for all sets. Counted again with the program's own functions, the constants are .051 to .071 for six of the seven sets, but .0405 for KITTI, just under .0407. Point A7 had named this exception; the repair dropped it.
 R: The harm does not come from .0407 having been fitted on cut photos: constants fitted on whole photos of the other sets, without the camera, are larger for every set but KITTI and do more harm with it (17.6% [13.0, 22.7]).

C11 [small]
 S: Over MoGe-2 plus the constant it is behind, and UniK3D-L and FoundationGeo-1.1 are not shown ahead.
 F: Section 5.5. 'Over ... it is behind' contradicts itself at first reading, and 'it' comes right after a clause about DIODE.
 R: UniDepthV2-L is also behind MoGe-2 plus the constant; UniK3D-L and FoundationGeo-1.1 are not shown ahead of that either.

C12 [small]
 S: Except in our runs on whole photos (section 5.5), the models saw, as far as we can tell, photos that had been through the loader (section 3.2).
 F: Section 4.2. The new exception is not complete. S8 also uses older runs of ours on the uncut photos of 191 photos of four of these benchmarks (Table S6), and the run on 40 photos of KITTI. The exception in 3.1 has the same gap.
 R: Except in our runs on whole photos (sections 5.5 and S8), the models saw, as far as we can tell, photos that had been through the loader (section 3.2). (In 3.1 likewise: 'except in the runs on whole photos (sections 5.5 and S8)'.)

C CHECKED: Commit 4c592b5, draft 10. I read all 42 points against the word-by-word diff and the text as it now stands.

ANSWERED: all 42 points have a repair in the text. Points A4/B3, A5/B16, A6, A8/B14, A9, A10/B7, A12, A13/B8, A14/B20, A16 to A18, A21, A22, B4, B5, B9, B15 and B17 to B19 are answered without a new fault in fact. Points A1/B13, A2 and A3/B12 are right too: I compared the interval ends of Table 5 and Table S7 again and the largest difference is .7. Left over or newly brought in: A7/B10 (the exception KITTI was dropped), A11/B1 (MetricAnything's own change is not said; hard wording), B2 (the same fault still stands in section 6), B6 (the interval of the change is not printed), A19/B11 (wording of the abstract), A15 (the change it speaks of is not given in 5.5), A20 (the exception is not complete), and one contradiction between S4 and S8.

NUMBERS: I compared every number in the repaired sentences by eye with judge.out.txt, after.out.txt, shared.out.txt, shared_after.out.txt, RESULT.md and SPEC.md of X22, with the audit's RESULT.md (43, 31, 72%, 80%, 17, 14, 12) and with ANSWERS.md, part HAMMER. All agree in value, sign and interval. By SPEC.md the counts without DIODE, without KITTI, and without DDAD and iBims-1 had been named before the run, so S8 is right there. The place part .46 to .78 holds for cut and for whole photos.

OWN COUNT: the constants fitted on the other six sets, whole photos, unknown camera, with judge.py's own functions on the stored records: NYUv2 .0668, KITTI .0405, ETH3D .0709, iBims-1 .0592, DDAD .0700, DIODE .0509, HAMMER .0564. Script: /private/tmp/claude-501/s/926784174036/scratchpad/repairs10/k.py. No model was run, nothing in the repository was changed.

ABSTRACT: 1,920 characters, counted; with my sentence 1,918. code/endings_test.py passes on the present state.

READING: the repaired sentences in section 1 can be followed at first reading. In the abstract, 5.5 and 7 only the listed sentences stop a new reader.

NOT CHECKED: older numbers that the repairs do not touch, the page of [42] itself, and the references.

D CHECKED: No number in the two S8 paragraphs that falls under (a) to (d) differs by more than rounding. All point values agree at the printed precision. Over four random seeds the interval ends differ by at most about .01 for c and about .3 points for gains.

METHOD. I wrote my own program, /private/tmp/claude-501/s/926784174036/scratchpad/repairs10/count.py, and had its results before opening S8, NUMBERS.md or any X22 output. I never opened shared.py, shared_after.py or after.py. All 5 models have every photo of the six rerun sets in frame W with cameras U and K; there are no gaps or repeats, and the stored places equal place(). DIODE uses the published errors. Intervals are from seed 7. HAMMER uses all 7^7 draws in (a) and (b), where the 7 draws with one place only have no place part and are left out. In (c) and (d) HAMMER uses 10,000 random draws like the other sets.

(a) Camera unknown: cut | whole | change
c:
- NYUv2 .397 [.231, .523] | .204 [.030, .348] | -.193 [-.255, -.129]
- KITTI -.319 [-.708, -.043] | -.402 [-.680, -.209] | -.083 [-.191, .063]
- iBims-1 .695 [.450, .809] | .622 [.460, .715] | -.073 [-.133, .071]
- DDAD .612 [.465, .718] | .525 [.325, .669] | -.087 [-.322, .127]
- HAMMER .603 [-.360, .883] | .607 [-.300, .879] | .004 [-.023, .065]
- ETH3D .087 [-.512, .659] | .108 [-.462, .659] | .021 [-.018, .064]
Place part:
- NYUv2 .772 [.687, .837] | .760 [.663, .836] | -.012 [-.049, .023]
- KITTI .686 [.303, .814] | .494 [.341, .715] | -.192 [-.308, .182]
- iBims-1 .730 [.466, .823] | .646 [.475, .731] | -.084 [-.141, .066]
- DDAD .495 [.303, .627] | .459 [.249, .614] | -.035 [-.157, .094]
- HAMMER .767 [.037, .937] | .778 [.119, .938] | .011 [-.010, .078]
- ETH3D .198 [-.516, .668] | .208 [-.498, .676] | .011 [-.038, .039]
The place part is shown on whole photos on the five sets the draft names and not on ETH3D. No change of the place part is shown on any of the six sets. The draft's DDAD lower end is .26; mine is .249 to .253 over four seeds, which is inside the tolerance.

(b) True camera: cut | whole | change
- KITTI c -.277 [-.562, .006] | .781 [.725, .827] | 1.058 [.778, 1.346]
- KITTI place part .658 [.386, .817] | .644 [.414, .788] | -.013 [-.158, .171]
- NYUv2 c .064 [-.087, .192] | .120 [-.013, .234] | .056 [.020, .097]
- NYUv2 place part .778 [.684, .848] | .788 [.709, .846] | .010 [-.012, .034]

(c) MoGe-2 plus k against plain MoGe-2, true camera, whole photos, seven sets
- k = .02: -1.70% [-3.14, -.33]
- k = .0407: -6.71% [-9.82, -3.96]
- k = .06: -14.57% [-19.49, -10.37]

(d) Mean of four models against MetricAnything, camera unknown, seven sets
- cut 11.51% [4.45, 17.40]
- whole 11.19% [3.67, 17.46]
- change -.32 points [-1.85, 1.27]

BEYOND THE TASK. After reading S8 I also recounted most of the other numbers in the two paragraphs, and they agree:
- Average of five models over MetricAnything: 13.44 [8.10, 18.22] whole, 12.39 [7.35, 16.99] cut.
- Harm of .0407 without KITTI: 13.86 cut, 13.34 whole.
- Change of the FoundationGeo gain without KITTI: .60 [-1.65, 2.89].
- MetricAnything over MoGe-2, smallest with one set left out (KITTI): 9.38 [3.58, 15.39].
- Size errors: MetricAnything .112 both ways; MoGe-2 .141 cut and .132 whole with camera unknown, .092 and .098 with the true camera.
- Constants fitted on whole photos of the other sets: 17.61 [13.04, 22.80].
- KITTI made smaller, middle absolute move: .0381 (UniDepthV2-L) and .0162 (UniK3D-L).

TWO REMARKS ON WORDING, not number faults:
1. The draft says c on NYUv2 falls from .40 to .20 and names a rise with the true camera only on KITTI. With the true camera c on NYUv2 also changes, and the other way: .06 to .12, change +.06 [.02, .10]. The draft does not say this; the project's own shared_after.out.txt has the same value.
2. The draft says constants fitted on whole photos of the other sets 'are larger' than .0407. In my fit (smallest mean |e|, which gives the draft's 17.6%) that holds for six of seven sets (.051 to .071). For KITTI the constant is .0404, about equal to .0407.

