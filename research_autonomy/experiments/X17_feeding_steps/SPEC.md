# X17: which step of the feeding makes MoGe-2 differ on KITTI?

Written 2026-12-24, before any photo of this test went through the model. The owner's yes, word for word: "Run it" (`context/driver/OWNER_2026-12-24.md`): MoGe-2 only, 40 photos of KITTI already used, the Rutgers cluster, about .1 GPU hour, rules fixed first.

**Question.** On the same 40 photos MoGe-2 comes out .085 farther without the camera and .079 nearer with it when we feed it our old way (uncut photo, X16) than in the published runs (photo cut by the loader of the MoGe benchmark). (Photos equal, as in X16; with drives equal, as counted below, .082 and .083.) Which step does that? X16 names the cut as the main suspect, by exclusion only.

**Status of the evidence.** Exposed photos; both ends of the chain are known; one model, one data set. [E], description of a cause for these photos only. It can support or reject the suspicion in S8 of the paper, nothing more. No other model, no other data.

## What is run
Model: `moge-2-vitl-normal`, sha256 280741fd..., the file of the old runs (checksum of the file itself computed on the cluster; the name of its storage block there, 10b60468..., also in `reports/weights.csv`, is not its sha256). Full precision. Photos: the 40 photos of KITTI in `cohort_v1.json`, 28 drives, read from the stored files of the MoGe benchmark on the cluster (nothing is downloaded).

Frames, all made from the stored photo of about 1242 x 375:

| Name | What the model sees |
|---|---|
| W | the whole photo |
| T | turned by the loader so that the optical axis is in the middle; shape of the whole photo |
| C | the middle of the whole photo, 2:1 (750 x 375), pixels untouched, no turn |
| L | the loader's own output, turned and cut, 750 x 375 (the published feeding) |
| S | the middle strip: as wide as C, in the shape of the whole photo (750 x 226). Description only |

Each of W, T, C, L with 1,800 and with 3,600 image tokens. Besides: A0 = W enlarged to a shorter side of 384 pixels as in the old runs, 1,800 tokens; S with 3,600; L with as many tokens per pixel as W has at 3,600 (about 2,174). In all 11 settings, each without the camera (U) and with the true field of view (K). As a control, W and L at 3,600 also with a focal length 1.10 times the true one (no further pass of the network).

Two scores. *New* (section 3.1 of the paper): median of ln(prediction/truth) over all measured points of the frame, no mask. *Old*: only where the model's own mask is on and the truth lies in .1 to 80 m; ln of the ratio of the medians. *Window*: the new score of W, but only on the pixels that C shows; same pixels, same truth as C.

## Gates. If one fails, no verdict is given
- **G1** The 40 photos are the ones of the old runs: same file names, same size; the checksum of the pixels is compared and the number of matches reported (another JPEG decoder may differ in the last bit).
- **G2** A0 with the old score gives the stored old errors: middle size of the difference at most .01, for U and for K.
- **G3** L at 3,600 with the new score gives the published errors of `moge2_vitl_normal`: middle size of the difference at most .002, for U and for K. (For K this has not been looked at before. If it holds, the published run with the camera was fed with the loader's photos too.)
- **G4** With the focal length 1.10 times too long the depth moves farther by .04 to .11 (middle photo), on W and on L. Otherwise the camera does not reach the model as we think. (The shortlist of the directions review expects .07 to .08.)

## Counting
Drives count equally, photos equally within a drive. 95% intervals: the 28 drives drawn again 10,000 times, seed 20261225, the same draws everywhere. All differences are paired by photo.

For U and K apart:
- **Gap** = new score of L at 3,600 minus old score of A0.
- **Chain** (adds up to the gap exactly): score rule (A0 old to new), size of the input (A0 to W 1,800), tokens (W 1,800 to 3,600), what is scored (W 3,600: all points to window), what is seen (window of W to C), turn (C to L). At the same number of tokens the cut photo gets 1.66 times as many tokens per pixel; that is part of "what is seen".
- **Effect of cropping** = mean of the four differences C−W and L−T, at 1,800 and at 3,600 tokens, new score. It holds both what is seen and what is scored; the two parts are always printed with it (W to its window, window to C, mean of 1,800 and 3,600 tokens).
- **Share** = effect of cropping / gap.

## Verdicts, fixed now
1. For U and K apart: **"mostly the cut" (what is seen and what is scored together)** if the lower end of the share is above .5; **"mostly not the cut"** if its upper end is below .5; otherwise **"not decided"**. If the interval of the gap holds 0, there is no gap to explain and no verdict. If "what is scored" is the larger part, the text says that the choice of scored points does it, not what the model sees.
2. The constant's gain with the true camera (MoGe-2 plus .0407 over MoGe-2, new score, K, 3,600 tokens): **"the cut turns its sign"** if the interval is above 0 on W and below 0 on C. "Through what the model sees" is added only if the gain on W, scored in the window, also has its interval above 0; otherwise "scored points included". Else "not shown".

Everything else is description: the chain, the turn (T−W, L−C), S, the cut at equal tokens per pixel (T to L with 2,174), the field of view that the model assumes without the camera.

**What the paper will say.** S8, "What does it", gets the verdicts whatever they are. The words "main suspect" are replaced for a camera setting by its verdict; with "no gap" or a failed gate S8 says that the test was run, gave no verdict, and why. The text never says "alone" or that the missing sides, the shape or the larger picture does it: this test does not separate them. Section 5.5 may get half a sentence. No verdict is carried over to other sets or models.

**Expected by the lead, before the run:** mostly the cut, U 80%, K 90%; the sign turned 80%; "what is seen" larger than "what is scored" 75%.

## Limits of the run
- Hard stop after 8 minutes on the GPU in all: 2 for a test of the program with a made-up picture, 6 for the photos. All 11 settings for all 40 photos, or no verdict.
- One run. A repeat only for a program error, and it is written down here.

## Before the run
- Checked on the cluster's processor, no model: all 40 photos have the size and, pixel for pixel, the content of the old runs; L is identical to our stored cut photos (`data/mb`); the window of W and C are the same pixels in all 40.
- Two fresh agents reviewed rules and programs: 9 points, all taken over. The weighty ones: the check of the model file compared a storage name, not the checksum; "mostly the cropping" could have come out although the model's map had not changed; the self-test did not cover every gate. The control G4 comes from the shortlist of the directions review.
