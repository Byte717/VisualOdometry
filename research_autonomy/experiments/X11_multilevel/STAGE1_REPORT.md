# Stage 1 of the multilevel test: report to the owner
**2026-12-24, third version, checked twice by others. 2.7 of 40 GPU hours used.** Fashion-MNIST and made-up problems only. The final test images are unopened.

**In one sentence:** the code works and coupling can be measured early in training, but the early signs are mostly against the idea: in single rounds on the real network coupled groups were slightly worse than random ones in the version closest to your wording and about equal in the two cheaper versions, and in the made-up network no groups of any kind kept up with ordinary training.

**Words used here.** *Coupled groups:* neurons put together because they influence each other. *Random groups:* put together by lot. *Round:* the four groups train side by side for some steps; then the *leader step* decides how much of each group's change is kept. *Compute:* all calculating, added up over the GPUs. *Error:* lower is better. *Repeat:* the same run from a new random start. *V1:* every step computes the whole network (closest to your wording). *V2:* cheaper steps, the other groups' part is approximated. *V3:* as V2, but coupling is measured from the moves of the weights.

| Question | Answer |
|---|---|
| Does the method find groups that are truly there? | **Yes.** In a made-up network with four hidden parts it put 97 to 99.7% of the neurons that react to images in the right group. With the measured coupling mixed up at random it found nothing, as it should. |
| Can right groups save compute at all? | **At equal settings up to 18%; with each kind at its best setting, nothing** (next part). |
| Do groups reach ordinary accuracy there? | **No.** None of 84 runs held it (minus 0.3 points) within almost 5 times the compute of ordinary training. |
| Can coupling be measured in the real network? | **Early, yes; late, no.** Groups found on one half of the images must hold at least four fifths as well on the other half. That is so after 200 and 1,000 steps, about at the limit after 2,500, and not after 5,000. |
| Do coupled groups disturb each other less in the real network? | **"Not resolved" by the plan's rule, because my rule was faulty.** Outside the rule there is a sign for the idea and one against it (below). |

## The most important finding: best against best
In the made-up network, where the right groups exist and were found, coupled groups were compared with random ones in six settings, at an accuracy 1 point below ordinary training:
- in one setting they saved 18% (four repeats, chance allows 3.5 to 31%), in a second 16% (3 to 28%);
- in a third they needed 4% more (chance allows from 31% more to 18% less);
- in three nobody reached that accuracy.

**The third setting was the best one for both kinds. So with each at its best, coupled groups saved nothing, and the final test compares best with best.** With the more careful measuring that the real network needs, the three numbers become about 14%, 12% and -10% (calculated).

The plan says: if even perfect groups save under 10% there, I wait for your answer. The exact rule, written beforehand, looks at each setting alone; 18% passes it. In plain words one can see it the other way. So I put it to you at the end of this page.

## The question that stayed open
The plan divides the progress of the groups by that of ordinary training over the same few steps. But ordinary training made no progress on this scale; its error even rose a little in all five repeats in the longer rounds. Two causes: its progress jumps up and down from step to step, and I had the error measured on images that it had trained on earlier but was not shown again during the round, so it probably forgot part of them (shown on made-up images, likely here too). **This is a fault of my rule, not of the network. We looked for a fault in the code and found none.** I put no new measure in its place after seeing the data.

**What the same rounds show without that division (hints, no verdict)**
- **For the idea:** if the changes of all four groups are simply added, the network gets worse with every kind of group, but clearly less with coupled ones, in all five repeats. In V1 the score is -2.5 against -6.9 in short rounds (1 = no disturbance, below 0 = together they do harm). In longer rounds the difference is smaller.
- **Against it:** the leader step keeps only about 10 to 30% of each group's change. That turns the harm into a small gain for every kind of group, and then little is left of the lead of the coupled ones:

| Extra progress of coupled over random groups in one round (plus = coupled better; in brackets what chance allows) | Short (8 steps) | Middle (32) | Long (128) |
|---|---|---|---|
| V1 | +1% (-4 to +6) | **-3% (-5 to -1)** | **-7% (-11 to -3)** |
| V2 | +13% (-6 to +32) | +1% (-3 to +6) | +1% (-2 to +5) |

- V3 gave the same picture as V2. The best cell (V2, short rounds) was picked afterwards from nine, so chance may have helped it.
- **Groups made of whole layers did better than random groups in V2 and V3,** by 11 to 26%, but their rounds cost about a third more compute.
- The whole table may show that jumps were evened out, more than real progress: averaging the last states of ordinary training lowers the error about as much.

## Things you should know about the rules
- **A formula was repaired before any real image was used:** in the cheaper steps the error of an image can no longer fall below zero. On made-up images the cheaper step with this repair, compared with V1's step, moved the gap between coupled and random groups by +14% on one kind of images and by -8% on another. If V2 or V3 wins, these numbers stand beside the result.
- **One comparison was added for information:** random partners, but with the silent neurons placed as in the coupled groups. It did about the same as plain random groups (within 4%).
- **Known weakness:** in the longest rounds of V1 the leaders are tuned on images that the groups have mostly just used. It is the same for coupled and random groups.

## What comes next
- **Forecast (my judgement):** coupled groups beat random ones by the 10% you asked for: about 1 in 20 (in the plan: 1 in 4 or 5). They also beat ordinary training on speed: below 1 in 50. In the made-up network the best coupled setting needed 4 to 6 times the compute of ordinary training for the same accuracy; shared by four GPUs, that is no faster than ordinary training on one.
- **If they lose, the word may be "unclear" instead of "fails",** because late coupling is hard to measure. The report will then say plainly whether they lost on compute alone.
- **Hours:** all code checks passed, and a run takes about half a minute to a minute instead of 2.5. The rest needs about 5 to 10 GPU hours instead of 23, and up to 7 more if grouping works.

**What I do now:** the first tuning runs, about 1.5 GPU hours. Then the test waits for you. Until you answer I tell you no results of these runs, so that they cannot sway you.

**Your decision: go on after that, with 84 spare tuning runs instead of 40?**
- **Yes** (my advice): only whole training runs answer your question, and they are cheap now. The spare runs are for finding each method's best setting. That is at most 44 more runs, below 1 GPU hour, inside the 40-hour limit.
- **Go on with 40:** some method may have to go without its best setting; then I may not say "works", or not "fails", depending on which one it was.
- **Stop here:** the answer would be "unclear, early signs mostly against", for about 3 to 4 GPU hours in place of 8 to 13.

**Corrected against the first version** (five misleading statements, listed in `REVIEW_stage1_report.md`); "best against best" was found by the second check.

Details: `REVIEW_stage1_report.md`, `STAGE1_MISS.md`, `AMENDMENT_2.md`, `GPU_HOURS.md`.
