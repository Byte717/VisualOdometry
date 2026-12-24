# K24, part 0: did C1 learn the video or the single photo?
**Final rules**, 2026-12-23, before any code and any error of the split. They replace section 2 of `DESIGN_DRAFT.md`. No mark: the part opens nothing and closes nothing (D83). Only stored K23 predictions, CPU.

## 1. What was wrong in the draft
- **"Place" does not hold.** 368 of the 453 training places of MetricScenes-video are one YouTube video each. The large ones were joined on purpose too widely (`prep_ms.py`): the largest (869 photos, 200 videos) mixes air shows and band rooms, the second (705 photos, 191 videos) is mostly one walker's woods and coast. Seven places hold 80% of the never drawn photos.
- **The strict version is dropped.** Its "clip folder" is a whole video. "Another video of the same place" exists in about 22 places, all of them joined groups. It cannot test places.
- **Neighbouring photos are mostly not copies.** They come from one video, half of them 40 s or more apart. Only 15% look nearly like a drawn one (r above .8), but 43% of those closer than 7 s do. The set *apart* handles this.
- **So the question is now "video or photo", not "place or photo".**

## 2. Checked (own code, no error of the split)
- **The replay is right.** My own sampler gives the same 163,200 draws as `train_c1.py` in b0 and as the designer in all three runs. The photo list has the key of the runs' configs. Each log is one run without a restart (one pause of about 10 minutes). Worker processes cannot change the order. The code change of 08:33, after the runs began, touches only the gate command.
- **Proof on the logs.** They hold the mean training error of every 1,920 draws. Predicted from the replayed photos and MoGe-2's stored errors, the differences between runs match with r = .33. With shifted steps r is at most .21 (252 tries), with other photos of the same families at most .30 (215 tries).
- **The draw is random by photo inside a place.** Never drawn: 2,692 / 2,672 / 2,712; expected by chance 2,672 / 2,670 / 2,695. MoGe-2's error, never against drawn in the same places: .270 / .270, .262 / .262, .255 / .274 (difference -.019 +- .012). Field of view: equal within .3 degrees.
- **Not fair:** drawn photos of *all* places. Those places are smaller and easier (.253). Depth range was not compared; the random draw covers it.
- **Fairest:** the same photo in two runs, one that drew it and one that did not. Then its difficulty drops out. The stop videos are alike in kind: MoGe-2's error .267 (+- .033) against .265 in *main*, photos per place 4 against 5 (medians).

## 3. Photos (`results/x3/K24/part0/lists.json` on the cluster, md5 967eff83bac7a3f606c144ad40c149b7)
State of a photo in a run: **d** = its full view or crop was drawn; **n** = neither, but another photo of its video was drawn; **x** = nothing of its video was drawn (left out).

| Set | Rule | Photos | Videos | Places | sha256, first 16 |
|---|---|---:|---:|---:|---|
| **main** | n in at least one run and d in at least one | 791 | 354 | 155 | 42af0e4f5f8cd0f5 |
| **apart** | same, but n counts only if every drawn photo of the video is 20 s or more away and has r < .6 | 464 | 236 | 104 | 8bb895c5b1071c34 |
| **stop** | clean video places of the stop set | 148 | | 33 | 0ea13046a6b7e334 |

## 4. Number
- Error of photo i in run r: abs(e + ln S of the run - ln S of frozen MoGe-2). U = its mean over the n runs, D = over the d runs, M = MoGe-2's error. Stop photos: C = mean over the three runs, K = MoGe-2's error. All: photos equal in a place, places equal.
- **N = ln(U / D)**: what drawing the photo itself adds. **G = ln(C / K) - ln(D / M)**: the whole gap to new videos. **P = N / G.**
- Interval: 95%, 10,000 redraws, seed 0, training and stop places redrawn separately. The verdict uses T = N - .5 G, so nothing is divided by a small number. Interval of P: all c from -2 to 4 (step .01) for which the interval of N - c G contains 0.

## 5. Verdict and fixed words (the first line that fits)
| Verdict | Rule | Words |
|---|---|---|
| **Unread** | lower limit of G at or below .1 in either set | "The gap between drawn photos and new videos is too small or too uncertain here. No statement." |
| **Video** | interval of T below 0 in both sets | "In the MetricScenes videos, most of C1's extra gain on training material also shows on photos it never drew, if it drew other moments of the same video." |
| **Photo** | interval of T above 0 in *main*, and P above .5 in *apart* | "In the MetricScenes videos, most of C1's extra gain on training material sits in the very photos it drew." |
| **Open** | anything else | "Not resolved", with P and its interval |

Always printed: N as a percentage, G, P, their intervals, both sets. Report only: *main* without the seven places of over 100 photos.

**May not be said, whatever comes out**
- "C1 learned its places", or "more places (or photos) will help". A video is one street, one camera and one assumed lens spacing (63 mm). C1 may simply have learned that video's label size.
- Anything about the other four families. There each photo was drawn 9 to 27 times, here 2.8 times in the runs that drew it (*main*, places equal).
- Anything about benchmarks, K11, X3.1 or the arms of K24. No job may use this as a reason.

## 6. Power (made-up effects; real draws; error spreads of the 33 stop places; 400 tries)
Right verdict, middle / wide noise (wide: twice the run noise, plus chance factors of 30% per place and 50% per photo). At a true P of .5 the right answer is "open"; the false verdicts there are given instead.

| True gap G | P = 0 | P = .25 | P = .5, false | P = .75 | P = 1 |
|---|---:|---:|---:|---:|---:|
| .9 | 100 / 82% | 77 / 40% | 6 / 3% | 91 / 44% | 99 / 94% |
| .6 | 78 / 41% | 46 / 18% | 4 / 2% | 34 / 12% | 79 / 50% |

K23's gap for the whole family is .89. For these videos it is unknown and may be smaller. The weak side is G (33 stop places, sd .15); N alone is known to .02 to .10. **A clear answer shows if the gap is near .9. A mixed one will probably stay open.**

## 7. Build and score
- One new script. It stops if a fingerprint differs, a gate place appears, a photo is missing in `preds.jsonl`, or a result file exists. It prints no error by state before `score`.
- Self test on made-up errors: P = 0 gives video, P = 1 photo, P = .5 open, no gap unread.
- Review, commit, then one score by the lead, then a recount with separate code. No further cut of the data after the look.
