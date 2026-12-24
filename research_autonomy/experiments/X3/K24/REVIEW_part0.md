# K24 part 0, independent review before the score (2026-12-23): ready, no blocking point

## Minor points
- No repair was needed. I did not change the script.
- The script writes its own md5 into the result, but does not compare it with the committed version. Before the score, the lead should check that the committed file and the cluster copy both have md5 64bada08c112ddcef388e9fd4131aef7. They have it now.
- The self test at a true P of .5 sits exactly at its limit (17 of 20). The seeds are fixed, and the result was the same in the builder's run and in mine. My own made-up worlds lean the same way as the builder reported: at a true P of .5, 'photo' came out falsely 7 times and 'video' once in 250 tries. This is a trait of the rule (33 stop places), not a code fault.
- The intervals may be slightly too narrow. In my made-up worlds the 95% interval of T held the truth in 90 to 97% of tries, lowest at a true P of .75 (91% of 150, 90% of 100). The rules are final, so this is only a note for reading a result close to a limit.
- One of the builder's open points is closed: the set 'apart' without any rounding of time and likeness gives the same 464 photos and the same fingerprint. NOTES_part0.md still says this was not tested.
- If the connection breaks during the score: if score.json exists, read it and do not run again. If neither score.json nor SCORED exists, nothing was shown and it may be started again. The run takes about 12 s, so it fits in one 28 s call.

## Checks
I never ran the score command, and no SCORED marker exists. I computed and printed no C1 error of never drawn against drawn. My recount threw away C1's values for the video photos while reading.

1. COUNTS, own code (own sampler, own place split, own lists, own picture likeness; ilab1, 7 s). Everything matches PART0.md and lists.json.
- The photo list key fits all three configs.
- 32,677 training views, 2,295 places, 163,200 draws per run.
- Video photos: 4,736 with a full view, 43 with a crop only, 453 places. Never drawn: 2,692 / 2,672 / 2,712.
- main: 791 photos, 354 videos, 155 places, 42af0e4f5f8cd0f5 (runs n 1,003, d 1,208, x 162).
- apart: 464 photos, 236 videos, 104 places, 8bb895c5b1071c34 (n 563, d 687, x 142).
- stop: 148 photos, 44 videos, 33 places, 0ea13046a6b7e334.
- Seven big places. Without them main has 659 photos in 148 places.
- 2.84 draws per photo in the runs that drew it (PART0.md says 2.8).
- No gate place is in a list. No stop video is also in training. Every video lies in one place only.
- No photo is missing in preds.jsonl. Its stored MoGe-2 errors equal those of the index exactly.

2. COLUMNS, own code, stop photos only. Each column of ln S repeats its own run's logged stop errors within .0003. The other runs are off by .0076 or more. So n and d cannot be swapped.

3. NUMBER AND INTERVAL, own code, real photo lists, all errors made up.
- Six made-up worlds, both sets: tables, N, G, T and their intervals agree within 1e-15. The interval of P is the same to .01. With another seed the limits of T move by at most .003.
- 150 tries per case, true gap .9. P = 0: video 150. P = .25: video 146, open 4. P = .5: open 144, photo 5, video 1. P = .75: photo 150. P = 1: photo 150. No gap: unread 150.
- 100 tries per case with the three runs shifted by factors 1, 1.4 and .8: same picture, N and P stay unbiased.
- The median P was within .02 of the truth in all cases with a gap.

4. RULES. The formulas, the order of the verdict lines, the limits (.1, .5, 20 s, .6, 100 photos), 10,000 redraws, seed 0 and separate redraws match PART0.md. The four fixed sentences are word for word those of PART0.md.

5. LEAK. No stop message holds an error value. `check` prints counts and 'ok' only. The builder's logs hold counts and made-up results only. The judge's and designer's scripts and files in the K24 folders that I read hold no C1 error of a training photo; one designer file leaves that field empty on purpose. The result file and the marker hold no path and no account name.

6. ONE LOOK (tried on the Mac without any real data).
- `score` stops without the word, with another word, with a capital letter, with an extra word, with a file that is not .json, and with a folder that does not exist.
- It stops if the result file exists. It also stops if SCORED exists, under another file name too.
- It writes the file, then the marker, then prints.

7. RUN AGAIN BY ME. `selftest` on the Mac: ok, same lines as the builder's. `check` on ilab1: ok, 9 s, same output as the builder's.

My files on the cluster, in results/x3/K24/part0/review: rev_count.py, rev_count.txt, check_reviewer.txt. The test of the number is on the Mac only: /private/tmp/claude-501/s/926784174036/scratchpad/rev_stat.py. Nothing was committed.

## What the final rules changed against the draft
- Question and words: 'video or photo'. 'C1 learned its places' may not be said. A video also shares one camera and one assumed lens spacing (63 mm), so C1 may only have learned that video's label size.
- Comparison: the same photo in a run that drew it and in a run that did not, while another photo of its video was drawn. The photo's own difficulty drops out. Set 'main': 791 photos, 354 videos, 155 places.
- The draft's strict version is dropped. New second set 'apart': every drawn photo of the video is at least 20 s away and has likeness r below .6. 464 photos, 236 videos, 104 places.
- The draft did not say which places the drawn photos come from. Now both sides use the same photos and the same places.
- Formula: N = ln(error when not drawn / error when drawn); G = the gap to the 33 clean stop videos, relative to MoGe-2; P = N / G. The verdict uses the interval of N - .5 G, so nothing is divided by a small number.
- New verdict 'unread' if the lower limit of G is at or below .1 in either set.
- 'Video' needs both sets. 'Photo' needs the interval in 'main' and P above .5 in 'apart'. Anything else is 'not resolved'.
- Fixed words for each verdict, and a list of what may not be said: other families, benchmarks, K11, X3.1, the arms of K24, 'more places or photos will help'.
- Photo lists are frozen with fingerprints: results/x3/K24/part0/lists.json on the cluster, md5 967eff83bac7a3f606c144ad40c149b7.
- Crop-only photos now count as drawn photos of their video. The draft left them out.

**Harder or easier:** Mixed, and there is no mark to pass.
- Easier: a clear answer is reached more often. The draft's strict version alone gave the right side at P = 0 in only 97 / 72% (gap .89), at P = .25 in 54 / 30% and at P = .75 in 47 / 29%.
- Harder: a new 'unread' rule when the gap is small, and 'video' must also hold without near copies.
- The claim is narrower: about videos, not places.
- False verdicts at P = .5 are 2 to 6%, about the same as before.
