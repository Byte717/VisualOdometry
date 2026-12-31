# __LATEST__: what happened lately, in plain words

*Last updated: December 30, 2026, evening. Newest things come first.*

## First, a few words you will see

- **Depth model:** a computer program that looks at ONE photo and guesses how far away everything is, in meters.
- **MoGe-2:** the main depth model we study. **ViT-L** is its big version and **ViT-B** is its smaller version.
- **Camera info (the "true camera"):** facts about the camera that took the photo, like how zoomed in it was. Some tests give the model this info and some do not.
- **Benchmark:** a set of test photos with the correct distances already measured, like an answer key. We use seven of them, for example NYUv2 (rooms in houses), KITTI (streets) and HAMMER (tables with objects).
- **Ground truth:** the answer key's distances. Sometimes the answer key itself can be wrong.
- **Error:** how wrong a guess is. Smaller is better. "1.2×" means 20% more wrong than the model we compare to.
- **GPU:** a fast computer chip we rent time on at the university (the **iLab** cluster).
- **Commit:** saving a snapshot of our files in Git. **Push:** sending that snapshot up to GitHub so others can see it.
- **Blind recount:** a second helper redoes the math without seeing the first answer, to catch mistakes.
- **Teacher / student:** big models whose answers we use as lessons (teachers), and the small model we train on those answers (student).
- **[E]:** measured on benchmark photos we have seen before. Good for planning, never proof.

## The newest things (December 28 to 30): NEXTGEN, a small model that beats the big ones

*Full log: `PROJECT_CONTEXT/plans/NEXTGEN/STATE.md`. Commits 99609868 to 879fa6b1.*

1. **The new goal (owner, December 28):** beat the major depth models with a smaller model.
   - "Smaller" (our default; the owner has not confirmed it yet): at most 0.40× the weights of MoGe-2 ViT-L, which is 130.5 M weights.
   - The plan: start from MoGe-2 ViT-B (104.7 M) and train it on the answers of 5 or 6 teachers for about 100,000 web photos.
2. **The teachers together are well ahead (X37, [E]):** their average is 28.7% [23.8, 33.5] less wrong than the best single model chosen fairly, without the camera info. With the camera info it is not shown to beat Depth Pro 2 alone.
3. **The small model is already close (X41, [E], whole photos):**
   - MoGe-2 ViT-B is the best model of its size.
   - With the camera info it ties MoGe-2 ViT-L (error .092 each). Only the huge Depth Pro 2 (872 M) is ahead.
   - Without it, ViT-B is 18.9% [6.3, 30.0] behind "MoGe-2 ViT-L + one constant". That is the gap to close.
   - **Main lesson:** the gap between the small and big MoGe-2 is mostly the camera (zoom) guess.
   - The new MoGe-3 (370 M) is not shown to be better than MoGe-2 ViT-L on size (.132 without camera, .094 with).
4. **Three quick ideas checked on stored numbers ([E]):**
   - X40: given the true zoom, MoGe-type models move their size by only about 75% of the zoom change. Applying the full change instead did not beat them. UNCLEAR.
   - X42: taking the most common teacher answer is worse than the average (−8.2% [−14.2, −1.7]). Pooling the zoom over photos from one camera gains only 4.4% (5% needed). Both KILLED.
   - X39: the camera files (EXIF) of 38,757 Commons photos show the teachers' zoom guess is wrong enough to be worth fixing: GO (.099 [.089, .109], .08 needed). The error is in cameras with swappable lenses (.236), mostly telephoto. In phones it is small (.061).
5. **Data built on the cluster:**
   - 59,000 Open Images photos and 40,000 Wikimedia Commons photos. 207 look-alikes of our scoring photos were dropped.
   - Every photo got answers from 6 models. A faster number format (bf16) changes the size by a median of only .004.
   - UniK3D puts about 0.5% of web photos (city views, telephoto) 1 to 16 km away, so those answers are thrown out. That is the model, not our code. Caveat: UniDepthV2 says about 660 m on the same photos and is kept.
6. **The scoring set is frozen:** 446 places and 3,029 photos from 7 families no teacher saw (sha256 0c64d07b…).
7. **The trainer works:**
   - About 3.3 photo views per second per GPU.
   - The teacher's own size answer moves about 4.5% just from how many pieces (tokens) it cuts a photo into.
   - A safety test where the model trains on its own live answers stays exactly still, as it should (P2(a) passed).
8. **Running now (December 30, evening):**
   - X38a: does a small "size" add-on, trained on where the teachers agree on web photos, work at new places? Its validity check passed: the control version, trained on measured depth, learns at home (slope .381 [.315, .459]). The verdict is coming.
   - P2(b): does training ViT-B on ViT-L's answers close the gap? Run 1 is done, run 2 is training. Scores come after.
   - Then P3, the real pilot (up to 120 GPU hours), once the three answers are in.
9. **Waiting on the owner:**
   - Confirm "smaller" = 0.40×.
   - Depth Pro 2 as a teacher (default: no).
   - For the final test (`plans/NEXTGEN/FINAL_TEST.md`): a SYNS account, signing Realsee3D's agreement, a ZOD access e-mail, Depth Pro 2 as a comparison model. Without these by the freeze, a smaller backup test is used.
10. **Lessons for running things:**
    - An iLab login lasts less than a day. Jobs keep running, but our watchers stall. Chain jobs inside Slurm instead.
    - All our Slurm jobs must sit on one machine at a time, so small GPU jobs go to idle lab desktops (owner-approved).
    - Remove the cluster login name from every saved log.
    - A saved model file was refused by the safe loader. We fixed it with a small allow-list file on PYTHONPATH, without changing the experiment's code.

## Also December 29 to 30: the delta-space idea, tested from 13 angles

*Full digest: `PROJECT_CONTEXT/knowledge/delta_space.md`. The raw records stay on this computer in `delta_space_lab/`, which Git ignores (owner's request), so they are not on GitHub. Six angles were still running on December 30.*

1. **The idea (owner):** read a change inside a network as a flow of arrows (delta-space) to measure "how much better it got"; and place items on a sphere so that similar things get similar angles, then compress. The goal is a model that compresses its context better and so reads further back.
2. **Similar things close together helps; the owner's nested-angle code does not.** Placing similar items near each other helped in every test (codes, memories, word tables, keys). The nested angle code lost every time to a plain code holding the same information.
3. **Putting keys on a sphere helps tiny models remember more** (toy models, development data): at least 256 stored pairs (the most tested) against 35 with plain keys. This is a known method (QK-norm); its effect on memory had not been measured before, as far as we found. The held-out test was running.
4. **The flow measures are exact but rarely beat simple rules**, such as "earlier layers matter more". Owner-style training penalties lost to known ones (16 of 16, confirmed).
5. **Reading further back:** no confirmed gain over a fair baseline yet. Compressed memories kept about 4-5 times more past tokens in the same space and looked better than a fresh exact window (development data only). The best-looking delta method was already published (XQuant-CL, 2025), and a review found it had been given a free advantage.
6. **A lesson for every test of this kind:** cutting GPT-2's context but keeping the old positions makes the baseline look worse than it is. Always compare with a restarted window.

## December 25

1. **We shared our work on GitHub.**
   - **The whole project:** a clean copy is on the branch `research-snapshot-2026-12-25`. Before sharing, we removed private details: the computer user name, the cluster login and the email.
   - **One finding on its own:** it is in the folder `findings/unik3d_diode_camera/` (branch `findings-unik3d-diode-camera`).
2. **We tried to make the depth model 25% smaller. It did not work well enough.**
   - We tried cutting whole layers, cutting inside every layer, and looping layers (the owner's "backward threading" idea). Then we tried a gentle re-training.
   - Every smaller version made bigger mistakes than the makers' own small model (ViT-B), which is already 68% smaller.
   - **Lesson:** making it smaller by hand did not beat the small model the makers already built.
   - **Details:** `PROJECT_CONTEXT/knowledge/compression.md`.
3. **We found a mistake in another team's test (UniK3D).**
   - **The mistake:** the DIODE photo set came with a camera "zoom" number that is wrong, and UniK3D's test code uses that wrong number.
   - **What it causes:** a model that guessed the camera perfectly would get a worse score than every model in their table.
   - **Next step:** a polite note to them is written but NOT sent. Sending it is the owner's choice. It may lead to an internship.
4. **We ran the biggest Depth Pro 2 model.** When it gets the camera info, it beats MoGe-2 on whole photos. But that win depends mostly on the KITTI street photos.
5. **The paper is now at draft 12** (`research_autonomy/reports/for_owner/`). Every number was checked again by a blind recount, and none was wrong. The two main lessons:
   - Adding one "fix-the-size" number to MoGe-2 makes it WORSE when it already has the camera info (on cropped photos).
   - Different models tend to be wrong in the same places, about half the time.
6. **We cleaned up.**
   - Old data we no longer needed was deleted from the cluster, with the owner's OK.
   - A hole in our privacy check was found and fixed.

## Overnight (December 24 to 25)

- **Three checkers looked at the paper:**
  - one redid all 1,305 numbers;
  - one read all the code;
  - one argued against every claim.

  They found small mistakes, and all were fixed.
- **Our "error bars" were too narrow.** Error bars say how sure we are. Photos taken close together are not really separate tests, so the paper now says this clearly.
- **We checked the answer keys:**
  - **HAMMER's answer key is right.** The models get fooled by empty tables.
  - **DIODE's distances are right.** Only its camera file is wrong.
  - **We could not check DDAD's laser.**
- **The owner's "multilevel" idea did not work** on a fair test.

## What was still left on December 25 (all optional, all the owner's choice)

1. Send the note to UniK3D's makers, or not.
2. Clean the older public copy from December 23. It still shows the computer user name in 40 files.
3. Recheck Table 2 of the paper. That needs two datasets the owner closed.
4. Tell the VO-Depth teammate about our notes for them: `PROJECT_CONTEXT/FOR_VO_DEPTH.md`.

On December 25 nothing was running (for now, see NEXTGEN above).

## Where to read more

- **Start here for everything:** `PROJECT_CONTEXT/README.md`.
- **NEXTGEN, step by step:** `PROJECT_CONTEXT/plans/NEXTGEN/STATE.md`.
- **What is going on right now:** `PROJECT_CONTEXT/STATE.md`.
- **Every result, short:** `PROJECT_CONTEXT/COLLECTIVE_KNOWLEDGE.md`.
