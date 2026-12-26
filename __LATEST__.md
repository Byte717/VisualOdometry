# __LATEST__: what happened lately, in plain words

*Last updated: December 25, 2026, evening. Newest things come first.*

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

## The newest things (December 25)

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

## What is still left (all optional, all the owner's choice)

1. Send the note to UniK3D's makers, or not.
2. Clean the older public copy from December 23. It still shows the computer user name in 40 files.
3. Recheck Table 2 of the paper. That needs two datasets the owner closed.
4. Tell the VO-Depth teammate about our notes for them: `PROJECT_CONTEXT/FOR_VO_DEPTH.md`.

Nothing is running right now.

## Where to read more

- **Start here for everything:** `PROJECT_CONTEXT/README.md`.
- **What is going on right now:** `PROJECT_CONTEXT/STATE.md`.
- **Every result, short:** `PROJECT_CONTEXT/COLLECTIVE_KNOWLEDGE.md`.
