# Questions to the makers of the data, second version (1 and 2 POSTED on 2026-12-24, 3 NOT SENT)
**Posted 2026-12-24, 15:32 EST, with the owner's yes ("Post them"), from the owner's GitHub account, word for word as below:** https://github.com/TUMFTM/truckscenes-devkit/issues/32 and https://github.com/ai4ce/wanderland/issues/10. The optional third text (SkylandX) was not part of the question and is not sent. Do not post again. Every reply there needs its own yes of the owner and holds none of our numbers.

2026-12-24. For the owner to send in their own name, or not at all. This replaces `QUESTIONS_TO_MAKERS.md`. **The old file must not be sent: it tells the makers our own numbers.**

- **Why new.** If we tell a maker our number, a friendly "yes, that is it" is our own number with their name on it (`review_fairness.md`, section 3). So the drafts say only what one sees and where. They hold no size, no direction and no cause of ours.
- **What to send.** Only the text between "START" and "END". Do not send this file, a picture, or a link to our records. A drawing with the laser points shows size and direction too.
- **Public or not.** A GitHub issue is public. Everybody can read it, with the name of the account that wrote it. An e-mail is not public, but then the answer is not public either (see "What counts").
- All scenes named here were opened in the dry run. None is on a scored list or a ruler list.

---
## 1. To the makers of MAN TruckScenes
**Where:** a new issue at github.com/TUMFTM/truckscenes-devkit (**public**). Not public: the e-mail address on the first page of their paper (arXiv 2407.07462).

START

**Near objects: laser points and photo do not agree in one scene. What does a camera `timestamp` stand for?**

Hello, and thank you for this data set.

We project `LIDAR_RIGHT` into `CAMERA_RIGHT_FRONT` (v1.2, trainval), with `calibrated_sensor`, with `ego_pose` at each point's own time, and with `ego_pose` at the photo's `timestamp`.

In `scene-30b0fa9fa9ec4284961734504bd5ca1e-1`, sample `749add466c0d4cd99eb635d6fde80690`, the points of the two nearest wooden posts in the meadow do not lie on the posts. The houses fit. In `scene-23160c4bff134cdd86b96ee822b4aca9-4`, near objects fit too.

We may have missed a document, so may we ask:

1. Which moment does a camera `timestamp` stand for?
2. Are errors of calibration or time known for some recordings? Where are they listed?
3. Do `ego_pose`, the laser points and the camera tables share one frame and one clock in all recordings?
4. Is a corrected release planned?

If a value exists, could you point us to the file, page or version where it is written?

Thank you very much.

END

---
## 2. To the makers of Wanderland
**Where:** a new issue at github.com/ai4ce/wanderland (**public**). Not public: the two corresponding authors, whose addresses are on the first page of their paper (arXiv 2511.20620).

START

**Near objects: `raw_pcd.ply` and the photos do not agree in one v1 scene. Which frame do poses and cloud share?**

Hello, and thank you for releasing Wanderland.

We project `raw_pcd.ply` into your 800 x 800 photos with `cameras.bin` and `images.bin` from `sparse/0`, nothing else.

In the v1 scene `1-9ZBpkKoZwtjTHtv76NwaWM8uQwhi3RD`, photo `left_1754966896970503000.png`, the points of the near pipes and the valve with the black hand wheel do not lie on them. The far end of the corridor fits. `left_1754966861472662000.png` shows the same at the near steel posts.

We may have missed a document, so may we ask:

1. In which frame is `raw_pcd.ply` given, and in which the camera poses?
2. Which moment does the time in a photo's name stand for?
3. Are calibration errors known for some scenes? Where are they listed? Your README mentioned known issues in spring 2026.
4. Is a corrected v1 release planned?

If a value exists, could you point us to the file, page or version where it is written?

Thank you very much.

END

---
## 3. Optional: to the maker of the walking scanner's program
**Who:** SkylandX (Skyland Innovation Technology Co., Ltd.). The Wanderland paper names their scanner MetaCam Air and their closed program MetaCam Studio.
**Where:** the contact page skylandx.com/contact (linked on their saved pages; not opened by us, probably a form that is not public). The owner fills in their own details. The draft does not name Wanderland, so that nobody is blamed behind their back.

START

**MetaCam Air: in which frame are exported camera poses and point clouds?**

Hello,

we use public files that were made with a MetaCam Air and MetaCam Studio. The camera file names version 3.8.7. We want to use the exported camera poses together with the exported point cloud. On your web pages we found no description of them.

1. Which point and which axes of the scanner does an exported camera pose describe?
2. In which frame is the exported point cloud given?
3. Which moment does the time stamp of a photo stand for?
4. Are errors known in this version? Where are they listed, and which version corrects them?

A link to the document would be enough. Thank you very much.

END

---
## What an answer may change (NOT part of any message)
**Always true, whatever comes back**
- The test is stopped (D131). No answer starts it again by itself. The paper goes on with ending E and does not wait.
- **A documented number may be used only with a new yes of the owner,** given after they have seen the answer.
- The old plan needs **both** sets. An answer that mends one set alone does not let the test run.
- We do not choose. If there are two documented values, we may not take the one that fits better. A value goes into all scenes it is meant for, also where the fit gets worse.

**What counts as "documented".** D131 says: the makers *publish* a documented correction. My reading, for the owner to confirm: (1) it is written in a file, page, release or public answer of the makers; (2) it says for which scenes it holds; (3) they gave it before they heard any number of ours. A private e-mail fails point 1 until they publish it. It may be cited only if its writer agrees.

| Possible answer | We may | We may not |
|---|---|---|
| **A corrected release** of the scenes on our lists, or a table with a value for every recording or scanner | ask the owner for a new yes, also for the download; then start again at the dry run on the four open scenes | open a scored scene first; keep old files for scenes where the new ones look worse |
| **One documented value for all scenes** | the same | adjust it, or add a rest of our own to it |
| **Values for some scenes only** | tell the owner. The plan has no rule for scenes without a value, so this is a new rule | drop the other scenes quietly |
| **Meaning without a number** ("the stamp is the start of the exposure", "the poses are given in frame X") | cite it in the paper as the makers' statement | fill in the missing number from our own fit, a manual of a part, or a table of another scanner |
| **"Yes, there is an error", no number** | cite it, with date and link | say how many scenes have it, unless they do |
| **A number from memory** ("about so much, I think") | thank them and ask where it is written | use it as a repair |
| **A corrected newer version only** (for example v2 of Wanderland) | tell the owner; other scenes need a new plan | carry its tables over to the v1 scenes |
| **"Your projection is wrong"** | check the point on made-up data and the four open scenes. A wrong assumption about files or geometry may be repaired, with a made-up test and a review. Going on still needs the owner's yes | defend ourselves by sending our numbers |
| **"We do not see it", or "all is fine"** | write down that they do not see it; offer the steps again in words | take it as proof that the data fit |
| **"What did you measure?"** | ask first whether a written value exists; the owner decides whether we tell | count a number that comes afterwards as theirs, unless its document is older than our message |
| **No answer** | nothing changes; at most one friendly reminder, if the owner wants it | read silence as a yes or a no |

**Even a perfect correction does not open the way at once.** After the owner's yes these still stand in the old plan: the two code points of D110 and D112 (the sign of `lean`; part (b) cannot say "badly wrong", which is a rule question for the owner), the new dry run with two readers, the error limit for each set, and the registration.

## Before and after sending
1. **Send before our numbers are public.** The paper will print the finding with sizes. Once it, or a new snapshot of our records, is public, the makers can read our numbers, and point (3) above can no longer be shown. The public snapshot of 2026-12-23 ends at D97, before the misfit was found; a word search in it found nothing about the misfit. If the owner does not want to send, the paper need not wait.
2. Write down the date, the exact text sent and the link. Keep every answer word for word, with its date.
3. Do not send numbers later in the same talk, also not as thanks, until the owner has decided.
4. The finding belongs to the makers too. After their answer, or when the paper is ready, it is fair to offer them our records. That is a separate message with its own yes.

## What the drafts still give away
- That we suspect frames, clocks or tables: the questions ask for them. They do not say which one we believe in.
- For the trucks: that one scene fits and one does not. It is needed so that the makers can check their own steps, and it is an observation, not a number.
- We name no second misfitting truck scene and no up-and-down misfit. If they ask for more examples, `scene-0044384af3d8494e913fb8b14915239e-11`, sample `5625ca697ecf4bd7ab2322e546e66e44`, may be named (near trunk on the right, right front camera).

**Sources:** scene, sample and photo names from the tables of the three open truck scenes and from `fault_hunt/readers.json`; what fits and what does not: both readers there; the scanner's maker: `evidence/wanderland_photo_facts.md` and saved copies of their pages; the notice of spring: `fault_hunt/walk_docs.md`, section 3 (commits cf0c12fc, b2da831f). Rules: `PROTOCOL.md` section 5, D112, D131.
