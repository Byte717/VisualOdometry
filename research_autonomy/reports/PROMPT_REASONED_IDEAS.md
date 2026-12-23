# Prompt: research the ideas in REASONED_IDEAS.md further

Paste everything below the line into a new session opened in this repository. Attach `REASONED_IDEAS.md`, or put its path where the prompt says so.

---

You are continuing research on metric depth from a single RGB photo. The base model is MoGe-2 ViT-L. The main weakness is known: models get a scene's shape mostly right and its overall size often wrong.

Your source of ideas is `REASONED_IDEAS.md` (I attach it, or it is at: `<path>`). It has nine rounds of analysis. **Nothing in it was run, and most of its gains are estimates.** Your job is to find out which of its ideas hold up: settle the cheap questions with real measurements, check the literature behind the expensive ones, and look for new ideas where the file has a gap.

## 1. Read first

1. `AGENTS.md` and `research_autonomy/RULES.md`. They override this prompt if they conflict.
2. `REASONED_IDEAS.md`: section 0 (terms and names), section 6.3 (claims found wrong or unverifiable), section 6.7 (corrections) and all of Round 9 (the final shortlist). Later rounds correct earlier ones. Open other rounds only when an idea needs them.
3. `research_autonomy/reports/PROGRESS_REPORT.md`, `research_autonomy/FAILED_HYPOTHESES.md` and `research_autonomy/experiments/R3_explore/RESULTS.md`: what this repository has already tested.

The file's absolute paths start with another folder (`/Users/Shared/Code/Projects/VisualOdometry`). Use the same relative paths in this repository. Check that each input exists before you plan around it.

## 2. What takes priority over this work

- The main test on fresh data comes first (`research_autonomy/experiments/X6_claim1/`). Don't touch its files, photos, code or GPUs.
- The multilevel training test (`research_autonomy/experiments/X11_multilevel/`) comes second. Don't touch it either.
- On 2026-12-23 I narrowed the search for new accuracy methods to that one idea. This prompt reopens the search only for the work in section 4. **Stages A, B and C need no GPU and no download. Anything beyond them needs my yes first.**
- Other sessions edit this repository. Work in a new folder, `research_autonomy/experiments/X12_reasoned_ideas/`. Never stash, reset, switch branches or change files you didn't create. Correct old records by writing a new note, not by editing them.

## 3. What this repository already answers

Check these against the linked records, then don't spend time on them again.

| Idea in the file | What we already have |
|---|---|
| E13, whose is the "+0.405" scale change? | It is DA3's, not MoGe-2's. In `research_reset/experiments/E020_camera_consistency/summary.txt`, at zoom 1.5 with known camera, DA3 has dS +0.405 and MoGe-2 ViT-L has -0.118. Record this as settled after one look |
| E67, averaging several models | A fixed average of four models had 16.5% [5.2, 27.6] less size error than MetricAnything on data that was fresh then. Its lead over the best single model there, UniK3D, is not established: 8.1% [-8.2, 21.1]. See `research_autonomy/experiments/R2/GATE1_RESULT.md`. Recombining or reweighting existing predictions is closed |
| E01, E02, true focal length | The effect is large but uneven. On some sets it helps a lot; on RELLIS-3D and HAMMER it hurts. See `experiments/X10/K53/RESULT.md`, `experiments/X4/K40/RESULT.md` and `experiments/R3_explore/focal-gain/RESULT.md` (all under `research_autonomy/`) |
| E27, one shared focal guess per camera | Tested as K53: 7.0% [2.3, 11.5] less size error than the four-model ensemble without camera, on ten exposed sets. It needs other photos from the same camera, so it is an explanation, not a single-photo method |
| E45, undoing the pull towards a typical distance or focal | Several related forms were killed in round 3 (`error-model-2`, `contrarian-1`, `driver-16`, `camera-3`) |
| E54 and per-image object rulers | Inserted rulers and real-object rulers both stopped at Stage 1 (`experiments/R4_final/B_sources/RESULT.md`). E53 is a different mechanism: rulers as *training labels* |
| Retraining only the size branch | Block C1 failed its gate: 3.8% [-1.3, 8.4] over MoGe-2 plus one constant (`experiments/R4_final/C1/RESULT.md`). Any E53 plan must explain why it would do better |

## 4. The work, in order

### Stage A. Free measurements from stored records (CPU only)

Write one short specification for all of Stage A **before computing any result**: question, inputs, formula, pass and kill marks, how scenes are resampled, and what each outcome would change. Have a separate agent review it, commit it, then run each test once.

1. **E12, zoom behaviour.** Input: `records_*.jsonl` in `research_reset/experiments/E020_camera_consistency/` (six models, 191 images).
   - Per image family, measure how much of a zoom the model's focal guess follows (beta). Fit the correction on all families but one and test it on the one left out. Leave UniDepthV2 out, as the file says. Leave DA3 out of the beta fit too: its records hold only the known-camera mode, so it has no focal guess of its own. That leaves four models.
   - Compare the file's three estimates of beta (section 6.4, N3). If they disagree, the "Bayes shrinkage" explanation is wrong.
   - Kill all slope fixes if accuracy without zoom gets more than 1% worse on any held-out family, or if the zoom error falls by less than 0.02.
2. **E76, one offset or a real per-image gain?** Use `research_reset/architecture_v1/s12/results/per_image.csv`, run R158. Fix the threshold and your reason for it in advance; the file calls its own 70% arbitrary.
3. **E28, the free part.** DIODE's focal length is given as 1321 in one place and about 887 to 927 in another. Trace which value each adapter really used, and whether the stored depth is distance along the axis or along the ray. Also trace why Metric3D's ETH3D error is 0.117 in our archive and 0.357 in one reading of the paper. List every past number that depends on the answers.
4. **E59, the reporting rule.** Adopt it from the start: raw and aligned apart, known and unknown camera apart, token count stated, intervals from resampling scenes, fewer than 3 scenes described only.

### Stage B. Literature on the ideas that could matter

Use primary sources and open the paper itself. For each claim record the link, the exact table, the protocol and whether you read the full text. Mark anything you could not confirm.

1. **E53, object sizes as training labels (MAGE, arXiv 2612.17342).** What exactly is gained by the labels and what by retraining alone? Is code, data or weights out now? What is the smallest test that could kill it? Our notes put its lead over the best public model at about 8.5%, not the 24% in its abstract. Check that.
2. **E01, real camera data from the photo file.** How often do real photos carry a usable focal length, and how often has a crop made it wrong? Why does the true focal make some models worse on some sets?
3. **E61, a fresh far-indoor test set.** Which public sets have measured depth beyond about 8 m indoors, a licence that needs no new agreement, and no overlap with the training data of the models we compare? List candidates only. Download nothing.
4. **E29, Middlebury far rooms.** Is there published evidence about the scale of those labels? If so, the download may not be needed.

### Stage C. New ideas where the file has a gap

The file says that none of its survivors improves **depth edges**, and that no idea adds new size information from one photo at low cost.

- Have several agents work separately, at least one on edges, one on new sources of size, and one trying to break the file's own reasoning (for example "65% of the error is one number per image").
- For each idea give: the mechanism, why existing models don't already have it, closest prior work, the cheapest test that could kill it, its cost, and an honest chance of success.
- Compare each with the file's 66 eliminated ideas, `research_autonomy/FAILED_HYPOTHESES.md` (it lacks several later rejections, among them K13 and K25, so also read `research_autonomy/EXPERIMENT_LEDGER.jsonl`) and `research_autonomy/context/driver/X*_ideas.md`. Reviving a dead idea needs a concrete reason why the earlier reason no longer holds.
- A separate reviewer then tries to reject each one. Keep at most five.

### Stage D. Only after I say yes

Ask me, with cost and size, before any of these:

- **E01:** I would supply 50 to 200 of my own photos. Read only the camera and crop fields. Never read, store or report location, names or image content. If fewer than half have a usable focal length, stop all work that depends on it.
- **E28:** downloading DIODE validation data (2.77 GB). **E29:** a Middlebury subset (under 1 GB, an estimate).
- **E53:** any GPU work. The file estimates 209 to 242 GPU hours. Propose the smallest kill test first, and never rent paid computers.
- **Any training or model run**, on this Mac or the cluster.

## 5. Rules for honest results

- Keep three things apart in every sentence: measured here, reported in a paper, estimated.
- All the stored records are **exposed** data: good for rejecting an idea, weak for supporting one. A claim that something works on new data needs a fresh set and rules fixed in advance.
- Never open reserved or locked data: Oxford Spires, RealX3D/ZüriPano, Holo360D, and the ETH3D scenes delivery_area, pipes and terrace. Don't use the main test's data (MAN TruckScenes, Wanderland) for this work.
- Never use true depth, or a scale taken from it, as an input. Show it only as a labelled upper limit.
- "Not measured", "unclear" and "stopped" are not negative results. A clear negative is a good result: report it plainly.
- Have a second agent recompute every number that decides something, with its own code.
- Accept no licences, create no accounts, spend no money. Never ask for, look for or write down passwords, keys or the cluster username. Never push without my yes.

## 6. What to hand back

In `research_autonomy/experiments/X12_reasoned_ideas/`:

1. `SPEC.md`: the Stage A rules, committed before the results.
2. `RESULTS.md`: each test with its number, interval, verdict and what it closes or opens.
3. `LITERATURE.md`: the claims checked, with sources and what stayed unconfirmed.
4. `IDEAS.md`: the new ideas that survived, and a one-line reason for each rejected one.
5. `SUMMARY.md`, one page in plain language: what we now know, what is dead, the single best next step with its cost and odds, and the decisions you need from me.

Write to me when Stage A is done, when something important passes or fails, or when you need a decision. Finish with a recommendation, not a list of options. If nothing deserves more work, say so.
