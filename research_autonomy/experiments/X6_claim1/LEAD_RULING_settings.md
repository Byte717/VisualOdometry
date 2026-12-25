# Ruling of the lead: model settings in the main test (17:46 EST, 2026-12-23)

**Fault (independent review of the plan):** section 2 of `PROTOCOL.md` says "with default settings". `code/models.py` does not use the makers' defaults.

**Ruling: the code stays, the sentence in the plan is corrected.**

**Why.** All four versions of `models.py` in git, from the first (f98820d, 2026-12-22 23:18), set `resolution_level = 9` for UniDepthV2 and UniK3D and full precision for the MoGe-type models. The mask has been off since 6d08424, nine minutes later. Runs on exposed sets made through this file, and the frozen ensemble with them, therefore have these settings. Going back to the defaults would test another system than the one developed. No depth model has run on a fresh photo, so no fresh result could influence this choice.

**Text for section 2, in place of "with default settings":**
> Each model gets only the photo, with the settings of `code/models.py` (pinned by its hash), which are not all the makers' defaults: UniDepthV2 and UniK3D run at `resolution_level = 9`, the highest; MoGe-2, MetricAnything and FoundationGeo run in full precision and without their own mask (`use_fp16=False`, `apply_mask=False`). These settings are the same as in our runs on the exposed sets.

**Text for the limits:**
> The settings matter for small photos. On 32 exposed photos, the makers' defaults gave nearer depths than our setting at 380 px width: UniK3D by .086 on average in ln depth, UniDepthV2 by .035. At 816 px the averages differ by -.012 and +.002, at 1516 px not at all. The three MoGe-type models change by at most .0033 (rms). The result holds for the settings named here.

**To check before the commit of the code:** that the stored errors behind the odds (`odds_exposed_errors.json.gz`) were all made through `models.py` with these settings; if a set was not, name it.

**Second blocking point (laser point just under 80 m):** the reviewer's cure is right: make z float32 before the range test in `x6_truth.py`, `cells()`, and add the point 79.999998 m to the self test. No limit changes.

**Also open for section 5:** a wrong or empty depth map halts the run, nothing is scored, the owner is asked (so far only in `RUNBOOK.md`).

## Correction, 19:07 EST
The errors of seven of the ten exposed sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER) are published ones (DIMED), not our runs. "Same settings as on the exposed sets" is therefore proven only for ZEDD, RELLIS-3D and FIORD. One comparison on 215 TUM photos (median difference up to .0007) speaks for equal settings in DIMED. The plan now says this. The ruling itself stays.
