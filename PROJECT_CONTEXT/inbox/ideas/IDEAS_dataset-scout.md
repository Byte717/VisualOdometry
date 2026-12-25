# Ideas from the dataset scout. Lens: data and ground truth

## Cycle 1: 2026-12-25 00:38 EST
How these were made: from what X20 and X21 turned up, checked by search against the archive's lists. No extra agent (token rule, RULES section 10), so no second reader has tried to kill them. Nothing was computed for them.

### DS-I1. One moment, two calibrations: how far apart do DDAD's makers put the same laser on the same photo?
- **Question:** four pairs of DDAD's validation scenes overlap in time and list the same photos (148 time steps, 888 photos of six cameras). Every scene has its own calibration file. By how many pixels, and by how much ln depth, do the two calibrations of the same moment differ?
- **Why new:** the overlap was found today (X20, `scene_drives.json`). X20 compares laser with photo and is blind to some errors. This compares the makers' work with itself and needs no matching of photos. The main lead's killed idea (drives that share one calibration file) is the opposite case.
- **Decision it would change:** paper, DDAD's shared part. S = .034 of truth scatter would give all of it, .0239 half. This shows directly if calibration alone can reach that size.
- **Cheapest decisive test:**
  - Step 0, one minute: are the numbers of the two files different at all? The files have different names, but the numbers may be equal. If equal in all pairs: stop, nothing learned.
  - Step 1: move the laser points of our filed depths from one calibration to the other. Per pair: median ln change over the photo, as in Table 4.
  - Matters: at least 2 of 4 pairs change by more than .0239. Too small to matter: all pairs at most .012. Else open.
  - Positive control: a planted tilt of .15 degrees (5.5 pixels in the front camera) must come back within 20%.
  - Limit: 4 pairs give a size, not a scatter over 50 scenes. The 150 training scenes may hold more pairs (tables only, about .1 GB).
- **Cost:** .1 CPU h, 0 GB for step 0 (the tables are already on ilab3), 1 agent h. No GPU, nothing from the owner.
- **Odds:** 50% that the numbers differ; 35% that it settles something. Good value because it is almost free.

### DS-I2. NYUv2's own bend, from its own camera
- **Question:** does the depth error of NYU's Kinect change with distance, and does that change from room to room? Compare its depth with the shape that its colour video gives by itself (true up to one factor per room).
- **Why new:** X21 measures another camera of the same type, and its best word needs the untestable step "NYU's calibration is no worse". This uses NYU's own camera and calibration. No archive list has it.
- **Decision it would change:** paper, NYUv2's shared part (.77), but only the bend half. A constant error per room stays invisible, because photos alone give no metres.
- **Cheapest decisive test:** 3 rooms first. Pass mark: a planted bend of .02 per metre comes back within 20% in all 3, and two halves of the video agree within .005 per metre. Kill: else. The full test (30 or more rooms) only after a new yes.
- **Cost:** 3 CPU h, 2 agent h. Download unknown: the raw set comes in large parts (428 GB in all, by memory, not checked).
  - ONLINE: sizes of the smallest parts, and the licence text of the raw set.
- **Odds:** 20%. Weak walls, blur and slow pans may leave too little parallax. Worth it only if X21 ends "open" and the paper needs NYUv2's truth.

### Discarded by myself (one line each)
- Number plates and road signs as a ruler on DDAD: it would test the laser's range, which is good to about 1 cm by the maker; the doubt is about laser and photo not fitting. Plates may also be blurred.
- Search for double photos and wrong places in the other six sets: the place-units session is on it.

---
**Team lead triage (2026-12-25 01:03 EST):**
- **DS-I1: APPROVED** (step 0 first, about 1 CPU minute). A rules note comes first; recount only if it changes a paper sentence.
- **DS-I2: PARKED.** NYU raw is 407.6 GB in 37 parts, odds 20%. Reopen only if X21 ends "open" and the paper needs NYUv2's truth.
