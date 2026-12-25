# From the dataset session, 2026-12-23, copied by the lead (22:45 EST)
Its answer to the question "which untouched sets have a photo and a measured depth whose fit can be shown from documents?" Not checked by the lead. For the advisers and reviewers of this folder and for the page to the owner.

Lead's remarks:
- Our own count of SYNS is 56 places (D41, "reported only"), theirs about 70 (72 titles). This has to be settled before anybody relies on it; the plan asks for at least 60 units on foot and 30 map cells on trucks.
- SYNS and New England are both outdoors, green and at rest. Even if both fit, a claim resting on them says nothing about homes or driving. That is a change of the question, and only the owner may allow it.
- The rule at the end (measure the fit on 3 to 5 given-up scenes, laser return strength against the photo, pass mark first) is right for ANY replacement: both present sets also had good sentences in their documents.

---

# Which untouched sets can show, from documents, that photo and measured depth fit?
Dataset session, 2026-12-23. Documents only: three readers plus my notes. No data file was opened, nothing was downloaded, no model was run.

**Answer.** No single set is open, has 70 or more places and has a proven fit. Best choice: **SYNS and New England together**, about 125 places in two unrelated regions, all from a tripod at rest. Both are mostly outdoors and green. SYNS needs the owner (free account, terms).

**Warning.** MAN TruckScenes and Wanderland also had good sentences. A sentence only chooses which set to test. The fit must be measured on scenes given up for it, with the pass mark fixed first.

| Set | Places | Licence, access | To fetch | What the documents show | Strength |
|---|---:|---|---|---|---|
| [SYNS](https://syns.soton.ac.uk/about), round panorama (`rep1.hdr`) with Leica P20 cloud | about 70 (72 titles); 56 in the stereo product | own terms of use; free account, so the owner | not known for these two files (all files of all 92 scenes: about 165 GB) | "We achieved alignment accuracy of ~1arcmin". Lens and laser centres within about 3 mm (paper: 5.8 mm mean step, then corrected). | **printed figure** |
| [New England scans](https://portal.wfsi-data.org/view/doi:10.60594/W4ZK56), Leica BLK360 first generation | 56, forest | CC BY 4.0, open | **0, already on our disk** (27.9 GB) | Photo and scan by one device on one tripod stand. Same scanner model [measured by ETH Zurich](https://isprs-annals.copernicus.org/articles/X-1-W1-2023/597/2023/): 28.1% of about 250 targets off by more than 0.68 mrad; largest about 2 mrad (read off a plot). | figure for the scanner model, not for this set |
| [Rohbau3D](https://doi.org/10.60776/ZWJFI4), FARO Focus M70 | 14 building sites | CC BY 4.0, open | up to 359.5 GB | Camera looks along the laser's axis. Three sister scanners in the same ETH study: 0.0% of targets off. | design; the picture is drawn from the points, not a photo |
| [Dense MPO](https://robotics.ait.kyushu-u.ac.jp/en/archives/research/db), FARO Focus3D | 42 | letter to the lab; 6 example scans open (1.02 GB) | 242 GB | Same scanner family. It stood on a car roof, and the pages disagree on the camera. | design, no figure |
| [Realsee3D](https://dataset.realsee.ai/), real part | 1,000 homes | signed agreement by the owner | unknown | One device on a tripod, fit claimed without a figure. The makers' own Argus paper names camera calibration errors in the real captures. | only claimed: do not rely on it |

## What 1 to 2 mrad means
In a cut 1,000 pixels wide with a 90 degree view: 0.68 mrad is 0.3 pixel, 2 mrad is 1 pixel, 1 arc minute (0.29 mrad) is 0.15 pixel.

## What is still open
- **SYNS:** the fit was made on three discs per scene, so it says little for places far from them. The photo is many minutes younger than the scan: leaves, people and cars moved. The panorama is coarse (15 pixels per degree, so a 65 degree cut is about 1,000 pixels wide). Crops of it are the test set of a public depth contest. All places lie within about 40 km. The ready-made Nikon photos are weaker: lens 31.5 mm beside the laser, no figure, some wrong matches admitted.
- **New England:** the ETH figure is for the colours painted on the points, not for the panorama file. The scan files hold a colour for every point (seen in my earlier format check), so the photo can be drawn on the laser's own grid, where that figure applies; sky and gaps stay empty. For the panorama file nobody says whether the step between lens and laser was corrected: roughly up to 6 pixels at 2 m and 1 to 3 pixels at 5 to 10 m (a reader's estimate). In my format check of 2 scans the panorama and the point colours agreed to about 1 pixel overall; that does not test the laser. Up to about 4 minutes lie between photo and scan, so leave out leaves and twigs.
- **Looked at, not chosen:** InSpaceType (88 places): depth computed from the photo pair itself, so it cannot slip, but its size is stereo, about 1% at 3 m and 4% at 15 m, not laser. EgoDepth-Bench: the ball-bar figure tests size, not fit. ZOD: moving car, no figure.

## A test of the fit without a depth model
1. Give up 3 to 5 scenes per set, named in advance. Never score them.
2. Lay the laser's return strength on the photo's grid. It comes from the laser, so it fits the depth exactly.
3. In small windows find the shift between it and the grey photo. Plot the shift against distance and direction.
4. The same shift everywhere means a turn. A shift that grows for near things means a wrong lens place. A shift in moving things only means time.
5. Suggested pass mark: middle shift at most 1 pixel, no direction above 2, no growth for near things.
6. Control: move the laser by a known 1 and 2 pixels; the test must find it.
