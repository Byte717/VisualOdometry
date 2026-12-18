# Locked-partition disclosure (research_reset, 2026-12-18)

**What happened.** The V5 macOS diagnostic cohort (200 exposed images, built 2026-12-16 before V6 defined its partitions) contains 9 ETH3D images whose scenes the V6 partition rule assigns to locked buckets (`depthModelMax/v6/data.py`: bucket = sha256('v6split1:eth3d:<scene>') mod 100; 80–89 confirm, ≥ 90 final):

| Scene | Bucket | V6 role | Cohort images |
|---|---|---|---|
| delivery_area | 87 | confirm | eth3d_001, eth3d_014, eth3d_027 |
| terrace | 84 | confirm | eth3d_006, eth3d_019, eth3d_032 |
| pipes | 97 | final | eth3d_005, eth3d_018, eth3d_031 |

These images had already been evaluated by the V5 macOS campaign (D001) and by V6 session 1 (V601 reproduction) before the lock existed. In this session they were scored again in **E001** (MoGe-2 ViT-B/L inference diagnostics) and used inside the training/test folds of the **E010** screen, before the overlap was noticed.

**Remedy.**
- `research_reset/data/interface.py::v6_locked` implements the V6 rule; `V5Cohort(exclude_locked=True)` (default) drops the 9 images (191 remain). A test pins this.
- All decision-relevant numbers in the research_reset reports use the 191 images. The only exception is the reproduction check against the pre-V6 V5 D001 run, which is reported on all 200 images because D001 used them.
- E010 (which trained and tested on folds containing the 9 images) is reported only as a superseded preliminary run; the screen was repeated as **E012** on the 191 images.
- Feature caches of the 9 images remain in campaign scratch and are never loaded (the loader filters them); they are deleted at closeout with the rest of the scratch.

**Assessment.** The V6 ETH3D partition concerns the V6 study; ETH3D is on the AGENTS.md exposed list and these images were exposed before the lock. No selection decision in research_reset depends on them. The incident is disclosed so that any future use of the V6 ETH3D confirm/final buckets is evaluated with this exposure in mind.
