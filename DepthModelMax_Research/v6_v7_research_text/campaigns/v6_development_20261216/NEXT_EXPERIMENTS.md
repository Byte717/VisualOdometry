# Next experiments — added after session 4
12. Only data changes the picture (see report §6.1): >= 8-10 further adequately sampled camera families with several cameras per scene and one labelling pipeline; pose-bearing data for valid cross-view supervision (re-fetching AV2 calibration+poses needs authorisation). Do NOT repeat: dense metric decoders, neck adapters, LoRA/partial unfreezing, family-centred training, camera-aware point-map/crop-consistency/focal-head losses on this cohort (all measured negative). Deployable interim system unchanged: untrained ViT-L + FoundationGeo ensemble.
---
# Next experiments (after session 2)

1. **Data first (blocker):** request ScanNet++ access (owner); register for nuScenes/Waymo; need >= 5 further adequately sampled physical families (>= 30 scene groups each) with several cameras on the same scenes. Keep hash partition `v6split1`; new confirm buckets of ARKit/TUM are available and untouched.
2. Test whether the dataset-dependent mean of the oracle log-scale is a label-modality effect (reference-grade FARO/LiDAR vs consumer depth sensors on the same scenes).
3. Before any training: run `itr01_decomp.py` and the nested-amplitude calibration (`s2_itr09.py`) on the new data as cheap triage; pre-register an LOFO gate again.
4. Do NOT repeat: R1-R5 robust objectives, identifier-channel removal, nuisance-offset heads, focal consensus, oracle-paired crop consistency, regional/distributional heads, crop-zoom augmentation (all failed their criteria).
5. Deployable interim recommendation: untrained ViT-L + FoundationGeo ensemble outside the V6 training domains; V6 head (0.25-0.5 shrunk) only inside represented domains.

## Added after session 3 (see V6_PHYSICAL_EVIDENCE_REPORT.md section P)
8. Close PA as negative for metric depth; do not repeat GeoCalib focal arms. Optional cheap follow-up: per-family gravity rule and an up-vector fallback for ARKit-like views (existing `pa_gravity` outputs; no new data).
9. Physical-size route only with owner-approved, *sourced* additional categories (centre and spread documented), frozen vocabulary/audit rules, then re-run Tier 1 (`B3a`/`B4a`, ~11 min) before anything expensive; consider scale anchors that exist in every indoor view (ceiling/door-frame heights from building codes) as a separately pre-registered cue.
10. Depth Pro 2 deployability test (re-download needs authorisation; budget available): dense, GT-independent pixels on the 581 dev views; stop if sd ratio > 2.
11. Data first (unchanged): >= 5 further adequately sampled families with several cameras per scene before any new learned method. No GPU campaign.
