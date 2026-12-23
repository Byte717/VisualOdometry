# Block A2: narrow-lens check (written 2026-12-23, before any run)
Driver's question: is true-focal error really larger under narrow lenses, or is that only the size/focal ambiguity? Rules are in `../../../context/driver/R3_directive.md`. Fixed here:
- **Images:** the seven exposed benchmark panels on iLab (4,325 images, locked ETH3D scenes removed), at most 110 per set, spread evenly over scenes and then over the frames of a scene. ZEDD and RELLIS-3D are not used. *(Corrected before any result was read: the first version said 373 images, which is ETH3D alone, and its jobs were stopped because they would have overrun.)*
- **Five models, five runs per image:** full image without and with true focal; central crop that halves the horizontal view angle, without and with true focal; the full canvas with everything outside that crop painted in the image's mean colour, with true focal.
- **Error** is always measured on the pixels of the central crop, so all runs share the same truth.
- **Crop effect** = error(crop) - error(full). **Beyond the control** = error(crop) - error(masked).
- **Across images:** regress true-focal error on log2(1/true view angle) and on ln(own focal/true focal). The lens slope is the change per halving. Reported again with one intercept per set.
- **Lens-specific claim survives only if**, in at least 4 of 5 models: crop effect >= .10 with interval above 0; crop above masked with interval above 0; lens slope >= .10 with interval above 0. Otherwise it is killed.
- **Ambiguity prediction:** within sets, the slope of true-focal error on ln(own/true focal) is negative, and larger in MoGe-2, MetricAnything and FoundationGeo than in UniDepthV2 and UniK3D.
- Averages: images within scene, scenes within set, sets equally. Scene bootstrap, 2,000 draws.
- Limit known in advance: a crop is also shown at more pixels per degree than the full image, and the painted border is itself unusual input.
- HAMMER is grouped into its 7 physical scenes. DDAD, NYUv2 and iBims-1 are treated as one site per image, which overstates independence for DDAD and NYUv2.
