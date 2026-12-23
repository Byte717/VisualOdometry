# physics-2: method and kill rule (record only; the judge half was not scored)
Written after the dev runs. The idea failed on dev by a wide margin, so README's early stop applies and nothing was frozen for the judge half.

Method (nominal): ensemble log-mean depth (no intrinsics) on the 128 px maps; principal point = image centre; sequential RANSAC, up to 6 planes of at least 4% of points, relative depth tolerance .01 (model) / .02 (truth); pairs within 15 deg of perpendicular for some f within 20% of f0; f0 = geometric mean of the four members' focal; robust cost 0.5 ln(1+(cos/.05)^2) per pair plus prior, grid ln f0 +- .4; accept if at least one pair and posterior sd <= .07. s0 and the focal-to-depth slope k are fitted on the dev half of the other datasets.

Kill rule (idea text): oracle sd of ln f > .05; ARKit acceptance < 30%; right-angle/ensemble focal-error correlation > .6; fused focal error not >= 15% lower on accepted images; ARKit |e| over all images not >= 4% better.

Choices forced by the data: members are not rerun (slope approximation instead); the oracle uses 4,000 sparse truth samples; "follows the given focal" (no number in the idea text) read as slope >= .5 of (right-angle focal from K maps - from U maps) on (true - ensemble focal).
