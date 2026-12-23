# Second agent's check of architecture-2 (normal head): KILLED, confirmed
Exposed data, no intrinsics, raw e, 95% scene bootstrap (2,000 draws). Own code `check.py`, numbers in `check_result.json`. rho = rank correlation of the reading with the true ln(f_true/f_own).

**Reproduction.** All rho and focal numbers match `result.json`; |e| .0870 to .0977, -12.3% [-19.6, -5.4]. Every kill condition trips except rho on ETH3D.

**Geometry is right.** Stretching depth by a multiplies tan(angle to axis) by a. The predicted normals face the camera, use the point map's axes, and sit 2.5 (ETH3D) and 3.5 (ARKit) degrees from normals fitted to the laser samples.

**The estimator works on synthetic tilted planes** (80 scenes per camera, same size, map rougher than MoGe-2's). Nearest-pixel resizing adds no error, because planes stay planes. With a head error of 3 degrees per surface, rho is .91 (ETH3D camera) and .68 (ARKit camera), slope 1. If the head repeats 80% of the focal error, rho drops to .48 and .21.

**Why it fails on real images.** Not pixel noise: one ARKit reading has a standard error of .008 against a true spread of .050.
- ARKit, all 20 rooms: rho .02 [-.18, .20]. None of 16 variants (steps of 1 to 8 px, smoothing, gates, weights, an angle fit) passes .12 there, or .25 on the judge half.
- The head is no closer to the laser normals than the point map is: 3.5 against 2.9 degrees on ARKit, 2.5 against 1.7 on ETH3D.
- The premise fails too. With laser normals in place of the head (24 px windows), rho is .21 [.04, .37] on ARKit and .23 [.00, .52] on ETH3D. The map's error is not one global stretch.

**ETH3D .53 against .12 is scene luck plus one defect (item 1).** Judge has 4 scenes, [-.08, .72]; dev has 6, [-.21, .63]. Over all 210 ways to pick 4 of the 10 scenes, rho runs from -.28 to .82 and 27% reach .53. Without `playground` judge is .30; without `terrains` dev is .37. All ten: .33 [-.03, .67].

**Problems in the test; none changes the verdict**
1. The 5% depth-step rule also removes steep smooth surfaces. Dropping only bends (1% off a plane) gives rho .54 [.25, .73] on all ETH3D scenes and .65 [.22, .86] on judge Argoverse, but .08 [-.14, .28] on ARKit. Fused as planned on judge: |e| -5.6% [-13.2, 0.5].
2. The shuffled control is not fair: for 166 of 190 judge images the partner is another frame of the same scene. With normals from another scene, rho is -.12, .03 and -.25.
3. The oracle is an identity. It cannot detect a wrong axis or a failed premise.
4. The offset comes from other families, but the reading's bias differs by family (dev: ETH3D -.08, ARKit -.07, Argoverse -.47).
5. k = 300 is the edge of the tester's grid; my grid runs to 3,000 and also picks 300.
6. The kill rule has a flaw: the true focal cuts |e| by 26.8% [14.7, 36.6] but makes ARKit 5.6% worse, so a perfect reading would trip "no family 5% worse".

**Upper bound, k and offset chosen per family on the judge scenes** (focal columns tuned for focal, last column for |e|)

| | focal cut ETH3D | focal cut ARKit | cut in \|e\| |
|---|---|---|---|
| bar | 15% | 15% | 5% |
| plan's reading | 23% | **3%** | 15.2% [-0.1, 27.3] |
| best of 16 variants per family | 35% | **7%** | 23.0% [4.0, 38.8] |
| constant offset, no reading | 15% | 2% | 13.7% [-1.4, 25.4] |

**The kill is robust:** ARKit misses its rho and focal bars in all 16 variants, even with constants fitted on the scored images. The |e| bar alone depends on tuning, and a constant does nearly all of that work. With constants from dev scenes of the same family, the plan's reading adds 2.6% [-1.5, 8.4] over an offset, the bend rule 8.1% [-5.9, 19.0]; both add 0 on ARKit.

**Judge looks:** 8 through `lib.judge`, all marked "check". Outside it I read the judge half for rank correlations of all variants, upper bounds, laser normals and scene splits.

**Not checked:** rerunning the network, its raw point map before the focal solve (not saved), laser normals on Argoverse (3 usable images).
