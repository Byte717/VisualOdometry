# K23, amendment 1 (2026-12-23, judge's ruling accepted by the lead before any code or score)

**AMENDMENT 1 (K23), before any code or score. Overrules the text below.**
- **Runs:** `last.pt` (step 1,700) of b0, b1, b2; |e| averaged over runs. Families and sites equal; 95% intervals from resampled sites.
- **Photos:** kept full views, five families (`k23_photos.json`). *Stop*: 673 photos, 147 sites, without the leaks in `leaks.json`. *A-train*: 2,221, one per place, lowest sha256('k23:'+id) among photos drawn in all three runs. Save predictions for all 1,129 stop views.
- **A:** R: geometric mean over families. Marks unchanged. R ≤ .80 reads "too few places *or* repeated photos" and only opens K24.
- **B:** on *Stop*; mark unchanged.
- **C:** 402 photos, 93 sites: PanoInfinigen and MetricScenes without the four landmarks holding `amd_` photos. Base: three-run mean error. New: half base, half ensemble (setting U). Each side loses its family mean error, from the other sites. PASS: gain minus half of B's gain here ≥ 5%, interval above 0.
- **D:** ridge from both tokens to C1's *remaining* error, 13,309 training photos. Penalty by five place folds: .001 to 1,000 (13 steps) or no correction. Baseline: C1, slope and constant refitted there. PASS: ≥ 5% on *Stop*, interval above 0: "the readout holds it back". Miss: "not shown".

# Judge's note to the builder and reviewer

Build. I rebuilt the photo lists and the sampler replay with my own code. All power figures are made-up data with guessed error spreads.

**Confirmed**
- Clean stop sites: ARKitScenes 27, Argoverse 2 10 (of 24), Hypersim 13, MetricScenes 47, PanoInfinigen 50. All list fingerprints match.
- Each training photo was drawn 9 to 27 times (MetricScenes video 1.6), so A cannot separate places from repeated photos.
- C as written passes falsely in 59 to 100% of draws at a true floor with run noise .6 or more. The new rule: 0 to 3%.
- D as written (ridge from scratch) is usually worse than C1. The version on the remaining error works.

**Corrected**
- **A's bias is an upper limit.** The "43 to 60% false KILL" assumes a leaked photo acts like a training photo, plus 3% from selection. With half that leak and no selection it is 12 to 17%, no worse than the clean list (18 to 20%). The clean list stays because it costs nothing. b0's best step is its last, so selection does not matter there.
- **D's 95% power is conditional.** I found 2 to 3% gain and no pass at a true 10% when the missing signal is spread over weak feature directions (only 3 to 5 draws per case). So a miss proves nothing.

**Rejected**
- A's interval conditions: they change almost nothing (.52 to .52, .18 to .15). Print the interval only.
- C's double test and the best.pt repeat. One comparison after per-family constants gives the same protection. It keeps power when the ensemble has its own offset (53 against 22%, 71 against 16%).
- D's "every run above 0" and the class-token-alone result.
- The K24 change: it belongs in K24's own amendment. I support it there: same number of photos in both arms.

**For the builder**
- Lists: `/freespace/local/$USER/x3/k23_photos.json` on ilab1 (`A_train_seen`, `stop_clean`, `C_stop`). Copy it to the repo, since node disks may be cleared.
- Start only after b1 and b2 have finished. `last.pt` lies only in the run folders on ilab1.
- New error = stored e + new ln S - frozen ln S, at 1,200 tokens.
- "Both tokens" = class token and mean patch token of the encoder's last layer, standardised on training photos. The penalty is per photo.
- C needs new ensemble runs on 402 photos; all source files are on disk. Use the same crop as the training view.
- A D pass opens X3.3. It does not blame the frozen head alone.

**Limits**
- R covers only photos that passed the MoGe-2 filter.
- All 13 Hypersim stop rooms share a scene volume with training rooms.
