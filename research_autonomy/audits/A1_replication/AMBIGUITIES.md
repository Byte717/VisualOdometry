# A1: ambiguities in the paper's stated methods, as recorded by the blind replicators

Each replicator listed the places where the paper's text did not fix one computation. This is their list, unedited, by task. It was written before the comparison was read. The row-level ambiguity of each number is in `returns/<task>/recomputed.json`, field `ambiguity`.

## G01_table5 (7)

- Own constants (Table 5 column 3; line 287 third-column values): the paper says only "fitted on the other six benchmarks" (five without DIODE). Criterion and whether they are refitted in each redraw are not stated. Primary: k = minus the weighted median of e over the other sets with the paper's weights (the minimiser of the paper's own weighted mean |e+k|), fitted once and held fixed in the redraws; reference MoGe-2 gets its own constants too. Alternatives reported per row: refit inside every draw (same point); k = minus the weighted mean of e (fixed).
- Run names in errors_44runs.npz are not mapped to the paper's names in any file read. Reading R: largest Depth Pro 2 (H+) = depthpro2_h; Depth Pro 2 L = depthpro2 (the s, b, h sizes carry suffixes); MetricAnything = metricanything_pointmap (paper: point-map model); UniK3D-L = unik3d; UniDepthV2-L = unidepth_v2; FoundationGeo-1.1 = foundationgeo; MoGe-2 = moge2; true camera = *_withK.
- Stored place labels (pl) give one place per photo on NYUv2 (654) and DDAD (1,000), not Table 4's 157 and 50. The paper's block rule (8 photo numbers; 80 frame numbers) reproduces 157 and 50 exactly; that rule is used. The other five sets' stored labels give Table 4's counts (KITTI 28, ETH3D 10, iBims-1 100, DIODE 20, HAMMER 7).
- The 18 runs are not listed in the paper. Reading S: every published run other than MoGe-2 that exists both without and with the true camera (metric3d_v2 and metricanything_depthmap exist only without it and are not counted). This gives 6 Table 5 rows + 4 large + 8 smaller sizes.
- L285.w5 "all worse than MoGe-2 without the camera": primary = point gain below 0 (8 of 8); alternative = interval wholly below 0 (7 of 8; unik3d_vitb is not).
- L287.w1: two of the four flips have six-set lower ends near 0 (UniK3D-L -0.05, sd .66 over seeds; Depth Pro 2 L -0.43, sd .37), so the count can change with the draws.
- L285.5 / L461.1 / L647.7 (.141): computed on the published MoGe-2 run (Table 5 note: "this table the published one"); our own MoGe-2 run is not in the stored files read.

## G02_sec55_cut (9)

- L291.w3/L374.w8: UniK3D-L's lower end without DIODE is 0.14 (sd 0.69 over seeds), at 0 within noise. The mechanical count is 4; it is 3 if this border case is excluded.
- L291.w6/L374.w9: The paper states neither how a constant is fitted nor whether it is refitted per draw. Primary: weighted median (min weighted mean |e+k|), refitted in every draw (K42 amendment). UniK3D-L's lower end is 0.01 (sd 0.53): the mechanical count is 3, or 2 if the border case is excluded or a least-squares constant is used.
- L294.6: cut/published (primary) vs whole/x22; redraws (primary) vs exact enumeration.
- Width correction (L351.w1, L536.*): not stated in the paper are the mapping of a share to e, a common vs per-model share, the sign, and draws per run. Primary: e + lambda*ln(1336/1321) on DIODE, one common lambda in {0,...,1}, B=1000, 10 runs. Alternatives: per-model shares, opposite sign.
- DIODE scenes (L520.*, L291.w4): photos equal within a scene (primary) vs scans equal (alternative).
- Average of five (L522.3/4, L522.w*, L536.*): mean of the members' per-photo signed e (only per-photo errors are published), photos equal within a set, S5 redraw units.
- Three later sets (L294.w*): MoGe-2 true-camera errors from our runs in R2/gate1_records (rellis.jsonl.gz, not rellis_nocomp; same verdict).
- L351.7/8: the measure and focal length behind '3 to 4%' are not stated. Lower/upper = min/max over mean(ratio)-1, mean ln ratio and 1-mean(1/ratio) at 1321x1321 and 1336x1321; all variants lie in 3.57-3.81%.
- L536.2/3/w1: the two ways of measuring the width are not named. Read from X15 RULES.md A4 as the free fit (1336.34 px) and the scale of the stored lens (1336.74 px).

## G03_lines (7)

- Stored place labels: NYUv2 654 and DDAD 1000 places (photo = place), not Table 4's 157 and 50; section 3.1 blocks (NYUv2 photo number // 8, DDAD frame number // 80) give 157 and 50 exactly. KITTI 28, ETH3D 10, iBims-1 100, DIODE 20, HAMMER 7 match Table 4.
- S5 "every photo of NYUv2/DDAD its own place": primary applies it to point and redraw; alternative block places for the point (differences <= .0004 ln, <= .06 points of gain).
- Gain of the added line: primary 1 - row_k/row_{k-1}; alternative mean of per-choice gains (lower by .3 to 3 points).
- Pairs under Table 3: primary pooled ratio over pairs; alternative mean of per-pair gains (same-line 6.43 vs 5.84).
- Model sizes per line not stated: primary unsuffixed default runs; alternatives moge3_vitg, metric3d_v2_vitg_withK.
- L455: models, covariates, correlation, weighting and the remaining families are not in the paper; filled from experiments/R2/PROTOCOL.md A3; Depth Pro + Depth Pro 2 assumed one family; "line table fixed first" read as LINES_SPEC.md (5037f68). Result depends strongly on covariates (corr-only form gives -4.9 / -6.8 / -9.0).
- L93: encoder families and the correlation measure are not given anywhere available; rows not recomputable.

## G04_table4 (8)

- [PL] Places: NYUv2 floor(photo number/8), DDAD floor(frame number/80) from stored file names; other sets stored labels (iBims-1 photo, HAMMER scene, DIODE scan, ETH3D scene, KITTI drive, ZEDD/FIORD/RELLIS-3D field scene). Counts match Table 4 on all ten sets.
- [LN] Lines: a = place mean of (e_moge2 + e_metricanything_pointmap)/2, b = place mean of (e_unidepth_v2 + e_unik3d)/2, unknown camera; photos equal within place; npz unidepth_v2/unik3d taken as the L sizes.
- [BS] Bootstrap: places redrawn with replacement within the set, 20 seeds x B=1000, numpy linear percentile 2.5/97.5; lo/hi mean over seeds, lo_sd/hi_sd SD over seeds.
- [EX] Exact: all n^n ordered redraws equally likely (multisets with multinomial weights); all five numpy percentile methods coincide; alternative 'unweighted multisets' counts each distinct multiset once.
- [NAN] c_place undefined (0/0) for redraws of one distinct place; left out (HAMMER 7 of 7^7, ETH3D 10 of 10^10, FIORD 4 of 4^4).
- [BL] Against the better line: RMS over places of uncentred place errors; average = (a+b)/2 (mean of signed errors; an averaged depth map is not computable from stored data); primary re-picks the better line in every redraw; alternative 'better line fixed' uses the full-set better line.
- [S] Truth scatter s = sqrt(mean((a-abar)(b-bbar))) = sqrt(c_place*(var a + var b)/2), population means over places, from section 3.4 and line 249; dagger when s > min over lines of sqrt(mean((x-xbar)^2)).
- [RC] RELLIS-3D: primary rellis.jsonl.gz (laser corrected for vehicle motion, S7 line 566); rellis_nocomp.jsonl.gz as alternative.

## G05_sec53_text (11)

- Aggregation of RMSE over the ten sets (L257.1-4): primary root of the equal-weight mean square; alternative mean of per-set RMSEs.
- Lead L257.4: ratio of the aggregated RMSEs (primary) vs mean of per-set leads.
- Largest possible truth scatter: centred place-to-place RMS of the steadier line (primary) vs uncentred.
- Share of redraws (L251.18/19): FIORD enumerated; single-place draws left out; draws with place part <= 0 counted when the inequality holds.
- Truth scatter interval: set averages recomputed in each redraw; negative mean(a'b') draws would be dropped (none occurred).
- Exact intervals: single-distinct-place draws (c_place = 0/0) left out.
- RELLIS-3D: motion-compensated records (rellis.jsonl.gz) used; rellis_nocomp.jsonl.gz gives c -.227, c_place .377 [-.058, .831].
- X14 key: direction field read in image coordinates (90 = down), the only convention under which readers find planted faults.
- L16.w5 / L368.w2: "not clearly" read as the cut (Table 4) c_place interval including 0; other readings give the same count.
- L257.w1: MoGe line better than the average (primary) vs better than the Uni line (7).
- L374.w1: better line fixed from the full set (primary) vs re-chosen per redraw (same count).

## G06_sec51_table1__a (8)

- RELLIS-3D: two record files exist; rellis.jsonl.gz (truth with our motion correction) taken as primary; rellis_nocomp.jsonl.gz is a sensitivity (RELLIS-3D gain 19.70 instead of 20.49).
- Few-unit intervals (Table 1 FIORD, 4 scenes; RELLIS-3D 5 drives): paper does not say random or exact; primary random bootstrap, exact enumeration given as alternative/lo_alts/hi_alts.
- MetricAnything constant .0265: fitting criterion not stated; primary = argmin of section-3.1-weighted avg|e+k| on the published run (gives .02646); other criteria give .0076 to .0322.
- Average of five on the seven benchmarks: only per-photo scalars exist; computed as mean of the members' e per photo.
- List of eight for the leave-one-set-out choice: default size of each model (MoGe-3 = moge3, Depth Pro 2 = depthpro2); moge3_vitg gives the same; places-equal weighting would choose MetricAnything for all seven.
- TUM-Ref uncut average of four: no averaged-map record exists; approximated by mean of members' e per photo. Cut: stored pixelwise ensemble arm primary (24.65); mean-of-e alternative 25.24.
- 'x% worse / more error than' read as minus the gain of the average over the named model (printed positive); alternative = gain of the member over the average.
- Relative depth error after rescaling (L167.w1) read as stored scale-aligned AbsRel field 'al'.

## G06_sec51_table1__b (10)

- RELLIS-3D truth: rellis.jsonl.gz (motion-corrected) is primary; rellis_nocomp is an alternative (X18 RULES calls it a sensitivity line; S7 says the laser was corrected for motion).
- RELLIS-3D drives: taken from the scene labels '0000k_bj' (drive = 0000k; ids rellis_0000k_frame). That gives 5 drives x 4 blocks x 10 photos. Drives are used only in alternatives.
- L293.w2: 'behind' is not defined. Point below 0 is primary; an interval below 0 gives the same count (2).
- S2 average of five on published runs: the only possible average is the mean of signed per-photo e, because no maps are published.
- TUM-Ref average of four (L592.4/.5): the averaged map (5.1) is primary, with the mean of signed member e (S8 X22 part) as an alternative. The averaged map is stored only for cut photos, so L592.4 is cannot under the primary reading.
- L463.5 (ETH3D, 10 places): random place redraw is primary; exact enumeration is an alternative.
- L463.5-.7: place = the scene field of the Gate 2 records. The paper does not define places for these sets.
- L461.2/.5/.6: section 3.1 places (NYUv2/DDAD blocks) are primary; NYUv2/DDAD photos as places is an alternative.
- L356.w1 rests on dataset documentation, not on records.
- Depth Pro 2 L read as DIMED run name 'depthpro2'.

## G07_network (12)

- .0407 fit criterion and weighting not stated: primary = weighted L1 (weighted median of -e) over the 165 stop places, families equal (7 incl. CARLA), places equal, full views; gives .040744.
- Combination of the three random starts not stated: primary = per photo/view mean over starts of |e| (R4_final PROTOCOL Amendment 2).
- Benchmark photo preparation for the network: primary panel/ (prepared like training photos, S4; PROTOCOL Amendment 5), alternative panel_orig/.
- Leave-one-benchmark-out and hindsight constants: fit criterion (primary weighted L1) and refit inside redraws (primary fixed; refit as alternative) not stated.
- L261.10 and L261.12 do not name the MoGe-2 run: primary published run; own run as alternative.
- Table S3 FIORD intervals not called exact: primary random redraw; exact enumeration in lo_alts/hi_alts.
- Held-out places use full views only (PROTOCOL Amendment 2), not stated in the paper.
- ARKitScenes poster leak: primary removes the 24 listed check views; alternative removes the 17 homes.
- Small network 'older, finer' places: primary = scene field stored in the Block D records.
- Correction slopes (.48, .11): unit, weighting, family set and regression form not stated; primary WLS with paper weights and within-set centring.
- Training places of the larger network: counting rule not stated; primary = training-role places with at least one view kept by the drop rule (2,306); 2,348 without the drop.
- Views left out at held-out places: which views/places/families not stated; primary = check places, full views, all seven families (4 families, .4 to 7.9%).

## G08a_tableS7 (4)

- Pairing of the whole-minus-cut interval is not stated; primary reading: same place draw for both feedings (paper 3.1/S5: one draw applied to every model in a comparison). Alternative: independent draws.
- Number of draws B of the paper is not stated; used 20 seeds x 1000.
- Records hold 'e' (all measured pixels, n = n_truth) and 'e_in' (a subset, n_in < n; not defined in the paper); used 'e', the paper's definition (median over every pixel with measured depth).
- S7 intervals are multi-set place redraws; the paper calls only per-set intervals on sets with <= 10 places exact, so S7 ends are treated as random-draw (not exact) intervals.

## G08b_s8_whole_text__a (11)

- L16.8/L353.w2: UniK3D-L's lower end (unknown camera, whole photos, seven sets) is +0.10 (sd .60 over seeds at B=1000; +0.093 at B=10000). The primary rule counts it, giving 2 instead of 1. The count is within bootstrap noise.
- L298.9: the paper gives neither B nor the seeds. The primary uses B=10000 from the X22 SPEC, seeds 1000-1019, and gives 15. B=1000 gives 14; the expected counts are 14.7 and 12.1.
- L354.8: 'middle photo' read as the median of per-photo |differences| (.000515). As |difference of medians| it would be .0025.
- L296.w1: under a strict <=.0005 bound, 3 models pass; at printed precision, 5.
- L296.1: moge2_vitl_normal (40 KITTI photos only) is not counted as rerun; counting it gives 13.
- L16.13/L16.14: the abstract range is read over both feedings; whole-only gives the same values.
- L16.w3/L353.w1: 'hangs on one set' read as the number of single sets whose omission removes the clear harm.
- L353.w4: 'hangs on one set' read as 'without it both FG and UniK3D-L are ahead'. Other readings give 4.
- L300.6: Table S7 sign convention (whole gain minus cut gain); in harm terms the sign flips.
- L298.12/13: model order assumed to be FoundationGeo-1.1 first, then UniK3D-L.
- L300.9/L511.1: counted from the X22 control records, not from X17's own records.

## G08b_s8_whole_text__b (13)

- L594.3: raw file of the older 191-photo runs not located without opening code; KITTI count taken from the X17 records ('old' field).
- L619.2/3 and L619.4-9: stored size read from the 'fed' field of whole-photo (frame W) records, not from the benchmark image files.
- L619.w2-w4: procedure counts from the pre-run X22 SPEC.md and the run log, not from per-unit data.
- L621.3/w1: 'within .0005 (middle photo)' read as median |e_ours,cut - e_published| over the 179 pooled photos; max .000515 (MetricAnything, FoundationGeo-1.1, unknown camera): 3 of 5 strictly, 5 of 5 if rounded to four decimals.
- L621.4/5: 'miss them by' read as median |e_whole - e_published| over the 179 photos, both cameras.
- L645.3: HAMMER interval not called exact in the text; random draws primary, exact as alternative.
- L645.12/13/w1: aggregation of the NYUv2 shift not stated; place-equal mean signed e, whole minus published cut, taken.
- L647.1/2/15/17: camera not named; true camera taken. L647.3: unknown camera taken.
- L647.5: one printed value for two quantities; whole as point, cut as alternative.
- L647.11-14: fitting rule of the leave-one-set-out constants not stated; minimiser of the paper average |e+c| (weighted median) taken, DIODE (published) among fitting and target sets.
- L647.19/20: 'moves the error by (middle photo)' read as median of per-photo |change|.
- L649.13-16: camera not stated; unknown camera taken; block places on NYUv2/DDAD.
- L649.w1/w2: exact intervals (Table 4 rule) on HAMMER and ETH3D; counts unchanged with random draws.

## G09_s8_cuts__a (8)

- Table S5 'middle photo': read as the median over the set's photos of each quantity separately; alternative = the photo with the median turn (changes only DDAD's share: 87.19 instead of 83.97).
- Table S5 'share of the field of the stored photo': primary = share of the stored photo's pixel area inside the cut. Alternatives reported per cell: own_plane (cut area in the turned tangent plane / stored area in its own tangent plane), turned, solid angle, width only. The readings differ by up to 3 points on DDAD and iBims-1 and by 10 points (solid angle) on KITTI.
- ZEDD/RELLIS-3D/FIORD stored K is in pixels; normalized by dividing by width/height (the stored loader outputs use the same convention). With a +0.5 px pixel-centre convention the FIORD turn is .000 instead of .055, RELLIS-3D 1.723 instead of 1.735, ZEDD .623 instead of .612.
- Counts derived from printed bounds (L99.w1 '1.7 or less', L99.w2/L590.w1 'within .0005'): compared at the printed precision as primary; strict comparison as alternative (L99.w1: 7, L99.w2: 3, L590.w1: 2), because RELLIS-3D's turn is 1.735 and MetricAnything and FoundationGeo-1.1 without camera have .000515.
- L590.1/L590.2: 'to within .001/.014 for the middle photo' read as the largest per-set median of |e_ours - e_published| (our MoGe-2 without normals, iLab results/mb, against published moge2); pooled median and the normals-version comparison as alternatives.
- L592.*: 'move by' read as median over photos of |e_uncut - e_cut| with both runs ours; the published TUM-Ref errors were not available. |median signed| as alternative.
- L592.3: MoGe-2 version read as the one without normals (sections 3.2/5); normals version as alternative (.030).
- L578.w1/w2: the time of the 24 Dec look at the loader is not in a raw record; counted by run dates (X17 and X22 are the only depth-model runs dated 24 Dec).

## G09_s8_cuts__b (7)

- L594.w2: the published token count is inferred from our reproducing runs (X22, 3600 tokens).
- L594.9/L594.10: 'middle photo' read as the median over the 80 DIODE photos of |e_ours - e_published|; |median of the signed difference| given as an alternative.
- L604.1-4: the weighting of the 'mean signed error on KITTI' is not stated; primary = drives equal (section 3.1 default), alternative = photos equal.
- L607.7 (ETH3D only, 10 scenes): primary is the bootstrap because the paper does not mark the interval exact; exact enumeration given as an alternative.
- L617.1/L617.2: 'correlation' read as Pearson r of NYUv2 place errors (MoGe line = mean of MoGe-2 normals and MetricAnything; Uni = UniDepthV2-L); c_place and Spearman given as alternatives; camera unknown by default.
- L617.3-6: the three-model average is the mean of the signed per-photo e (no per-pixel maps stored).
- L645.11: no raw loader-geometry records; reconstructed from the camera (cohort_v1.json) and the size and field of view of the loader-cut frame (X22 frame L); share read as pixel area of the stored photo, solid-angle share as an alternative.

## G10_x17 (10)

- L609.2: stored old errors taken from D001_main (only stored 1,800-token, 384-px run of the X17 model file on these 40 photos); 'middle photo' = median of per-photo |diff|, larger camera reported.
- L611.6/L611.8 (and shares L611.5/L611.7): whole difference = X17 L36 new minus X17 A0 old (SPEC 'Gap'); stored published minus stored old as alternative.
- L611.11-L611.14: token and turn steps read as mean of their four factorial comparisons (parallel to the cut); SPEC chain (W36-W18; L36-C36) as alternative.
- L611.15: directions = per-photo cut effect (4-comparison mean), both cameras jointly.
- L611.21/L611.22: equal tokens per pixel = Lp minus T36 (SPEC); Lp minus W36 as alternative.
- L613.8-L613.13: FOV and metre-shift settings taken as 3,600 tokens, no turn; drives-equal mean for metre shift.
- L613.14/16/19/21: band error = per-photo median of ln(d_hat/d) over band points; same (C) points for cut-minus-whole; drives equal.
- L613.22/L613.23: post hoc thresholds by unstated procedure; primary procedures fixed before computing give 14 m and 8 m; text-derived bands only as a circular check.
- L613.w1: pooled share of points.
- L615.2/L615.3: W at 3,600 tokens on the strip's points.

## G11_cameras (10)

- DIODE: the only per-pair file in the checkout (X15 lens_result.json) also holds aggregates, so it was not used; the check was recomputed from the photos on iLab with OpenCV 5.1.0 (original program version unknown). All DIODE values are an independent re-implementation of X15 RULES.md Part A.
- DIODE matching: 'nearest neighbour both ways; ratio test 0.75' read as forward ratio + mutual NN (607 usable); ratio both ways gives 606.
- DIODE fx/fy (L534.10/.11, L351.2/.3): paper names no aggregate; primary = median free-fit f of sideways (fx) / tilt (fy) pairs per RULES A5; alternative = median best s of L1321 times the stated focal (1336.74 / 1321.09).
- DIODE width misfit (L75.4, L512.2): reference 1321.38 (primary) vs 1321; free-fit vs s-based gives 1.13 / 1.16%.
- DIODE turn (L534.12): aggregate not stated; median over all usable pairs (primary).
- L534.w2: 'too few matching points' read as fewer than 50 inlier points.
- L534.w3/.w4: best focal length read as per-pair best s (names used); free-fit reading gives the same counts.
- HAMMER mean signed error (L651.3/.4): places equal (primary) vs photos equal (.1034 / .2559).
- L651.14/.16: 'within 2%' read as |ln s| <= .02 (SPEC convention); |s-1| gives 2.02%.
- L651.5/.w2: procedural counts; derived from the per-pair file (position/count of the single no-epipolar-fit record) and the SPEC_hammer.md change note.

## G12_s7_truth__a (7)

- Fault found: "within 45 degrees" read as inclusive; only FIORD double size is affected (4 inclusive, 0 strict; both answers there were exactly 45 degrees off).
- RELLIS-3D "wrong by both": answers as stored (3); the paper says 2 with the two slip answers taken as "cannot say", but the answer files do not mark the slips, so that alternative was not recounted.
- Misfit that matters (.9 rows): per-photo data are not stored; recomputed from the stored per-set curve size.json (aggregate over 24 photos), so only the inversion step and target are independently checked.
- Misfit that matters: the shift grid (1, 2, 4, 8, 16, 32, 64, 96 px) is inferred from the shape of the curves and the paper's "over 96", not stored; a different grid would scale all crossings.
- Misfit that matters: kind (turn = all points alike vs shift = near things more), variant (push vs clean, meaning not documented), column (up_down vs all directions) and interpolation are not stated in the paper. Primary: turn, push, up_down, linear in pixels; others given as alternatives.
- Misfit that matters: target S taken from Table 4 as printed (caption). For KITTI (dagger) the limit .041 is an alternative; for iBims-1 the limit .113 also gives over 96.
- ETH3D, HAMMER and FIORD: all places are in the S7 sample, so the "24 other photos" cannot come from other places; their source is not stated.

## G12_s7_truth__b (8)

- Key direction convention: 90 = down and 270 = up (image y points down). This is fixed from the data: 63 of 63 answers that name a side on planted photos agree, and 0 agree with the opposite convention.
- Reader sizes (% of a 392 px enlarged box) are converted to photo px with box = width/9. This is inferred from units.json limit.px (3% of a box) on all ten sets; the paper does not state it. A photo's size is the mean of the two notes (SPEC.md 5).
- L572.9/.10: .98 and 1.00 are paired 'respectively' with the readers who found 14 and 15. The median covers found turn faults only.
- L572.11/.13: the paper does not say how per-photo moves are combined into a set's common move. Primary reading: median of the per-photo vertical moves over the unplanted S7 photos. 'Sets it can read' = all but RELLIS-3D (SPEC.md 6).
- L572.1: 'same verdict' is read as the same category. Requiring the side to match within 45 degrees also gives 123.
- L574.1/L574.w2: the paper (line 566) identifies the memory-slip photo. The second slip is not identifiable in the stored answers. Outcomes are unchanged for all 522 choices. The RELLIS-3D wrong-by-both count is 2, or 1 if the second slip lies on one of the other two wrong-by-both photos.
- Outcome rule: the program rule (fits is taken away when the common move is at least half of size 1) comes from SPEC.md 6. It changes no outcome here.
- L568.3-5: for iBims-1 the target scatter could be .129 or .113. These rows are 'cannot'; interpolated values are given only as alternatives.

## G13_test_not_run__a (7)

- L185.3: the 6 px tolerance follows reader one's text, which the paper cites; reader two's pixel numbers for the same two drawings imply about 7 px (alternative given).
- L185.4: 816 px is the drawing width stated by both readers; the PNG files are not on this Mac, so it was not read from the files.
- L185.w12 and L206.w1: absence claims; checked against the readers' record and the stored per-photo records in the checkout only.
- L189.2: returned as ln(1.02) = .0198, the ln-unit size of 2%.
- L204.4/L204.5: counted ruler scenes with use = 'bound' (plan: 125 non-motorway truck scenes, 50 walking scenes); counting the 'printed beside' scenes too gives 165 and 52 (alternatives). PROTOCOL.md section 5 was opened for this detail only.
- Table 2 (lines 193-195, 197) and L187.1/L187.4: the paper does not state the fitting procedures ('fitted to these scenes by agents'), and the data needed are not on this Mac; all returned as cannot.
- L204.1-3: the design of the made-up trials is not stated in 5.2 or S4; returned as cannot.

## G13_test_not_run__b (7)

- Odds of S4 (L509.*): the paper does not say which old sets stand in for which new set, how many places are drawn, how many trials are run, how the ruler bound enters, or how the trucks' map cells are mimicked. Primary reading R1, fixed before running: on-foot sets (FIORD included, per the comment) pooled for Wanderland with 104 places; vehicle sets (KITTI, DDAD, RELLIS-3D) pooled for TruckScenes with 75 places; tau_total = tau_place = bound; the plan's rule with 2000 redraws. R1 gives P(hold on both) = 0 and P(refuted on at least one) = .991 at both bounds. Alternatives: R2 0 and .703; R3 0 and .700; R4 .363/.307 and .001; R5 (added afterwards) .119/.088 and .461. None of these readings reproduces both .13 and .68.
- L509.1-.4: each part of an odds expression is computed with the other printed part held fixed (8P, 1/P, 3Q, 2/Q). Under R1, 1/P has no bound, so L509.2 has a null point.
- L512.w1: on seed-mean lower ends the count is 3 (ETH3D, iBims-1, DDAD). Single seeds give 2 to 4, because leaving out NYUv2 gives a lower end of .21 (sd .51).
- L512.w3: the key's direction code is read with image axes; the other axes match 0 of 84 planted readings.
- L133.1: 104 is counted over the 166-scene plan list; over the 169 scenes before the removals it would be 106.
- L137.w1/L182.w1: the zero rests on the absence of stored prediction records. The iLab code rehearsal folders were not opened.
- L505.w4: only the paper's internal sum 1 + 2 = 3.

## G14a_records (8)

- Table 6 row 1: classes = final verdicts after the second agent's check; testers' own verdicts give 27 / 3 / 0 / 3.
- Later search: 'between' (X1.K5) and 'OPEN' (X3.K24 part 0) counted as 'not shown'.
- L313.w1: baseline = ensemble L1; with L2 as baseline 1 half reaches 15%.
- Sharing one size = Gate 2 arm L2 vs L1; ETH3D one set of 10 places, bootstrap primary; exact and two-strata variants as alternatives.
- Table 7: spread = sd ratio on covered photos, photos equal, Pearson r, source error = e_ens + c; not defined in the paper.
- X11: 'within .3 points' = SPEC target T_A held at two scorings in a row, any averaging time; single crossing gives 21/50 and 1/146.
- PA1 recount uses the auditing agent's extracted bars and intervals; ends equal to the bar count as containing it (else 32 and 18).
- Narrow lens: lens-slope weighting not stated; it does not decide the count.

## G14b_misc (8)

- L75.2: "about 10%" - exact 9.52% vs first-order 10%.
- L141.1: the stored per-photo file excludes 81 locked ETH3D photos; 4,325 is the stored count, 4,406 would include them.
- L457.1: statistic and weights not in the paper; taken from the K50 pre-run rule (b/a from p = c + a t + b E inside sets); weights read as section 3.1 (alternatives given).
- L457.w2: filter membership from pre-run documents, only the source count from a raw file.
- L465.2/.3: photos equal and centred per line on NYUv2 (as the text says); alternatives with places as blocks and uncentred.
- L524.3/.4: assumed spreads (0.15, 0.40) taken from key names of power.json; test (two-sided 5%, 80%, z) is my reading; unrounded n reported.
- L524.5/.6: grouping per set x comparison (from power.json key structure), spread = SD of per-place paired differences of |e| over the reference mean; alternatives pooled / other denominator / one-sided.
- Place labels: stored labels in errors_44runs.npz are per photo for NYUv2 and DDAD; blocks of 8 / 80 numbers give Table 4's 157 and 50; other sets match Table 4.
