# K53, independent review before the score (2026-12-23): ready, no blocking point

## Minor points
- Lead must confirm one departure from the spec: arm K was run, not read from store. I agree with it. No stored K run covers all 330 photos, and with the same code, photos, weights and map size all arms get the same error definition. All arms go through one function, common().
- NOTES.md is wrong on what is stored for K; the decision does not change. (a) The 73 stored K photos (ZEDD, RELLIS-3D, FIORD) do have maps, at full photo size, in results/g1/<set>/maps/<member>_K; the notes say 'only as numbers, without maps'. (b) results/r4/lens (var 'full') holds K runs of our own for 124 more dev photos, numbers only: iBims-1 50, KITTI 28, ETH3D 11, DIODE 10, HAMMER 10, NYUv2 10, DDAD 5 (read from the UniDepth V2 file). So 'for the other 257 photos there are only the published runs' is not true; 133 have no K run in the folders I looked at. Correct the text before the commit.
- Not in NOTES: the stored U runs were made on ilab3 (RTX 4500 Ada), while own, pool and K ran on ilab1 (RTX A4500). Code and weights are the same. 'own against U' therefore also holds the difference between two cards, besides UniDepth V2's repeat noise. pool against own has none of this, since both ran in the same job.
- The self test does not notice if the set average is NOT fitted again in every draw (my change passed). The script itself does refit it: W[:, j]@x[j] uses all rows. So the intervals of the block 'own set average removed' rest on reading, not on a test.
- The self test also does not notice if the pair ('pool','K') is turned round. This is harmless, because the printed label turns with it.
- The scoring run stops if U does not repeat the stored e_ens to 1e-6. The truth file was packed on ilab3 and the score runs on ilab1, in float32, so rounding could come near that limit. A stop would write no result file and print only the size of the difference. I did not test it, because that would mean computing an error.
- Camera split: two groups lie close to the 2% edge. iBims-1 57.09 against 58.28 degrees is 2.1%, so they are split. DDAD 80.30 and 80.89 are only .7% apart but fall into two cameras, because the group starts at 79.09. This follows the reading in NOTES, which was written before any score. If neighbours were chained instead, these two DDAD cameras would be one.
- FIORD (20 photos, 2 places) counts as one of the ten sets with pool = own, so pool over own on ten sets is slightly diluted. This follows the spec. Say it next to the number.

## Numbers of the reviewer
No error of an arm and no gain was computed or printed. Nothing was written on the cluster and no file of the builder was changed. There is no result.json yet.

FILES
- MD5 of x10_lens, predict, models, b_panel and x4_focal: equal on Mac and cluster (x10_lens 710cd53ca6d6745103e9cac0e227d8b7).

FOCAL FILES, recomputed with my own code from the stored `fov` of the U runs
- All 8 files (own and pool x 4 members, 330 photos each) agree to a relative difference of at most 4.4e-16.
- The pool leaves out the photo's own place, and places count equally.
- True focal: used only to split cameras; it is in no own or pool value.
- 15 cameras. 20 photos keep their own guess, all FIORD.

PANEL
- 330 dev photos; 324 other lines, of which only the ids were cut out; overlap 0.
- The prediction panel has the same ids in the same order and the same picture files as Block B's dev half.
- fx/fy differs from 1 by at most 1.2e-7. The principal point is at the centre in all photos. All photos are wide.

LENS USED AGAINST LENS GIVEN, arms own and pool
- metricanything_pointmap and foundationgeo: at most 1.3e-5 degrees. unik3d: at most .25 degrees.
- unidepth_v2 does not report the lens it was given. Its code uses the given rays for depth (decoder run_camera: rays_gt).
- Direction: where pool and own differ by more than .05 in ln f, median ln depth moves the same way as the focal in 100% of photos, for all four members. So +.65 is the right sign.

U AGAINST THE OTHER ARMS
- One weight snapshot per member, on disk since Dec 22, 23:13. U ran on Dec 23, 03:08 to 03:13. models.py and predict.py are older than that, and no Python file of the model code is newer than the U runs.
- All arms use --mapsize=384, and the map shapes are equal.
- Truth file: 330 of 330 dev rows have e_ens. Shared pixels (ensemble and truth): 0 of 330 photos differ in count. Mean own ln f agrees with its ln_f to 1.9e-7.

CLUSTER LOGS
- Jobs 2102644 and 2102647: the log of 2102644 shows 330 photos done in each of its 6 runs and EXIT 0. For 2102647 I read the log only up to the third UniDepth run. All 12 result files hold 330 rows with no doubles, and truth coverage is 1.0 everywhere.

SELF TEST
- Passes on the Mac in 16 s (8 s CPU).
- I put 21 faults of my own into copies, one at a time; 19 were caught. Among those caught: focal from the height, mean guess in place of the photo's own, K file as S, 90% interval, photos drawn instead of places, gain turned round, only DDAD taken out, .01 rule changed, 5% rule dropped, .60 for .65, A0 from one member, judge lines parsed, limit of 4 places, no draws, mean for median, each photo its own place, sign in the .01/.02 rule, longer side as width.
- Not caught: the set average not refitted in each draw, and the pair pool/K turned round. The script is right on both by reading.

READ AGAINST THE SPEC, all as written
- Gain is 100 x (1 - new/old), sets equal, places equal.
- 2,000 draws over places inside fixed sets, shared by all arms.
- All six comparisons are printed on ten sets, without KITTI and DDAD, and for each set, both plain and without the set average.
- Wording rule: above .01 on ten sets, or above .02 in any set, gives pool against own; otherwise pool against U. Under 5%, or a lower end at or below 0, gives 'not shown in the direct run'.
