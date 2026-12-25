# Diagnosis of the DIFFERS rows of N1, N2, N4 and N7 (D11_new)

Paper: `PAPER_d11b.md` (= `reports/PAPER_DRAFT.md` at 0c1aa34). The blind classes stay as they are. This note says why each row differs.
All runs were CPU only (`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I`), plus one read-only md5 scan on iLab. Scripts and outputs are in this folder. Nothing outside this folder was written.

| id | N row | printed | replicator | source / verified | cause | paper change |
|---|---|---|---|---|---|---|
| M40.4 | N821 | [−.31, .93] | [−.169, 1.251] (raw t) | [−.308, .930] (Fisher z) | AMBIGUOUS_TEXT | name the scale at L251 |
| M251.6 | N821 | −.31 | −.1686 | −.3078 | AMBIGUOUS_TEXT | same |
| M251.7 | N821 | .93 | 1.2508 | .9300 | AMBIGUOUS_TEXT | same |
| M103.7 | N805 | .0006 | .000515 (X22, 179 photos) | .00062 (X25, 218 photos) | DATA_DIFFERS | none |
| M147.w3 | N811 | 1 | 2 | 2 | SOURCE_ERROR | one → two photos |
| M263.3 | N829 | about .30 | .3091 (cut) | .3091 cut, .2978 whole | LIST_ERROR | none |
| M570.6 | none (A2 T00) | 76 of 101 | 90 of 101 | 76 with the source's seeds; 74 to 92 over 60 other batches | REDRAW_NOISE | optional |
| M735.w3 | N993 | no other row (0) | 3 | 0 | REDRAW_NOISE | none |

## M40.4, M251.6, M251.7: prediction interval for one further benchmark
- **Source.** `audits/A3_claims/followups/S1/s1.py:36-40` computes the interval on the Fisher-z scale. Pre-registration: RULES.md rule 9, "The prediction interval is computed on the Fisher-z scale". Output: run.out.txt:12, "prediction interval for one more set [-0.308, +0.930]". N821 also says "(Fisher z)".
- **What the paper says.** It never names the scale. Section 3.1 (L83) describes only "a t interval over their seven values (6 degrees of freedom)". Read literally, that points to the raw scale the replicator used.
- **Check** (`pred_interval.py`). The replicator's seven cut values give:
  - raw t: [−.1686, 1.2508];
  - Fisher z: [−.3078, .9300].
  - The source's printed seven values give the same results.
  - The raw-t upper end lies above 1, outside the range of c_place.
- **Correction (L251).** "One further benchmark could lie anywhere from −.31 to .93, so a new one may show none." → "One further benchmark could lie anywhere from −.31 to .93 (95% prediction interval, t with 6 degrees of freedom on the Fisher-z scale), so a new one may show none."
- **L40.** It can stay as it is, because it points to section 5.3.
- **Does it matter?** No. Under both readings the lower end is below 0, so "a new one may show none" holds either way.

## M103.7: "middle difference .0006 at most"
- **Source.** X25 control T1: highest tokens, cut photos, against the published errors, 218 control photos with DIODE.
  - I reran it: `python -I code/x25/judge.py results/x25 --controls` (`m103_x25_controls.out.txt`).
  - Median |diff| per model, unknown camera: MoGe-2 .00060, MetricAnything .00062, UniK3D .00058, FoundationGeo-1.1 .00061, UniDepthV2 .00058.
  - With the true camera: .00030 to .00042.
  - The maximum is .00062, which prints as .0006. This matches the list's reading (largest of the per-model medians) to within tolerance.
- **The replicator's value.** It used X22 frame L: an earlier run at the same settings, 179 photos, no DIODE. On that run it got .000515.
  - X25's SPEC.md:24 already gives this X22 figure (".00051").
  - The replicator wrote that x22 was the only stored pairing, but `results/x25/records.jsonl.gz` exists.
- **Cause.** DATA_DIFFERS: two runs on different photos.
- **Does it matter?** No. Both values are below .001, the pass bar of T1.

## M147.w3: DDAD photos in the set twice
- **Source.** N811 cites `reasonedIdeas/other_directions_checks/place_units/RESULT.md:87`, which names one pair: 000148 = 001879. `pu_lib.py:284` maps only that pair.
- **Check on iLab** (`ddad_dups.out.txt`, read-only). md5 over all 1,000 DDAD `image.jpg` files finds two duplicate images, and each pair has two different `depth.png` files:
  - val/000148 = val/001879 (CAMERA_05);
  - val/001705 = val/002506 (CAMERA_05).
- **Check on the published errors** (`m147_npz.py`). All four ids are in `errors_44runs.npz`, with slightly different published errors (for example MoGe-2: .01803 and .01809).
- **Where the pairs land.**
  - Paper places (step // 80): each pair falls into two places, 1 and 23, and 21 and 31.
  - X20 scene map: scenes 000151 and 000172, and 000170 and 000180.
- **Cause.** SOURCE_ERROR. The place_units check missed the second pair.
- **Correction (L147).** "One photo of DDAD is in the set twice, with two depth files." → "Two photos of DDAD are in the set twice, each with two depth files."
- **Follow-ups.**
  - N811 should be updated to cite this scan.
  - The other pair should be mapped too in the unit maps of place_units/S1.
- **Does it matter?** Only for the count and the sentence. Two images out of 1,000 change no verdict.

## M263.3: "about .30 with a mixed part"
- **Source.** `experiments/LS2_truthfree_channel/ls2.out.txt:9,31`: F_id +0.30915 on cut photos and +0.29781 on whole photos (N829: .309 and .298).
- **Check** (`m263_fid.py`, which calls ls2.py's own functions). It gives:
  - cut: F_id .3091, F_pure .0974;
  - whole: F_id .2978, F_pure .0901.
  - These equal the replicator's values.
- **Cause.** LIST_ERROR. The paper says "about", but the frozen list has `about: false`.
  - Under LIST.md rule 1, "about" gives a tolerance of max(.0055, 5% of .30) = .015. Then .3091 agrees (|diff| .0091), and whole photos agree even as a point.
- **Optional rewording.** ".30 to .31", parallel to ".09 to .10". Strictly, the complement then becomes ".69 to .91".
- **Does it matter?** No.

## M570.6: "above 0 in 76 of 101 runs of draws"
- **Source.** `audits/A2_code_audit/repro/T00_edge_register_1.out.txt:35`. The run uses the stored seed 20261224 plus seeds 9000 to 9099, 10,000 multinomial place draws each, and constant .040744.
- **Exact reproduction** (`m570_count.py`, logic of T00). 76 of 101, stored interval 14.9 [.6, 27.3].
  - With the printed constant .0407, the same seeds give 79.
- **The count is itself a random draw** (`m570_batches.py`). Sixty further batches of 101 seeds give:
  - mean 83.8, sd 3.8, range 74 to 92;
  - 2 of 60 batches at or below 76, and 3 of 60 at or above 90;
  - pooled: 5,031 of 6,060 runs (83.0%).
- **Comparison.** The replicator's 90 (seeds 5000 to 5100, B = 10,000, C = .0407) lies inside this spread, and so does the source's 76.
- **Cause.** REDRAW_NOISE.
- **Optional correction.** "above 0 in 76 of 101 runs of draws" → "above 0 in 76 of 101 runs of draws (83% of 6,060 runs with other seeds)".
- **Does it matter?** No. Either way the gain is ahead on the edge: the many-draw lower end is .18 > 0.

## M735.w3: "no other row" changes under the widened intervals
- **Source.** `experiments/X29e_calibration/calib.csv`: 110 cells at the base seed of the printed table.
- **Check** (`m735_rows.py`).
  - Exactly 3 cells change class. All three are L01, which is row 6: FoundationGeo-1.1, UniDepthV2-L and Depth Pro 2 B.
  - The word_change column sums to 3.
  - Row 9 (L12, 10.2 [−.09, 19.1]) and row 15 (L19, 9.5 [−.007, 18.1]) are "not shown" with the usual intervals and stay "not shown" when widened. Row 12 hangs on the row-15 cell.
- **The replicator's 3.** Its own seeds put these edge cells "ahead" with the ordinary intervals (13 and 11 of 20 seeds), and widening then flips them. Table S8 already marks them as on the edge: its Draws column gives 6, 4 and 4 of 20.
- **Against the printed words.** The replicator itself gets 0.
- **Cause.** REDRAW_NOISE.
- **Does it matter?** No.
