| id | line | printed | blind | cause | NUMBERS | correction (if any) |
|---|---|---|---|---|---|---|
| M40.4 | 40 |  [−.31, .93] | lo -0.1686; hi 1.251 | AMBIGUOUS_TEXT | N821 | No change at L40: it points to section 5.3, where the M251.6 correction names the scale. |
| M103.7 | 103 | .0006 | point 0.000515 | DATA_DIFFERS | N805 |  |
| M147.w3 | 147 | 1 | point 2 | SOURCE_ERROR | N811 | L147: 'One photo of DDAD is in the set twice, with two depth files.' -> 'Two photos of DDAD are in the set twice, each with two depth files.' N811 also needs updating; it should cite this scan. |
| M251.6 | 251 | −.31 | point -0.1686 | AMBIGUOUS_TEXT | N821 | L251: 'One further benchmark could lie anywhere from −.31 to .93, so a new one may show none.' -> 'One further benchmark could lie anywhere from −.31 to .93 (95% prediction interval, t with 6 degrees of freedom on the Fi |
| M251.7 | 251 | .93 | point 1.251 | AMBIGUOUS_TEXT | N821 | Same correction as M251.6 (one sentence at L251). |
| M263.3 | 263 | .30 | point 0.3091 | LIST_ERROR | N829 |  |
| M273.5 | 273 | .04074 | point 0.06237 | AMBIGUOUS_TEXT | N997 | l.273: 'at 165 places outside the seven benchmarks,' -> 'at 165 places outside the seven benchmarks (one full view per photo),' |
| M273.6 | 273 | .0407 | point 0.0624 | AMBIGUOUS_TEXT | N997 | Same edit as M273.5 (l.273). |
| M309.2 | 309 | 19.6 [−17.9, 45.1] | point 13.86 | AMBIGUOUS_TEXT | N856 | l.309: 'the mean gain per set is 19.6% [−17.9, 45.1]' -> 'the typical gain per set (from the mean ln ratio) is 19.6% [−17.9, 45.1]' |
| M309.4 | 309 | 5.4 [−4.8, 14.7] | point 4.941 | AMBIGUOUS_TEXT | N857 | Covered by the M309.2 edit ('typical gain per set (from the mean ln ratio)'). |
| M309.5 | 309 | −17.0 [−28.6, −6.4] | point -17.52 | AMBIGUOUS_TEXT | N858 | Covered by the M309.2 edit. |
| M309.6 | 309 | 10 | point 13 | SOURCE_METHOD_DIFFERS_FROM_PAPER | N859 | l.309 (and l.733): 'does decide 10 of 13 pairs of a larger and a smaller size of one model' -> 'does decide 10 of 13 pairs of a larger and a smaller size of one model (a list fixed before, without the largest Depth Pro 2 |
| M309.7 | 309 | 13 | point 16 | SOURCE_METHOD_DIFFERS_FROM_PAPER | N859 | Same edit as M309.6. |
| M309.w3 | 309 | 0 | point 1 | AMBIGUOUS_TEXT | N860 | l.309: 'none of the 21 pairs among the seven newer large models' -> 'none of the 21 pairs among the seven newer large models (the fixed list of section 5.1 without Depth Pro)' |
| M315.4 | 315 | 24 | point 23 | REPLICATOR_ERROR | N869 |  |
| M315.5 | 315 | 25 | point 23 | REPLICATOR_ERROR | N869 |  |
| M361.2 | 361 | .16 | point 0.1362 | AMBIGUOUS_TEXT | N877 | l.361: 'the average of four models is off by .16.' -> 'the error of the average of four models spreads by .16 on the same photos (standard deviation).' First confirm that the .24 is also a spread on those photos; it is n |
| M370.5 | 370 | 7.7 | point 8.479 | REDRAW_NOISE | N991 |  |
| M570.6 | 570 | 76 | point 90 | REDRAW_NOISE | none (not in NUMBERS.md; source is the A2 repro T00) | Optional, L570: 'above 0 in 76 of 101 runs of draws' -> 'above 0 in 76 of 101 runs of draws (83% of 6,060 runs with other seeds)' |
| M622.1 | 622 | .0006 | point 0.00051 | LIST_ERROR | N945 |  |
| M639.8 | 639 | 6 | point 3.4 | REDRAW_NOISE | N940 | Optional: 'the interval lies below 0 in 6 of 20 seeds' -> 'the interval of 10,000 draws lies below 0 in 6 of our 20 seeds, in about one seed of six over 2,000' |
| M685.6 | 685 | +.69 | point 0.7005 | AMBIGUOUS_TEXT | N954 | 'In one of these scenes the models read the empty table +.69 too far, but +.07 with objects on it, from the same places; in the other +.51 and +.31.' -> 'In one of these scenes the five models of Table S7 (whole photos,  |
| M685.7 | 685 | +.07 | point 0.1033 | AMBIGUOUS_TEXT | N954 | See M685.6 (one combined rewrite of line 685). |
| M685.8 | 685 | +.51 | point 0.4978 | AMBIGUOUS_TEXT | N994 | See M685.6. In NUMBERS N994, 'mean signed error of the models' -> 'median over the five models of their mean signed error'. |
| M685.9 | 685 | +.31 | point 0.2705 | AMBIGUOUS_TEXT | N994 | 'in the other +.51 and +.31.' -> 'in the other +.51 and +.30.' (together with the rewrite given for M685.6); NUMBERS N994 value '+.508; +.305' -> '+.508; +.3047' |
| M687.14 | 687 | 4 | point 3 | REDRAW_NOISE | N944 | Optional: '(5 on whole, 4 on cut photos)' -> '(5 on whole, 4 on cut photos; 3 on cut photos with most other draws)' |
| M687.4 | 687 | 3 | point 4 | REDRAW_NOISE | N939 | Optional: 'Of 17 verdicts 3 change on whole and 3 on cut photos' -> 'Of 17 verdicts 3 change on whole and 3 on cut photos with our draws (on whole photos 4 with most other draws: UniK3D-L over MoGe-2 without the camera i |
| M697.w1 | 697 | 9 | point 10 | REDRAW_NOISE | N971 |  |
| M704.5 | 704 | 5.4 [−4.8, 14.7] | point 4.941 | AMBIGUOUS_TEXT | N970 | Table S8 caption: '"Over sets": the seven sets as the sample; their ratios count equally, so the middle value differs.' -> '"Over sets": the seven sets as the sample, a t interval of the mean log ratio shown as a gain; t |
| M705.5 | 705 | −1.1 [−25.6, 18.6] | point -3.651; lo -27.93 | AMBIGUOUS_TEXT | N970 | Same caption fix as M704.5 (one edit covers all five over-sets rows). |
| M706.4 | 706 | −17.0 [−28.6, −6.4] | point -17.52 | AMBIGUOUS_TEXT | N970 | Same caption fix as M704.5. |
| M707.6 | 707 | −3.3 [−27.9, 16.6] | point -5.388; lo -23.9; hi 13.13 | AMBIGUOUS_TEXT | N970 | Same caption fix as M704.5. |
| M711.w2 | 711 | 2 | point 1 | REDRAW_NOISE | N901 |  |
| M713.4 | 713 | 6 | point 5 | REDRAW_NOISE | N965 |  |
| M717.2 | 717 | 4 | point 6 | REDRAW_NOISE | N964 |  |
| M718.5 | 718 | 13.5 [−12.0, 33.2] | point 10.68 | AMBIGUOUS_TEXT | N970 | Same caption fix as M704.5. |
| M735.w3 | 735 | 0 | point 3 | REDRAW_NOISE | N993 |  |
| M756.14 | 756 | .004 | point 0.0056 | REDRAW_NOISE | N990 |  |
| M756.2 | 756 | 32.5 | point 29.5 | REDRAW_NOISE | N985 |  |
| M756.5 | 756 | 27 | point 28.35 | REDRAW_NOISE | N985 |  |
| M756.6 | 756 | 69.5 | point 70.8 | REDRAW_NOISE | N985 |  |
| M756.7 | 756 | 70.5 | point 73.9 | REDRAW_NOISE | N985 |  |
| M756.9 | 756 | 84 | point 80.8 | REDRAW_NOISE | N985 |  |
| M758.w4 | 758 | 0.5 | point 0.3723 | LIST_ERROR | N989 (5.1), N986 (13.7) |  |
| M758.w7 | 758 | 4 | point 3 | REDRAW_NOISE | N988/N989 (A3-CV1 run.out.txt own-constant gains) | for the other four nothing is shown -> for the other four nothing is shown, for UniDepthV2-L only just (−2.6% [−5.9, .0]; harm shown in 9 of 20 sets of draws) |
| M758.w8 | 758 | 1 | point 0 | AMBIGUOUS_TEXT | none (paper comment: CV1 run.out.txt, 'description class, largest runs') | the one lead that falls so low is over MoGe-3 -> the one lead that falls below half that gap (6.85 points) is FoundationGeo-1.1's over MoGe-3 (6.7% [−6.8, 18.4]) (and earlier: none falls that low -> none falls below 6.85 |
