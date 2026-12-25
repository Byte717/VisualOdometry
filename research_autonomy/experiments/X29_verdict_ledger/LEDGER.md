# X29 verdict ledger of draft 10: one table for an S-section (data, not paper text)

Source: `ledger.csv` / `ledger.out.txt` (one run, commit 31ab891, rules `RULES.md` v3). Every set is exposed. Rows on cut photos are [E, P_cut], on whole photos [E, P_whole], and change rows [E, P_whole − P_cut]. Seven sets, places equal within a set, sets equal, 95% intervals over 10,000 redraws of places with X22's seed. **Class:** ahead (lower end > 0), behind (upper end < 0), not shown. **Feeding:** the same comparison on the other feeding ("not run" where only cut photos exist). **Set drops:** the sets whose removal changes the class, with the new class. **Seeds:** how many of 20 other seeds give another class. **EDGE** (D163): fewer than 19 of 20 seeds give the class. **Counted:** the set drops whose change survives the EDGE reading (non-EDGE on both sides). No row changed class with photos counted equally within a set (axis d).

## Abstract-level rows
| Row | Verdict (as printed) | Feed | Class | Other feeding | Set drops that change the class | DIODE out | Seeds | EDGE | Counted (EDGE reading) |
|---|---|---|---|---|---|---|---|---|---|
| L01 | 5 of 18 runs ahead of MoGe-2, U | cut | {DPH, MA, UK, FG, DP} | not run | KITTI → {DPH, MA}; iBims-1 → {DPH, MA, DP}; HAMMER → {DPH, MA, DP, UK}; DIODE → {DPH, MA, FG} | {DPH, MA, FG} | 0 | no | KITTI, iBims-1, HAMMER (not DIODE: UK's and DP's lower ends there are EDGE) |
| L02 | 2 of 18 ahead of MoGe-2 + .0407, U | cut | {DPH, MA} | not run | ETH3D → {DPH, MA, FG} (FG 11.8 [.9, 20.5]) | same | 0 | no | ETH3D |
| L03 | 0 of 18 ahead of MoGe-2, K | cut | {} | not run | KITTI → {DPH} (16.4 [2.3, 28.3]); HAMMER → {MoGe-2 with normals} (5.0 [.6, 9.1]) | same | 0 | no | KITTI, HAMMER |
| L04 | .0407 over MoGe-2, U: 7.9 | cut | ahead 7.9 [5.2, 10.7] | ahead 7.8 [4.9, 10.8] | none | ahead | 0 | no | none |
| L05 | constant fitted on the other six, U: 4.2 | cut | ahead 4.2 [.6, 8.5] | ahead 5.3 [1.2, 9.6] | KITTI 2.8 [−.3, 5.7]; iBims-1 1.5 [−2.7, 6.1]; DDAD 4.6 [−.2, 10.1]; HAMMER 2.4 [−1.5, 6.2]; all not shown | not shown 2.5 [−1.5, 6.3] | 0 | no | KITTI, iBims-1, DDAD, HAMMER, DIODE |
| L06 | .0407 over MoGe-2, K: −15.3 | cut | behind −15.3 [−19.6, −11.7] | behind −6.7 [−9.7, −4.0] | none | behind | 0 | no | none |
| L07 | .0407 over MoGe-2, K: −6.7 | whole | behind −6.7 [−9.7, −4.0] | behind −15.3 | HAMMER → not shown −1.9 [−5.4, 1.7] | behind | 0 | no | HAMMER |
| L08 | 1 of 3 re-run leads clear (MA), U | whole | {MA} | {MA, UK, FG} | NYUv2, DDAD, HAMMER → {MA, UK}; ETH3D → {MA, UK, FG} | same | 16 | **yes** (UK at −.0) | none (EDGE) |
| L09 | [F] average of four over MetricAnything: 16.5 [5.2, 27.6] | — | not computed (three later sets) | | | | | | |
| L10 | [P] not shown over the best of five: 8.1 [−8.2, 21.1] | — | not computed | | | | | | |
| L26 | size network over MoGe-2 + .0407: 3.8 [−1.3, 8.4] | — | not computed (our own run) | | | | | | |
| L27 | place part shown on five of seven sets | — | not computed (X22: same five on both feedings) | | | | | | |

## Other rows (contribution 1, 5.5 bullets, conclusion)
| Row | Verdict (as printed) | Feed | Class | Other feeding | Set drops that change the class | DIODE out | Seeds | EDGE | Counted |
|---|---|---|---|---|---|---|---|---|---|
| L11 | none of four re-run models ahead with K | whole | {} | {} | HAMMER → {UK} (17.7 [11.0, 23.8]) | {} | 0 | no | HAMMER |
| L12 | UK with own constant: 10.2 [.1, 19.0] | cut | not shown 10.2 [−.1, 19.1] (printed ahead: border) | not shown 5.9 [−4.8, 14.7] | ETH3D, DDAD, HAMMER → ahead | ahead 16.5 [5.3, 26.2] | 14 | **yes** | none (EDGE) |
| L13 | with own constants the same two lead clearly | cut | DPH, MA ahead; no other | not run | KITTI → MA not ahead; ETH3D → DP, FG also ahead; iBims-1 → DP also ahead | holds | 0 | no | KITTI, ETH3D, iBims-1 |
| L14 | DPH over MoGe-2, K: 8.8 [−6.0, 21.0] | cut | not shown 8.8 [−5.9, 21.2] | not run | KITTI → ahead 16.4 [2.3, 28.3] | not shown | 0 | no | KITTI |
| L15 | MA over MoGe-2, U: 14.9 | whole | ahead 14.9 [9.5, 20.2] | ahead 20.6 | none | ahead | 0 | no | none |
| L16 | MA over MoGe-2 + .0407, U: 7.7 | whole | ahead 7.7 [2.9, 12.4] | ahead 13.8 | KITTI → not shown 5.0 [−.1, 9.9]; DDAD → not shown 1.5 [−4.5, 7.0] | ahead | 0 | no | DDAD (not KITTI: EDGE there) |
| L17 | FG over MoGe-2, U: 4.2 | whole | not shown 4.2 [−6.8, 13.7] | **ahead 11.3 [1.2, 20.1]** | ETH3D → ahead 12.6 [3.2, 20.9] | not shown | 0 | no | feeding, ETH3D |
| L18 | FG's change from the feeding, U: −7.1 points | change | behind −7.1 [−9.6, −4.8] | n/a | KITTI → not shown .6 [−1.6, 3.0] | behind | 0 | no | KITTI |
| L19 | UK over MoGe-2, U: 9.5 [−.0, 18.1] | whole | not shown | ahead 11.9 [1.9, 20.8] | NYUv2, ETH3D, DDAD, HAMMER → ahead | not shown | 16 | **yes** | none (EDGE) |
| L20 | UK's change from the feeding, U: −2.3 [−5.0, .2] | change | not shown | n/a | NYUv2 → behind −4.6 [−7.5, −1.9]; DDAD → behind −2.6 [−5.2, −.2]; iBims-1, HAMMER → behind at −.0 | not shown | 0 | no | NYUv2, DDAD |
| L21 | UD over MoGe-2, U: −19.6 | whole | behind −19.6 [−32.6, −8.1] | behind −11.9 | ETH3D → not shown −8.3 [−21.5, 3.8] | **not shown −10.6 [−23.8, 1.1]** | 0 | no | ETH3D, DIODE |
| L22 | over MoGe-2 + .0407, U: UD behind, UK and FG not ahead | whole | holds | holds | none | holds | 0 | no | none |
| L23 | the constant's change from the feeding, K: 8.5 points | change | ahead 8.5 [6.7, 10.8] | n/a | KITTI → not shown .5 [−.3, 1.4] | ahead | 0 | no | KITTI |
| L24 | UD's change from the feeding, U: −7.7 points | change | behind −7.7 [−10.5, −4.9] | n/a | none | behind | 0 | no | none |
| L25 | MA's change from the feeding, U: −5.6 points | change | behind −5.6 [−6.9, −4.4] | n/a | KITTI → not shown −1.3 [−2.8, .2] | behind | 0 | no | KITTI |

## Counts (abstract-level rows L01 to L08; all 23 computed rows in brackets)
- **Feeding** changes 1 [3]: L08 (and L17, L19). Under the EDGE reading 0 [1: L17].
- **One set left out** changes 6 [18]. Per set, abstract-level: HAMMER 5 (L01, L03, L05, L07, L08), KITTI 3 (L01, L03, L05), ETH3D 2, iBims-1 2, DDAD 2, DIODE 2, NYUv2 1. Under the EDGE reading 5 [15].
- **DIODE out** changes 2 [4]: L01, L05 (and L12, L21). Under the EDGE reading 1 [2].
- **Photos equal** changes 0 [0].
- **Seeds:** L08, L12 and L19 are unstable (14 to 16 of 20), all through one comparison each: UniK3D-L over MoGe-2 on whole photos (L08, L19) and UniK3D-L with own constants (L12). No other row differs in any seed.

## Marks
- Original wording (R§7.3): **NO MARK**, because the null control fails (3 rows unstable, at most 1 allowed); the rule alone gives **MIDDLE** (the claim rows give KEEP FRAME, the single comparisons MIDDLE; they differ).
- EDGE reading (R§7.5, D163): **MIDDLE** (the claim rows give KEEP FRAME, the single comparisons MIDDLE).
- The rule gives MIDDLE under each of the 20 other seeds.

Abbreviations: DPH largest Depth Pro 2, DP Depth Pro 2 L, MA MetricAnything, UK UniK3D-L, FG FoundationGeo-1.1, UD UniDepthV2-L, U camera unknown, K true camera.
