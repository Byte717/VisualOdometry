# X29 result: the abstract's verdicts are not set by the feeding but by single small sets; the rule gives MIDDLE in both readings, and NO MARK under the original wording because three rows sit on the border

2026-12-25, X29 (verdict ledger of draft 10). Rules `RULES.md` v3, committed with the program in 31ab891 before any real number (sha256 c21e2601…e806 and 7494ebd4…cea). One run (`ledger.out.txt`, `ledger.csv`, `shared_offset.out.txt`), exit 0, 26.6 CPU min. Every number is on exposed sets: [E, P_cut] for cut rows, [E, P_whole] for whole rows, [E, P_whole − P_cut] for changes. The table for the main lead is `LEDGER.md`.

## Marks
| Reading | U1, claim rows (8) | U2, single comparisons (25) | Mark |
|---|---|---|---|
| Original wording (R§7.3, null control of R§7.2) | KEEP FRAME: F = 1 (L08), B = 6 | MIDDLE: F = 3, B = 14, largest s(v) 6 of 25 | **NO MARK** (null control fails: L08, L12, L19 unstable); the rule alone gives **MIDDLE** |
| EDGE reading (R§7.5, D163; adopted after X29's forecast, from a paper-wide rule set independently of X29) | KEEP FRAME: F = 0, B = 5 | MIDDLE: F = 2, B = 13 | **MIDDLE** |

- The rule gives MIDDLE under each of the 20 other seeds (R§7.4, description).
- Why the units differ: in claim rows the feeding changes only one abstract sentence ("1 of 3 rerun leads is clear", L08), which is itself on the edge. Counted as single comparisons, the feeding changes three: UniK3D-L and FoundationGeo-1.1 over MoGe-2 with U (ahead on cut, not shown on whole) and FoundationGeo-1.1 with K (behind on cut, not shown on whole). Under the EDGE reading UniK3D-L's change drops out (its whole-photo side is EDGE), leaving two.
- KEEP FRAME's second condition holds in both units: set drops change more abstract rows than the feeding (6 against 1; HAMMER alone changes 5 of 8, KITTI 3 of 8). REFRAME's first condition holds for HAMMER left out in U1 (5 of 8 ≥ 1/3) but its second (F ≥ 2) does not; in U2 no single value reaches 1/3 (largest 6 of 25).

## Controls
- **Gate P holds** (P1 points, P2a X22-draw ends, P2b 19 printed cells, P2c L13 on the first 4,000 draws, P4 claims). Border at base: L12 (UniK3D-L with own constant) prints 10.2 [.1, 19.0] (other draws); X22's draws give 10.2 [−.1, 19.1], not shown. Ends printed from other draws differ by at most .2 (P3).
- **PC-b holds** on both feedings, through the ledger's own code path: +.20 on MoGe-2's K errors on HAMMER in the plain column only makes L06 ahead 11.7 [9.1, 14.6] against −13.4 [−17.7, −9.3] without HAMMER (flagged), and L07 ahead 16.9 [14.1, 20.1] against −1.9 [−5.4, 1.7] (flagged); the without-HAMMER draws equal the unplanted ones; no other drop is flagged. The brief's +.05 version: not flagged on cut, flagged on whole, as R§7.1 says it must be by construction.
- **C-a holds** (L06 and L07 are each other's feeding, value by value).
- **Null control (original wording) fails:** 3 of 23 rows unstable (at most 1 allowed). L08 and L19 differ from base in 16 of 20 seeds (one comparison: UniK3D-L over MoGe-2, U, whole, lower end −.0 with X22's seed and above 0 in most others), L12 in 14 of 20 (UniK3D-L with own constants). No other row differs in any seed. Over distinct comparisons of all members, 3 are unstable (UniK3D-L U whole, UniK3D-L with own constant, UniK3D-L ViT-B over MoGe-2, which never touches a claim). Under the EDGE reading the null control holds by construction and is no test.
- **SO1 and SO2 hold** (identities): the shared-offset description is valid.

## Counts per axis (abstract-level rows L01 to L08; all 23 computed rows in brackets)
| Axis | Original wording | EDGE reading |
|---|---|---|
| (a) feeding | 1 of 5 run: L08 [3 of 13: L08, L17, L19] | 0 [1: L17] |
| (b) one set left out | 6: L01, L02, L03, L05, L07, L08 [18] | 5 [15] |
| per set (AL) | HAMMER 5, KITTI 3, ETH3D 2, iBims-1 2, DDAD 2, DIODE 2 (cut rows), NYUv2 1 | |
| (c) DIODE out | 2: L01, L05 [4] | 1: L05 [2] |
| (d) photos equal | 0 [0] | 0 [0] |
| (e) seeds | 1 unstable: L08 [3: L08, L12, L19]; none on the border | EDGE rows: L08, L12, L19 |

What hangs on what (abstract-level; full table in `LEDGER.md`):
- **Stable on every axis:** L04 (the constant with U, 7.9 [5.2, 10.7]; 7.8 on whole photos) and L06 (the constant's harm with K on cut photos, −15.3 [−19.6, −11.7]; it holds without any one set).
- **Hang on HAMMER:** L07 (the harm on whole photos: −1.9 [−5.4, 1.7] without it), L03 (MoGe-2 with normals ahead with K without HAMMER, 5.0 [.6, 9.1]), L01 (FoundationGeo-1.1 drops out), L05.
- **Hang on KITTI:** L01 (5 → 2: DPH and MA only), L03 (DPH ahead with K, 16.4 [2.3, 28.3]), L05.
- **Hangs on ETH3D:** L02 (FoundationGeo-1.1 joins over MoGe-2 + .0407, 11.8 [.9, 20.5]).
- **L05** (a constant fitted on the other six, 4.2 [.6, 8.5]) is not shown without KITTI, iBims-1, DDAD, DIODE or HAMMER; it holds on whole photos (5.3 [1.2, 9.6]).
- **L08** ("1 of 3 rerun leads is clear") is EDGE: UniK3D-L's whole-photo lower end is −.0, and in 16 of 20 seeds it is above 0 (2 of 3 clear).

## Description: how the feeding moves the five re-run models (`shared_offset.out.txt`) [E, P_whole − P_cut]
- One shared per-set offset a(s, c) explains **79% [77, 81]** of the sum of squares of the five models' moves over the 12 set-camera cells, **76% [72, 79]** without KITTI.
- **KITTI with K** is almost one offset: a = −.075 [−.078, −.072], the five deltas −.063 to −.089, range .027 [.023, .034] (cell share .98).
- **Model-specific cells:** KITTI with U (share .33: MoGe-2 +.057, FoundationGeo-1.1 +.079, the others about 0), HAMMER with U (.17), DDAD with K (.25), iBims-1 with K (.06). NYUv2 with U is one offset (−.028; share .97); DDAD with U mostly (a = +.056; UniDepthV2-L +.105).
- **D3, the 14 runs not re-run, if their errors had not moved** (description only, outside the ledger and the marks): the largest Depth Pro 2 would be ahead of whole-photo MoGe-2 with U (18.4 [11.1, 24.8]), over MoGe-2 + .0407 (11.5 [1.9, 19.9]) and **with K (14.4 [2.0, 25.2])**, because MoGe-2 itself is worse with K on whole photos (.092 → .098). Its K class would change with a uniform move of +.005 farther or −.100 nearer; the five re-run models moved by −.063 to −.089 on KITTI with K and by −.023 to +.027 on the other sets. Depth Pro 2 L would be not shown in all three. Of the 14, one has the lower end above 0 with U, one over +c, three with K (the largest Depth Pro 2 and two MoGe-line runs, MoGe-2 with normals and MoGe-3, which on X17's evidence would move like MoGe-2, so their no-move numbers are not credible).

## Forecast (R§10, written before the run, not blind) against the result
| Forecast | Result |
|---|---|
| Gate P holds (85%) | holds |
| PC-b holds (95%); brief's version flags whole, not cut (95%) | holds; as forecast |
| Null control fails (80%); L08, L19, L12 unstable, L20 and L05 maybe | fails; L08, L19, L12; L20 and L05 stable |
| U1: F = 1 (80%), B ≥ 6, KEEP FRAME (80%) | F = 1, B = 6, KEEP FRAME |
| U2: F = 3, MIDDLE (85%) | F = 3, MIDDLE |
| "NO MARK (null), the rule gives MIDDLE" (60%) | yes |
| Seed robustness: MIDDLE in ≥ 15 of 20 (70%) | 20 of 20 |
| EDGE rows L08, L12, L19 (90%), L20 (40%), L05 (20%); EDGE mark MIDDLE (65%) | L08, L12, L19; MIDDLE |
| Share explained by a between .4 and .7 (55%); lower without KITTI (65%) | **.79** (missed); lower without KITTI (.76) |
| D3: DPH ahead with U (85%); lower end above 0 with K (35%) | ahead; above 0 with K (2.0) |

## Novelty (QUESTION_1, answered by the lookups chat, `research_autonomy/context/online/ANSWERS.md` "Q-X29 feeding novelty", read only after the commit)
- **Feeding flips verdicts: partly known.** Order changes with input *size* (L. Jiang, arXiv 2610.27199, Table 3) and with a camera number left stale after cropping (Kim and Lee, Electronics 15(10) 2180, 2026, Table 5) are published; DIMED [1] (sec. 4.1) shows rankings depend on giving the camera. Nothing found for the loader's crop and rotation with the camera handled correctly, nor for a baseline control flipping.
- **Loaders use the true camera in "unknown camera" runs: partly known.** MoGe's loader code does it openly (dataloader.py l.109-204; `--oracle` decides only what the model gets), and [1] describes the re-projection (p. 17, 19); nobody found names it as a problem or measures it. Depth Pro feeds ETH3D raw and says so (p. 33). Loaders of UniDepth, Metric3D and Depth Anything 3 were not checked.
- Safe wording proposed there: "Input size and camera handling are known to change the order of models [Jiang; Kim and Lee; 1]. We found no study that does this for the crop and the rotation of the benchmark loader."

## What the ledger cannot show
- Whether any verdict is true: all sets are exposed; a stable class is a robust description of these photos.
- Truth errors: HAMMER carries the most class changes (5 of 8 abstract rows). Whether HAMMER's ruler is right is X28's question; until X28 answers, rows that hang on HAMMER are fragile but not known to be artefacts.
- The 14 runs not re-run on whole photos (only D3's no-move numbers), the three later sets, our own MoGe-2 run, two axes at once, other units of places (NYUv2 has 215 scenes; the paper's blocks are 157).
- Caveats outside the abstract, contribution 1, the 5.5 bullets and the conclusion.

## Run record
- Inputs and checksums: printed at the head of `ledger.out.txt` (npz 3a4c1fb5…ce04e; records.jsonl.gz ea51f211…f090, matching `results/x22/SHA256.txt`; git HEAD at the run 31ab891).
- CPU: the run 26.6 min (1,598 s user); dry runs on made-up numbers 11.4 min in all; selftests under .5 min; the blind recount 7.3 min (it wrote a faster refit, checked exact against the reference). Total about 45 CPU min of the 60 allowed. No repeat; no program error.
- Output checksums (sha256): ledger.out.txt 114f9a66…42f, ledger.csv c56d1b24…52b, shared_offset.out.txt 63ab3e0f…a49.
- Reviews: `REVIEW_1.md`, `REVIEW_2.md` (33 points, all taken over, RULES §13). Approval: RULES §14.
- **Blind recount agrees in every cell** (`recount/`: a fresh agent's own program from RULES.md and the raw files, without X29's outputs or program). All 2,939 cells of `ledger.csv` (23 rows and their members; base, axes a to d, 20 seeds) have the same class, and points and ends are identical to four decimals (same draws). All 71 EDGE lines agree (EDGE rows and counted changes). Gate P, C-a, PC-b, the null control, both units' rule and both marks, the EDGE rows and the shared-offset numbers agree. Two reading notes from the recount, neither changing anything: it lists s(feeding) for U2 as the 5 units that change (the rule uses F = 3 comparisons; the largest s(v) is 6 of 25 either way); and the one not-counted claim change that a different member status could touch (L01 without DIODE, UniK3D-L) differs in 7 of 20 seeds under both readings of the status.
