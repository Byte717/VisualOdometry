# X12: our texts against the owner's full ideas file

2026-12-23, one agent, nobody has recounted it. All 2,752 lines of `reasonedIdeas/REASONED_IDEAS.md` read. **"l." = line of that file.** Stages A to C had not seen about l.155-1984, 2006-2087 and 2241-2487. No model run, no score, no depth map opened, no other file changed.
*Measured* = from stored, exposed records. *Calculated*, *quoted*, *estimated*, *guessed* as written. U / K = camera unknown / given; raw = not rescaled with true depth.

## Answer
1. **No verdict of Stage A falls.** E12, N3, E76, E28 and E59 were tested as Round 9 means them. Several sentences around them are too wide, too narrow or wrongly quoted (parts 1 and 2).
2. **One cheap test was missed, and it could decide the most.** The file names a test of the DIODE focal that needs only photos (l.1764, 2598). Small copies of the 80 photos are on this disk. So "it needs 2.77 GB" is wrong for the focal. N3, Fix B and the paper's true-camera numbers on DIODE hang on it (part 4).
3. Both kept ideas are new against the file and not killed there. Each needs neighbours and one caveat added (part 3).
4. The excerpts were faithful: every text line stands word for word in the file, except one line cut short. The size difference is exactly the later "Housekeeping" note (l.2748-2752).

## 1. Do the tests fit? What must change
**Must** = before `SUMMARY.md` is written. **Should** = when the file is next touched.

| | Place in our files | Fault | Change |
|---|---|---|---|
| **Must** | `RESULTS.md` 130; `E28_trace.md` 8, 11, 59 | "The test that would settle it needs DIODE validation data (2.77 GB)". The photo-only test needs no download. Line 59 names it, but not that the photos are here | Say: focal = photo-only test on stored photos first; axis or ray = flat walls in the stored maps; the 2.77 GB only if both stay unclear |
| **Must** | `RESULTS.md` 127; `E28_trace.md` 47-59 | A condition is missing. If DIODE holds ray length and the true focal is about 887, a right-angle fit returns a focal 1.22 to 1.58 times too long; seen is 1.49 (l.1447, 1529, derived). An equal-angle grid (about 978 px) is a third case (l.1530) | "The public check points to 1321" holds **only if the files hold axis depth**. NOT SETTLED stays. The file's own last guess for 1321 is 50 to 65% (l.1997) |
| **Must** | `RESULTS.md` 9, 150 | E18 stands under "Closed". It asked whether lost context or resolution causes the rest of the zoom error (l.295). It only lost its gate (l.2640); nobody answered it | Move to "stopped, question open". The same for the focal gain of the canonical warp (l.449, 2583), which is not named at all |
| Should | `RESULTS.md` 9 | "Rank-1 edit: not tested, stays unopened" | Add: already eliminated in the file as E20 (l.2666) |
| Should | `RESULTS.md` sections 1 and 6, E45 | The file has its own kill mark for this fix: a spread of beta between sets above +-0.1 (l.299). Our measured shares, 62 to 112%, break it without any straight-line calculation | Add; it is the firmest reason. Also: E45 is written for a **known** crop factor (l.296). We tested the form without it. With a known crop, run the full photo and cut the output: change 0 by construction (l.1019, 2655) |
| Should | `RESULTS.md` section 1 | The file counts harm in raw AbsRel (l.298, 2586), we in size error | Say so, and that our AbsRel estimate trips too for fixes A: KITTI +2.8 to +11.4% (calculated, raw, U; usable in NYU and KITTI only) |
| Should | `RESULTS.md` section 1 | The size error **on the crop** is not printed, though `IDEAS.md` hole 1 asks for it | Add the stored E020 values, ViT-L, 1.5x, 191 photos, all photos equal, raw: U .127 to .196, K .095 to .119 (measured; also l.863, 965-967) |
| Should | `RESULTS.md` 48, 74 | The file calls 40% of the zoom error removable (l.262, 1916) and expects 15 to 35% less (l.2584) | Say: the five fixes *raise* it by 2 to 19% (calculated, raw, U). The 40% is an average; for ViT-L it is about zero in ETH3D (.091 to .089) and DIODE outdoor (.082 to .085) |
| Should | `RESULTS.md` 101; `SPEC.md` 105 | "Narrower than the owner's sentence" sounds like our objection | The file says it itself: such a test is "descriptive only" unless the test photos match the training prior (l.1488). Cite it. Add: even with the focal settled, N3 speaks only about this mix of cameras |
| Should | `SPEC.md` 105 | "r_min is neither in the records nor in the excerpts" | MoGe-2's training crop ranges are at l.2019, but for its training sets, not for our four cameras. The second check still cannot run. Record it in `RESULTS.md`; SPEC stays frozen |
| Should | `SPEC.md` 217 | "model not named in the excerpts" | It is MoGe-2 ViT-L (l.1500). Its shares (112, 65, 84, 66, 91%) are medians over photos: I get the same five numbers (measured). Ours (112, 67, 85, 62, 89%) are scene means. Note in `RESULTS.md`: no contradiction |
| Should | `RESULTS.md` 20 | E59 wants the kind of mean named (l.2557) | Write "arithmetic mean" |
| Should | `RESULTS.md`, DIODE rows | Round 5 forbids intervals on 3 DIODE scans (l.1553); Round 9 bars only fewer than 3 (l.2557) | One sentence that we follow the later rule |
| Should | `E28_trace.md` 51 | "Most likely comes from this hand fit (inferred)" | The file says the Hugging Face page of the set adopts that correction (l.1524). I did not reopen the page |
| Open | `RESULTS.md` 129, 132 | Out of date since D113 and `E28_second_draw.md` | Metric3D's ETH3D numbers stay out of rankings (the file wants the same, l.2120). The list did **not** pass and is to be made again |

**E76:** fits (l.2490-2493, 2638). The file already knew that R158 is one seed, best of four (l.1646), without a gain on Booster final (l.475). Its expectation, "mostly not an offset", is not confirmed.
**E13:** ours is right. MoGe-2's stored `delta_S` is -.111 under U and K on the first NYU photo; +.406 there is its focal ratio and DA3's `delta_S` (measured). So l.484 and l.572 ("under K, delta_S contains the zoom") are wrong for MoGe-2.

## 2. Quotes and claims about the file
| Our text | Right? | Change |
|---|---|---|
| `IDEAS.md` 118, "read excerpts" | true | Point to this check |
| Hole 1, "A zoom should not move the prediction" | **Not a quote.** The file says "the ideal is 0" (l.63) and itself grants a part that no fix can remove (l.255-262, 1914) | Drop the marks. New is only: a constant answer gets a perfect zoom score |
| Hole 2, lens part larger | Shortened quote; hits the opening only. The file gives the focal 42% of the squared error, 23% of the variance (l.1127-1128) on its 200 photos and adds "plus focal length" (l.1103) | Name both numbers and photo sets (ours: 58%, 4,325 photos) |
| Hole 3, 65% | Right, but the file says it too (l.1132) and still repeats 65% (l.2010, 2244) | Credit it |
| Hole 4, "The photo holds no more size information" | **Not in the file.** It says "no new information about scale", not "cannot reduce error" (l.1855), and caps averaging at -5 to -11% raw AbsRel (l.1886) | Rewrite: our .146 to .097 (size error, raw, U, other photos) questions that cap |
| Holes 5, 7, 8 | Right (l.2571, 2728; l.131, 307; l.21) | Hole 5 is a paraphrase: drop the marks |
| Hole 6, edge ideas fell by raw AbsRel | **Half right.** E37 also fell on two edge results: E006 (l.2383) and Depth Pro, F1 -.051 (l.2382) | Add them. The point stands for E38 |
| Hole 9, range compression | The file dropped the general form itself (l.1435-1439), gave 50 to 80% to inflated labels (l.1584) and says slopes below 1 are normal (l.1639) | Reword: our unit finding answers the file's open question |
| Hole 10, "cite a measured number" | Wrong word | "carry the label MEASURED": 11 of 66 (recounted). More of them give numbers |
| `LITERATURE.md` 100 | Right | Add: Booster's 12.9% is R158's, not MoGe-2's (l.1338). RELLIS-3D is nowhere in the file; HAMMER with true camera is, for Metric3D (l.2012) |
| `LITERATURE.md`, E29 | Right, support missing | Add the file's rulers from the makers' small pictures: at least 1.8, 2.4 and 2.6 to 3.1 times too large (l.1568); far and near scenes have different focals (l.1572, weak). Fits 2.835 |
| `lit_E53.md` 81, `lit_E61.md` 13, `lit_E29.md` 50, "not in the excerpts" | Now found | l.1465 and 1641; l.1647 and 1787; l.1441-1443 and 1568. No new source for E61 |

## 3. Our ideas against the file
- **Kept 1 (who wins on the next set): new, not killed.** Cite as neighbours l.1903 (constant offsets do not carry over between sets) and l.2085 (MetricAnything's lead of 34.2% is 73% KITTI; 13.3% without it).
- **Kept 2 (fat rims): new for edges, not killed.** The same mathematics for the size of a whole photo is there: weighting by 1 / depth pulls near by 2.2 to 6.1% (l.469, 1486). So `IDEAS.md` 78, "none named a cause, a direction or a formula", is true for edges only. The kill of E37 and E38 (no raw gain) does not hit it. **Two caveats for its test:** MoGe's training already has an edge loss, weight 1 (l.2375), which must stay the same in all three runs; and short retraining alone cost Booster .07 to .22 in edge F1 (l.474-475).
- **Dropped ideas already in the file, same outcome:** allowed change under a crop (l.255-262), patch grid (E74, l.2338, 2508), disagreement (E15, l.510, 2193), AbsRel leans near (l.1486), few places (E59, l.1745), ceilings (E55, l.1212, as an input; rulers as a check of labels, l.1114), asking again (E26, E56). Not found there: wires, tagged metres, ring correlation, the yardstick. No drop has to be reversed.

## 4. Cheap tests we missed (only inside the owner's list)
1. **E28, focal from photos alone. Recommended; the lead rules.** Neighbouring photos of one scan differ by a pure turn; 10 degrees move the centre by 233 px at 1321, 156 px at 887 (l.1764). It opens no depth, and axis or ray cannot fool it. *On this disk:* `DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/maps/diode_*.npz`, 80 photos, 192 px wide by the code, so about 44 against 29 px (calculated; an equal-angle grid gives about 32, hard to tell from 887). By their names (read as degrees) 16 of 19 scans have more than one photo; 10 pairs lie 10 degrees apart both ways. *Limits:* the same files hold depth, so read the `rgb` part only; overlap and texture not looked at. *Cost (guess):* 1 to 2 hours, CPU minutes. Fix the marks first.
2. **E28, axis or ray from flat walls** in the same maps, with ready rules (l.1759-1763). Already known to us (D109). It opens depth: needs a yes. MoGe's copy only, 3 scenes per half, locked ETH3D scenes kept out of the control.
3. **Not worth a run:** N3's hint from Middlebury (U to K moves MoGe-2 by +.086; a lagging guess predicts +.077, none +.02; l.1502, derived). Mention only. F0 of E53, see part 5. The SUN half of E76 was cut by Round 9: background.

## 5. Round 9: what our work answers
| Item (l.2722-2744) | State |
|---|---|
| Decision 1, sample photos | **Still the owner's.** We have only published shares: camera data in about 40% of web photos, 86% of fresh phone photos (quoted) |
| Decision 2, download budget; ledger part of action 3 | Not touched by X12 |
| Decision 3, GPU for E53 | Advice: no. Park until MAGE's weights are out. **F0 cannot decide it:** l.1790 kills E53 if any set is off by more than .03 with the true camera, l.2608 kills it if *none* is. KITTI is off by -.080 (l.649, measured), so the first wording kills and the second passes, both without a run |
| Decision 4, fresh far rooms (E61) | Answered: no open set has enough places (70 by our rule). Only a described check is possible |
| Decision 5, scope | Not ours |
| Decision 6, edges | One round done. No idea that sharpens edges; one possible explanation (kept 2) |
| Action 1, E13 and E12 | **Done.** No zoom fix lives, so E18 is not run. E67 not run: the owner closed it |
| Action 2, free parts of E28 | Tracing done. Metric3D gap: cause LIKELY the focal. Open: right focal, axis or ray, and `research_reset/data/interface.py:241` still says "verified" where the file wants "assumed" (we may not edit it) |
| Action 3, photo-data script, rules for E29 | Not done. E29 has shrunk to one known length per far scene |

## Not checked
The files under the l. references, web pages, the photos of part 4, and X6, X11 and the fresh sets. The housekeeping note says all `.npz` were deleted (l.2749); on this disk they are still there and in git.
