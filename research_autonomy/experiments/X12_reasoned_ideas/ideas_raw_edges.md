# Raw ideas, angle: depth edges (X12, Stage C)

2026-12-23. Not checked by anyone else. No depth model was run, no GPU used, no data or weights fetched.

- *Measured here*: my sums on stored predictions. Good for rejecting, weak for supporting.
- *Reported*: from a paper, read through a page-reading tool, often only its first 100,000 characters.
- *Computed*: arithmetic. *Guess*: mine.

## In short
1. **The loss pays for fat rims.** Models trained with an error divided by true depth draw near things too wide. Models trained on log distance do not. This passed a test whose marks were written first. **The best of the three.**
2. **The field's edge score measures sub-pixel shift.** Exact truth, moved half a pixel, scores .51 against itself. Also passed its mark.
3. **Wires against the sky may be deleted by a cut at .5.** Not tested.

None of the three improves the average depth error. They are findings, and fixes for what a person sees.

**Already taken:** removing the smear between two depths ("flying points"): MDA 2606.02552, MonoManiac 2612.11021, Pixel-Perfect Depth 2510.07316, Marigold V2 2609.08084, MoGe-3 2607.17967. One more method there is worth nothing.

---

## 1. The loss pays for fat rims

**Claim.** A depth loss divided by true depth (MoGe-2, MoGe-3, FoundationGeo) makes near things too wide at uncertain edges, more so the larger the depth jump; a loss on log distance does not.

**Why, with a number.** Person at 2 m, wall at 6 m.
- Wall pixel drawn as person: error 4 / 6 = .67. Person pixel drawn as wall: 4 / 2 = 2, three times dearer.
- So "person" is the cheaper answer as soon as its chance is above 1/4, not 1/2.
- For a jump R = far / near and an edge known to within s pixels, the best place is too far out by s x Phi^-1(R / (1 + R)). For R = 3 and s = 2 px: 1.35 px on each side.
- AbsRel has the same lean, so it rewards the rim. At R = 3 leaning cuts the edge error by 20% (computed).

**Measured here.** 692 PanoInfinigen photos (exact computer-made truth), camera not given, stored 384 px maps. Lean in map pixels; plus = near thing too wide. 95% from redrawing photos.

| Depth jump R | FoundationGeo (error / true depth) | UniK3D (log distance) | Difference |
|---|---:|---:|---:|
| 1.35 to 2 | +.087 [.062, .111] | -.041 [-.063, -.018] | +.127 [.102, .153] |
| 2 to 3 | +.201 [.153, .250] | -.044 [-.085, -.003] | +.245 [.203, .290] |
| above 3 | +.410 [.346, .472] | -.089 [-.137, -.045] | +.498 [.443, .557] |

At the largest jumps this is about 4 px in a 4,032 px photo. UniDepthV2 (log depth) behaves like UniK3D (-.046 at R above 2), MetricAnything's point map (started from MoGe-2) like FoundationGeo (+.253).

**Three checks, thought of after that result, marks written before their numbers**

| Check | Result |
|---|---|
| Is it only how a model blends two depths? Hardest midpoint (1 / depth), R above 2 | Difference stays: +.281 [.240, .323] |
| More lean where the edge is less certain? Thirds by UniK3D's own spread | +.172, +.194, +.366. Grows, but hardly between the first two |
| Real photos? ARKitScenes, 800 photos, 20 places, MoGe-2 minus UniK3D | +.074 [.005, .138]. **Thin**; with the 1 / depth midpoint the interval touches zero |

**Against it, or open**
- **Loss and model family go together.** The leaning models are MoGe or close to it; UniK3D and UniDepthV2 share authors. Only a training test can separate loss from family.
- The lean is 50 to 65% of the formula's. My spread per edge includes rounding to whole pixels.
- MoGe-2 itself has no stored maps on exact truth.
- MetricAnything's paper gives its depth student a log loss and does not say which loss the point map has. If also log, its lean is inherited or speaks against the claim.
- **Old records of MoGe-2 against measured truth are mixed.** Share of far pixels drawn near minus near drawn far: DIODE indoor +.021 [.010, .034], outdoor +.020 [.001, .042], NYU -.012 and KITTI -.017 (undecided), **ETH3D -.017 [-.026, -.006], the opposite sign.** On ARKitScenes even the log models lean +.18 to +.33 against the laser, so measured truth has its own lean at edges. That may explain ETH3D; not shown.
- A second count on coarse 192 px maps is mixed too (map pixels, plus = too wide): DIODE outdoor +.161 [.067, .255], indoor +.034 [-.004, .069], **NYU -.057 [-.084, -.027], opposite again.**

**Nearest published.** TWISE, 2104.02253 (depth completion): a lopsided loss used on purpose to get the near surface. Its rule picks "near" when g^2 is above P(far) / P(near). **The mathematics is therefore known.** Dividing by true depth is the same loss with g = square root of R; TWISE's chosen g = 2 is reached at R = 4. New here: the *standard* loss and the *standard* score are such a loss, with a measured rim and a control. Displacement fields (2002.12730) move badly placed edges and state no direction. About six searches found no paper with this point; that is not proof.

**Nearest thrown out here.** E009/E010 and E001-E034 (edge relocation), E37/E38 (edge decoder, clean-up). They moved edges towards a teacher or sharpened them. None had a cause, a direction or a formula.

**Next kill test (needs the owner's yes).**
1. MoGe-2 on the same 692 photos, as they are and blurred: about .2 GPU hours. **Killed if** MoGe-2 minus UniK3D at R above 2 has its upper end below +.10 map px, or if blur does not raise the lean.
2. One network, two short fine-tunings that differ only in the weight (1 / true depth, or log): about 2 to 3 GPU hours, plus code and review. **Killed if** the lean differs by less than .10 map px.

**Odds (guess).** Cause confirmed by step 2: 60%. A short paper of its own: 15%. Better average depth: about 0; AbsRel should get slightly *worse*.

**Best case.** One line in the loss removes a rim that people see and that spoils widths for robots, and a clear reason why chasing AbsRel keeps it.

---

## 2. The edge score measures sub-pixel shift

**Claim.** Depth Pro's edge F1, used to rank models by sharpness, allows no shift, so two equally valid truths half a pixel apart agree only about half.

**Why.** A jump counts only between the same two pixels. A straight edge moved by d pixels (d below 1) keeps a share of about 1 - d.

**Measured here.** 603 PanoInfinigen photos, truth read at even or at odd pixels. Mark written first: killed above .80, supported below .65.

| Scored against the truth | Edge F1 |
|---|---:|
| Truth, half a pixel right | .506 [.497, .515] |
| Truth, half a pixel down | .505 [.492, .517] |
| Truth, half a pixel both ways | .339 [.332, .347] |
| Truth, one pixel right | .235 [.227, .242] |
| Four models | .331 to .381 |

The models score like exact truth moved half a pixel both ways. Reported differences are small beside this: MoGe-3 L 16.0, MoGe-2 15.6.

**Second fact, measured here.** Real test sets rarely have truth on both sides of a jump. In 192 px wide truth maps, neighbours are both valid at 0 of 8,559 jumps in NYU, 2.7% in DIODE indoor, 9.8% in DIODE outdoor, 11.9% in ETH3D. The rim a person sees is mostly not scored. (Wide gaps can include slopes. I did not trace who removed the pixels.)

**Limits.** My own code for the score; its rules match the public code as I read it. Same-pixel truth gives .941, not 1, because directions without any edge count as zero. The 384 px size makes shifts matter more than at full size. A low model score can have other causes than shift.

**Nearest published.** RealOOB 2608.30820 (strict edge F1) and 2510.19814 (depth scores against human judgement); by my reading neither tests a shift. iBims-1's edge error (1805.01328) uses a distance to the edge, without direction.

**Nearest thrown out here.** Nothing on this score. `ideas_raw_measure.md` treats AbsRel, not edges.

**Kill test.** Second agent, own code, the authors' score code, full-size truth of two more exact sets: about 2 hours, CPU. **Killed if** half a pixel costs less than a fifth, or if a score with 1 px of slack ranks eight models the same way. The ranking needs stored full-size maps or a small model run (owner's yes).

**Odds (guess).** Holds: 80%. A paper of its own: 5%. A section beside idea 1: 30%.

**Best case.** Papers report the *signed* edge shift, its spread and the missing share instead of one hit rate. That score would show idea 1 directly.

---

## 3. Wires against the sky are deleted by a cut

**Claim.** Thin things vanish against the sky in MoGe because its sky mask is cut at .5, not because the depth part has lost them.

**Why.** The mask learns the chance that a pixel is solid. A 2 cm cable at 40 m, with a focal length of 700 px, is .35 px wide, so its pixels should get about .35 and are cut. The depth part learned only from solid pixels, so its value there may still be the cable's. In the pinned public code the cut is `mask > 0.5`, and everything below becomes infinitely far.

**Fix without training.** Keep a pixel down to about .15 if it belongs to a thin line; leave thick outlines at .5.

**Nearest published.** UCorr 2509.14989 trains a network for wires. MoGe-2 names thin lines as a limit. Two searches found nothing on the cut itself.

**Nearest thrown out here.** Nothing on masks. E37/E38 refined edges that were already there.

**Kill test (needs the owner's yes; the mask was not stored).** MoGe-2 on 30 to 50 exposed outdoor photos, keeping mask and uncut depth; mark lines up to 3 px wide against clear sky from the photo alone. Minutes of GPU, about 2 hours of work. **Killed if** 90% are already kept, or more than 70% of the lost ones have a mask below .05, or their depth is more than 20% off the thick end of the same thing.

**Odds (guess).** Real: 35%, because sky labels on real training photos may themselves miss wires. A paper: 3%.

**Best case.** A small free fix for drones and robots. Test sets would not show it.

---

## To disclose
- **I broke a limit.** The old records (D001) hold 40 ETH3D photos, 9 of them from the locked scenes delivery_area, pipes and terrace (3 each). My first ETH3D sums read them. My scripts print only pooled numbers. I found this at the end, blocked the scenes (`edges_check/locked.py`) and recounted: the numbers above are without them (31 photos). With them the difference was -.015 instead of -.017, so averages that contain locked scenes were seen.
- The tests of ideas 1 and 2 read stored files on the cluster: one CPU process at a time, about half a minute to a few minutes each, nothing written there.
- One early file search on the Mac ran over the 30-second limit and was stopped.
- DIODE has only 3 scenes per part, so its intervals are too narrow. PanoInfinigen photos are one per place, but all come from one generator.

**To recount:** `edges_check/` has the marks (`MARKS.txt`), the scripts and their outputs.
