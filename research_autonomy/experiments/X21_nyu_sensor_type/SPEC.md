# X21: how far is a depth camera of the PrimeSense type off, and does that change from room to room?
2026-12-24. Approved by the team lead (D146): first step only, one room. No depth model, no GPU. Written before any Redwood data file was fetched. Background: `STEP0.md`. What the review changed: `../X20_ddad_second_truth/REVIEW.md`.

**The verdict can only ever read "a sensor of this type", never "NYUv2's truth is right".**

## 1. Question
On NYUv2 the paper's two model lines share c_place = .77 of the variance V = .00367 of their errors from place to place. A truth that is off by S = .053 (scatter of ln depth between places) would alone give all of it; .0375 would give half. NYUv2 has no second truth that we know of. So we ask: **by how much does the error of such a sensor change from room to room?** Redwood has five rooms with an Asus Xtion Live and a FARO laser scan.

## 2. Measuring one room (`bend.py`, `run_room.py`)
1. **Pictures:** 200 depth pictures, evenly spread over the walk (202 positions, first and last left out); every 10th pixel in both directions, .6 to 8 m, no jump of more than 3% within 3 pixels. Pictures with fewer than 500 such pixels are left out.
2. **Fit:** all pictures are laid onto the scan (2 cm grid) at once, by the distance to the scan's surface. Free per picture: place and turn. Shared by the room: **b0 and b1 in ln(true / camera depth) = b0 + b1 (camera depth - 2 m)**, and one factor for the focal length (525), so that a wrong lens is not taken for a wrong depth. b(z) is this line at distance z.
3. **Start:** the makers' camera places, moved to the scan with the makers' matrix. Its scale helps to place the cameras only; b0, b1 and the focal factor start at 0. The matrix or its inverse: whichever puts more pixels within 30 cm of the scan; both shares are printed.
4. **Second round** with the pictures that lie on the scan: 60% of their pixels within 4 cm of a flat piece of the scan (smallest of the three spreads of the 20 nearest points under 2% of their sum), and a miss of at most 1.5 cm (root mean square with the weights of the fit).

**Files not understood, no result:** pose numbers repeat or exceed the pictures; names of unequal length; fewer than 150 pictures with a pose and 500 pixels; under half of the pixels within 30 cm of the scan at the start.

## 3. Gates. If one fails, the word is "method does not work" and X21 ends
| | Gate | Needed |
|---|---|---|
| 1 | Pictures on the scan | 30, and 15 in each half of the walk (each half fitted alone from the makers' places) |
| 2 | b does not run away | at most .15 at 1.5, 3 and 4.5 m |
| 3 | **Planted stretch:** all camera depths times 1.035, same start; compared at the same pixels, so at 1.035 z | 80 to 120% comes back, at 1.5, 3 and 4.5 m |
| 4 | Both halves of the walk give the same b | within .01 at these distances |
| 5 | **The answer does not hang on one part of the room:** four fits, each without one quarter of the scan's floor plan | range of b at most .01 at these distances |

Gate 3 shows that the fit finds its end point. It does not show that b is right. Gates 4 and 5 look for that.

## 4. What the first step may say
Only "method works; one room" or a gate's word. The bedroom's b is printed as a number, without a verdict on the sensor type. The makers' own scale factor of that room is set beside it.

**Plan for the full run** (5 rooms; its program is written and frozen before it, and may not loosen this):
- b of a room is held fixed beyond the distance that 99% of its pixels do not reach. The share of NYUv2 pixels beyond it is printed.
- **Photo value:** median of b over the measured pixels of an NYUv2 photo. **Place value:** mean of its photos (157 places).
- **Room part:** for each room the mean of the place values; standard deviation over the 5 rooms (n - 1), times 2.37 for the upper 95% end.
- **Bend part:** for each room the standard deviation of the place values; the largest of the 5.
- **Together:** root of the sum of squares. At most **.0375**: "a sensor of this type gives at most half of NYUv2's place part, if NYU's own calibration is no worse than the maker's default; one unit in five rooms".
- Else: "open". This is certain if the room part before the factor is above .016.

## 5. What it cannot show
- Another unit, another product. NYU calibrated its Kinect and converted the raw values itself. So Redwood's constant factor says nothing about NYUv2. That the bend is alike is an assumption, because the same calibration sets both.
- One unit in five rooms says nothing on how much units differ.
- Glass, black and sunlit surfaces are seen only as far as the five rooms have them.
- **Things moved between scan and walk:** moves of 1 to 2 cm keep part of their weight and can shift b by .01 to .03. Gate 5 can see this, but need not.
- A fixed pattern of 1% over the picture can shift b by about .01, and no gate sees it.

## 6. Test on made-up rooms (before the freeze, final programs, 160 pictures each)
| Room | Furniture moved | Largest error of b | Stretch back | Halves apart | Range without quarters | Word |
|---|---|---:|---:|---:|---:|---|
| 0 | no | .001 | 100% | .001 | .001 | works |
| 2 | no | .001 | 100% | .000 | .000 | works |
| 1 | 2 cm | .010 | 100% | .015 | .017 | does not work (gates 4, 5) |
| 3 | 2 cm | .034 | 100% | .063 | .054 | does not work (gates 4, 5) |

## 7. Order of work
Made-up rooms with a known error, with and without moved furniture (`made_room.py`) - review - freeze (`FROZEN.txt`, commit) - fetch the bedroom (4.1 GB) - run once - recount by an agent who writes own programs from these rules (agrees if b is within .01 at the three distances and the word is the same). Unpacking is written after the freeze and may change no rule. Later changes go into `CHANGES.md`. Limits as in X20.
