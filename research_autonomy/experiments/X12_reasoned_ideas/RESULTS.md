# X12 Stage A: results
Written 2026-12-23 from the one run of the frozen rules (`SPEC.md`; rulings D100, D108, D109). Tables are made by script from `stage_a_a.json`; `stage_a_b.json` agrees (section 4). Only the signed zoom errors, the enlarging factors and the averages without NYU come from my own script (section 5, point 4). Full tables: `stage_a_a.out.txt`. Repaired the same day after `REVIEW_results.md`; no verdict changed.

## In short
The project predicts metric depth from one photo. Stage A re-used stored results; no depth model was run. All records are **exposed** (used many times before): a screening result, no claim about new data.

| Asked | Fixed sentence of `SPEC.md` | Closes | Does not close |
|---|---|---|---|
| **E12**: can one straight-line correction of the model's focal guess make depth steadier under zoom without harm to the plain photo? | "On stored, exposed records none of the five tested straight-line corrections of the focal guess passes the owner's marks for MoGe-2 ViT-L, and each failure is larger than chance; calculated, not run." | these slope fixes, E45 (focal de-shrinkage) and E18, for our base model | other kinds of fix; the rank-1 edit of the size head (not tested, stays unopened) |
| **N3**: is the guess a Bayes guess, pulled towards the usual cameras? | Base model: "The answer changes with the DIODE focal, which E28 has to settle; N3 decides nothing." | base: nothing. FoundationGeo: "its prior is this mix of cameras" | a pull towards another prior |
| **E76**: was the gain of the retrained model R158 one constant, or per photo? | "On Booster's 24 scenes R158 has no proven gain in size error, so there is nothing to divide." | R158 as evidence for *or* against per-photo learning | the question itself; "no proven gain" is not "no gain" |
| **E28**: which DIODE focal and depth kind were used; why 0.117 against 0.357 for Metric3D on ETH3D? | "The right DIODE focal is NOT SETTLED." "The gap 0.117 against 0.357 is LIKELY; the cause is the focal" (a ruling, section 3). | which focal most runs used | which focal is right; axis or ray |

## Words used
- **U / K**: camera unknown (the model guesses the focal length) / camera given. **Raw**: no rescaling with true depth. All numbers are raw unless "aligned" is written.
- **Size error**: |ln(median predicted / median true depth)|, in E76 |median of ln(predicted / true depth)|; 0.10 is about 10%. **Zoom error**: how far the depth of the same pixels moves, in ln, when the photo is cropped 1.5x; ideal 0. **Signed**: + = the crop is predicted farther than the whole photo.
- **Share followed**: how much of a 1.5x zoom the focal guess follows; right is 100%. **beta**: the same as a slope over four views (1x to 2x); right is 1.
- **Fix A(s)** stretches the guess away from a typical guess to undo the part s of the lag. **Fix B**: best line from guess to true focal. **Control**: an offset only, no verdict. Each is learned on the other data sets and tested on the one left out.
- **H**: change of the plain photo's size error, U (above +1% trips). **Z**: fall of the zoom error, U (below 0.02 trips). Both marks are the owner's. **SHOWN**: beyond sampling chance.
- **[a, b]**: 95% interval from redrawing whole scenes; 99% where stated. The signed zoom errors have a plain t interval over the scene means instead. Means weigh the five data sets equally. Input of E12: 191 photos, short side 384 px, 1,800 tokens (FoundationGeo 1,378 larger ones). No photo failed; the count of true-depth pixels is not stored.

## 1. E12: zoom
**Measured.** Means over NYU, KITTI, ETH3D, DIODE indoor and DIODE outdoor; K on DIODE uses 1321 px. Last three columns: without NYU and KITTI, whose crops had to be enlarged (`SPEC.md` asks there for beta and zoom error only, not for a fix).

| Model | size error, U | size error, K | beta | zoom error 1.5x, U | zoom error 1.5x, K | beta, only DIODE + ETH3D | zoom error, U, only DIODE + ETH3D | zoom error, K, only DIODE + ETH3D |
|---|---|---|---|---|---|---|---|---|
| MoGe-2 ViT-L | 0.126 [0.110, 0.143] | 0.093 [0.067, 0.118] | 0.794 [0.740, 0.847] | 0.103 [0.083, 0.124] | 0.064 [0.054, 0.073] | 0.746 [0.657, 0.836] | 0.114 [0.079, 0.149] | 0.086 [0.070, 0.102] |
| MoGe-2 ViT-B | 0.137 [0.107, 0.166] | 0.111 [0.062, 0.161] | 0.750 [0.706, 0.794] | 0.124 [0.101, 0.148] | 0.071 [0.056, 0.086] | 0.678 [0.605, 0.751] | 0.134 [0.093, 0.175] | 0.088 [0.062, 0.114] |
| MetricAnything | 0.120 [0.088, 0.152] | 0.115 [0.086, 0.145] | 0.842 [0.788, 0.896] | 0.105 [0.089, 0.121] | 0.075 [0.065, 0.084] | 0.740 [0.649, 0.831] | 0.117 [0.089, 0.145] | 0.085 [0.070, 0.100] |
| FoundationGeo | 0.136 [0.106, 0.167] | 0.094 [0.077, 0.110] | 0.673 [0.649, 0.697] | 0.150 [0.136, 0.164] | 0.085 [0.074, 0.096] | 0.586 [0.547, 0.625] | 0.169 [0.146, 0.192] | 0.111 [0.094, 0.129] |

**Calculated, not run.** MoGe-2 ViT-L, our base, which alone decides; raw, U. D = extra size error above the allowed 1%, in 0.001 ln units (interval above 0 = harm); AbsRel = estimated change (the estimate was usable for NYU and KITTI only).

| Fix | H NYU | H KITTI | H ETH3D | H DIODE indoor | H DIODE outdoor | Z [95%] | D KITTI [99%]; AbsRel | D ETH3D [99%] | mark |
|---|---|---|---|---|---|---|---|---|---|
| A(0.25) | -1.0% | +4.0% | +5.5% | -5.8% | -4.9% | -0.0025 [-0.0049, -0.0001] | +3.1 [+0.6, +5.5]; +2.8% | +5.4 [-12.3, +23.0] | TRIPPED, SHOWN |
| A(0.5) | -1.4% | +8.1% | +12.6% | -10.9% | -8.5% | -0.0069 [-0.0114, -0.0024] | +7.1 [+2.2, +12.0]; +5.6% | +13.8 [-19.5, +47.1] | TRIPPED, SHOWN |
| A(0.75) | +0.8% | +12.2% | +21.4% | -16.1% | -11.2% | -0.0128 [-0.0198, -0.0059] | +11.2 [+3.8, +18.5]; +8.5% | +24.4 [-22.7, +71.4] | TRIPPED, SHOWN |
| A(1) | +4.2% | +16.2% | +31.4% | -20.7% | -13.0% | -0.0199 [-0.0290, -0.0107] | +15.2 [+5.4, +25.1]; +11.4% | +36.2 [-24.3, +96.8] | TRIPPED, SHOWN |
| B, DIODE 1321 | +59.0% | -36.7% | +9.3% | -16.6% | -12.9% | -0.0060 [-0.0106, -0.0015] | -37.8 [-65.3, -10.3]; -26.5% | +9.9 [-74.1, +93.8] | TRIPPED, SHOWN |
| B, DIODE 886.81 | -9.0% | -40.0% | +30.5% | -16.6% | -12.9% | -0.0155 [-0.0262, -0.0047] | -41.1 [-67.8, -14.4]; -29.1% | +35.2 [-93.6, +164.0] | second run of B |
| control, DIODE 1321 | +77.2% | -39.1% | +9.7% | -20.2% | -14.6% | +0.0053 [+0.0022, +0.0085] | -40.2 [-67.5, -12.9]; -28.2% | +10.3 [-74.7, +95.3] | no verdict |
| control, DIODE 886.81 | -7.2% | +17.2% | +1.6% | -20.2% | -14.6% | -0.0002 [-0.0022, +0.0018] | +16.3 [-20.8, +53.3]; +12.1% | +0.7 [-11.2, +12.6] | no verdict |

- **Who carries the harm.** Fixes A: ETH3D, KITTI and, at full strength, NYU. It is SHOWN **only in KITTI**; ETH3D's interval holds 0. Fix B: NYU and ETH3D with DIODE at 1321, ETH3D alone at 886.81; SHOWN in none. DIODE gets better, but it has 3 scenes per half and its truth is in doubt (section 3). Harm sits in single data sets: the point value of the mean D over all five is below 0 for every fix (the upper ends of the intervals reach +0.012).
- **The firm part is Z.** The mark wants +0.02; all five fixes, and B under both focals, make the zoom error *larger*. This alone makes all five SHOWN. One weak spot: NYU's part is mostly read off outside the two stored points (all 40 crops for A(1) and for B at 1321). The verdict does not hang on it: the other four sets alone also stay below 0.02 (see "NYU carries most of the loss").
- **A trip alone would mean little.** On made-up data where such a fix is right by construction, the marks stop all five in 100.0% and 90.5% of the sets (two made-up worlds, in which the guess follows 82% and 70% of a zoom; second program 98.5% and 90.0%). But all five TRIPPED, SHOWN came in only 3.5% and 0.5% (second program 2.0% and 0%). So this failure is stronger than a mere trip. In the made-up world all data sets follow a zoom alike; the real ones do not.
- **The trip of A(0.25) is no evidence.** Even if it worked it could give only about 0.25 x 0.17 x 0.405 = 0.017, less than 0.02. The mark is strict for the others too: the true focal itself takes off only 0.040 (0.103 to 0.064).
- **Limits of the calculation.** Each fix is read off a straight line through two stored points (U and K). In made-up rooms, solved again for real, Z was right to about 0.001, but H was off by up to 4.0 points for a fix and 9.4 for the control (`MADE_UP_TESTS.md`, section 4). So the KITTI harm of A(0.25), +4.0%, could vanish.
- **Where the line is weakest**, outside the stretch between the two points, lie this many photos (whole photo / 1.5x crop; NYU, KITTI, ETH3D, DIODE indoor, outdoor): A(0.25) 14/32, 25/5, 24/31, 1/0, 7/8; A(0.5) 19/37, 25/6, 28/31, 2/0, 12/11; A(0.75) 21/38, 26/6, 28/31, 5/3, 18/17; A(1) 25/40, 28/7, 30/31, 9/6, 20/21; B, DIODE 1321 38/40, 35/11, 27/21, 2/0, 9/3; B, DIODE 886.81 34/36, 36/10, 31/20, 2/0, 9/3. A photo without a usable slope of its own got a borrowed one: at most 4 photos per data set and model.

### Why the fixes fail
Measured from the stored records (first three columns) and calculated (Z per data set, + = better). MoGe-2 ViT-L, then the others:

| Data set (scenes) | share followed | signed zoom error, U | signed zoom error, K | A(1): Z | B, DIODE 1321: Z |
|---|---|---|---|---|---|
| NYU (40) | 112% [108, 115] | +0.048 [+0.029, +0.066] | +0.012 [-0.000, +0.025] | -0.137 [-0.172, -0.102] | -0.051 [-0.080, -0.023] |
| KITTI (28) | 67% [63, 71] | -0.119 [-0.136, -0.102] | -0.004 [-0.016, +0.009] | +0.025 [+0.015, +0.035] | +0.030 [+0.021, +0.039] |
| ETH3D (10) | 85% [79, 90] | -0.036 [-0.097, +0.025] | +0.023 [-0.043, +0.088] | +0.000 [-0.029, +0.030] | +0.007 [-0.006, +0.020] |
| DIODE indoor (3) | 62% [24, 99] | -0.141 [-0.251, -0.031] | +0.019 [-0.041, +0.080] | +0.031 [+0.023, +0.038] | -0.012 [-0.024, +0.000] |
| DIODE outdoor (3) | 89% [78, 100] | -0.012 [-0.027, +0.002] | +0.043 [+0.008, +0.077] | -0.018 [-0.028, -0.008] | -0.004 [-0.014, +0.006] |

| Model, quantity | NYU | KITTI | ETH3D | DIODE indoor | DIODE outdoor |
|---|---|---|---|---|---|
| MoGe-2 ViT-B, share | 115% [110, 120] | 68% [64, 72] | 83% [75, 92] | 56% [24, 88] | 83% [67, 99] |
| MoGe-2 ViT-B, signed, U | +0.070 [+0.043, +0.097] | -0.129 [-0.146, -0.111] | -0.068 [-0.124, -0.013] | -0.174 [-0.305, -0.043] | -0.063 [-0.131, +0.005] |
| MetricAnything, share | 114% [110, 118] | 89% [85, 93] | 87% [81, 93] | 55% [17, 94] | 99% [78, 120] |
| MetricAnything, signed, U | +0.113 [+0.093, +0.132] | -0.058 [-0.074, -0.041] | +0.005 [-0.053, +0.064] | -0.149 [-0.272, -0.026] | -0.002 [-0.018, +0.013] |
| FoundationGeo, share | 117% [114, 121] | 52% [49, 54] | 78% [67, 88] | 62% [41, 82] | 52% [41, 64] |
| FoundationGeo, signed, U | +0.077 [+0.055, +0.100] | -0.156 [-0.169, -0.144] | -0.113 [-0.173, -0.053] | -0.143 [-0.162, -0.125] | -0.141 [-0.181, -0.100] |

- **What the numbers say.** In NYU the guess follows a zoom by *more* than 100% in all four models, and the crop is predicted too far. In KITTI (52 to 89%) and DIODE indoor (55 to 62%) it lags, and the crop is predicted too near. ETH3D lags too (78 to 87%), less than KITTI in three of the four models; DIODE outdoor goes from 52 to 99% by model.
- **What a stretch does with this** (ViT-L, A(1)). It helps KITTI and DIODE indoor, which lag most, does nothing for ETH3D and spoils NYU and DIODE outdoor. **NYU is hit hardest mainly because its guess already follows more than 100%**: even the small stretch of A(0.25), factor 1.09, costs it 0.030, while the other four sets change by -0.000 to +0.009. Its large factor at full strength (1.37; KITTI gets 1.15), learned only from sets that lag, adds to this.
- **The share alone does not explain ETH3D and DIODE outdoor.** They lag (85% and 89%) and still gain nothing. Measured: there even the true focal does not make the zoom error smaller (U to K: ETH3D 0.091 [0.054, 0.129] to 0.089 [0.043, 0.135]; DIODE outdoor 0.082 [0.066, 0.098] to 0.085 [0.070, 0.100]), so most of it is not due to the lag. This is ViT-L only: in ViT-B and FoundationGeo the true focal does lower it in both sets. A guess, not tested: with the right focal their crops come out too far, and the lag cancels part of that.
- **The plain photo shows the same conflict.** The control, here a mere longer focal, cuts KITTI's size error by 39% and raises NYU's by 77% (DIODE at 1321).
- **NYU carries most of the loss in Z.** For ViT-L the other four sets average +0.004 to +0.010 (A) and +0.005 (B, 1321), but -0.017 (B, 886.81): all still under 0.02, also at the upper ends of their 95% intervals (at most +0.0175). This is plain arithmetic on per-set values, no test and no mark, and NYU still took part in the learning. For FoundationGeo that average is above 0.02 from A(0.5) on, with ETH3D 21 to 56% worse.
- **This fits the numbers; the cause is not proven.** Not excluded: (a) **Blur.** At 1.5x NYU crops were enlarged 1.24 times and KITTI crops 1.54 times (measured), and the only set above 100% is one of them. **For depth, blur is an unlikely main cause.** The same E020 records hold a test: the whole photo was blurred by the same factor, without a crop (80 photos of NYU and KITTI, raw, no interval). ViT-L's depth moved by .009 on average (U) and .004 (K); signed, U, -.005 in NYU and +.002 in KITTI, against zoom errors of +.048 and -.119. The other three models moved by at most .018 (signed, U). **For the share followed, blur stays open:** that test did not store the focal guess. It cannot be all there either: DIODE and ETH3D, never enlarged, lag too (ViT-L beta 0.746 [0.657, 0.836]; zoom error, U, 0.114 [0.079, 0.149]). How a fix would do without NYU and KITTI was not asked and is not known. (b) **Few scenes.** DIODE has 3 per half; its indoor share could be 24 to 99%. Among the sets without enlarging, ViT-L's intervals overlap.

### The other three models (no votes)
They saw the same photos and are relatives of the base or use its kind of solver. Calculated, raw, U. **Every fix: TRIPPED, SHOWN.**

| Model | A(0.25) | A(0.5) | A(0.75) | A(1) | B, DIODE 1321 |
|---|---|---|---|---|---|
| MoGe-2 ViT-B | Z -0.0011 [-0.0035, +0.0013]; worst H KITTI +6.1%, harm SHOWN in KITTI | Z -0.0053 [-0.0101, -0.0005]; worst H KITTI +12.2%, harm SHOWN in KITTI | Z -0.0118 [-0.0199, -0.0038]; worst H KITTI +18.3%, harm SHOWN in KITTI | Z -0.0198 [-0.0317, -0.0078]; worst H KITTI +24.4%, harm SHOWN in KITTI | Z -0.0094 [-0.0158, -0.0030]; worst H NYU +49.7% |
| MetricAnything | Z -0.0039 [-0.0052, -0.0026]; worst H ETH3D +3.2% | Z -0.0080 [-0.0107, -0.0052]; worst H ETH3D +6.4% | Z -0.0123 [-0.0166, -0.0080]; worst H ETH3D +9.7% | Z -0.0169 [-0.0231, -0.0107]; worst H ETH3D +13.7% | Z -0.0131 [-0.0198, -0.0063]; worst H DIODE indoor +24.1%, harm SHOWN in DIODE indoor |
| FoundationGeo | Z -0.0034 [-0.0065, -0.0002]; worst H ETH3D +7.9% | Z -0.0088 [-0.0144, -0.0033]; worst H ETH3D +20.5% | Z -0.0163 [-0.0241, -0.0085]; worst H ETH3D +37.8% | Z -0.0254 [-0.0355, -0.0152]; worst H ETH3D +55.9% | Z -0.0286 [-0.0346, -0.0225]; worst H KITTI +73.6%, harm SHOWN in KITTI |

With DIODE at 886.81, B's Z is also SHOWN below 0.02 in all three, and FoundationGeo's harm in KITTI is no longer SHOWN. MetricAnything's harm under B is SHOWN only on DIODE, so it hangs on axis or ray (section 3).

### N3: is the guess a Bayes guess?
Measured on the plain photos, U; four cameras weigh the same. A Bayes guess pulled towards exactly this mix of cameras has beta1 = beta2 = beta3, so T = beta2 - beta3 = 0 and B = 0. DISAGREE: the interval of T lies wholly outside +-0.05, or that of B wholly above 0.05.

| Model | 1321: beta1 / 2 / 3 | 1321: T [95%] | 1321: B [95%] | 1321: prior that fits (tau, mu) | 886.81: beta1 / 2 / 3 | 886.81: T [95%] | 886.81: B [95%] | at 1321 / at 886.81 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| MoGe-2 ViT-L | 0.859 / 0.777 / 0.836 | -0.059 [-0.125, +0.007] | 0.037 [0.011, 0.063] | 0.23, -0.09 (83 degrees) | 0.170 / 2.590 / 1.413 | +1.177 [+0.812, +1.542] | 0.066 [0.003, 0.129] | NO DISAGREEMENT SHOWN / DISAGREE | UNCLEAR |
| MoGe-2 ViT-B | 0.820 / 0.824 / 0.852 | -0.028 [-0.097, +0.042] | 0.060 [0.022, 0.097] | 0.27, -0.24 (91 degrees) | 0.116 / 2.746 / 1.444 | +1.302 [+0.800, +1.805] | 0.025 [-0.021, 0.072] | NO DISAGREEMENT SHOWN / DISAGREE | UNCLEAR |
| MetricAnything | 0.851 / 0.764 / 0.814 | -0.050 [-0.087, -0.013] | 0.013 [0.003, 0.022] | 0.25, +0.44 (54 degrees) | -0.279 / 2.546 / 1.463 | +1.084 [+0.917, +1.250] | 0.659 [0.535, 0.783] | NO DISAGREEMENT SHOWN / DISAGREE | UNCLEAR |
| FoundationGeo | 0.787 / 0.577 / 0.682 | -0.105 [-0.152, -0.058] | 0.000 [-0.002, 0.003] | 0.22, +0.24 (64 degrees) | 0.243 / 1.923 / 1.246 | +0.677 [+0.421, +0.933] | 0.327 [0.196, 0.457] | DISAGREE / DISAGREE | DISAGREE |

- **Base model: UNCLEAR, so N3 decides nothing.** The two DIODE focals give different answers, and nobody knows which is right. This was the expected end even if the pull were exactly true (96 of 100 made-up sets). The same holds for ViT-B and MetricAnything.
- **FoundationGeo: DISAGREE under both focals.** "On these four cameras the three estimates disagree by more than their joint sampling error; FoundationGeo's guess is not Bayes shrinkage towards this mix of cameras." This closes "its prior is this mix of cameras" and the use of beta1 and beta2 as a Bayes weight. That is narrower than the owner's sentence (the "Bayes shrinkage" explanation is wrong): with DIODE at 1321 another prior still fits exactly; at 886.81 none with fixed noise does.
- **NYU, all four models:** beta is above 1 (ViT-L 1.074, 99% interval [1.041, 1.107]). A pull with the same noise at every zoom cannot do this; one whose noise changes with the zoom could, and blur is a second possible cause. This closes only one fixed beta as a Bayes weight in NYU. N3 never changes the marks above.
- **Described only, no vote.** (a) beta3, across cameras (DIODE at 1321), beside the zoom beta: ViT-L 0.836 / 0.816 [0.782, 0.851], ViT-B 0.852 / 0.780 [0.746, 0.814], MetricAnything 0.814 / 0.878 [0.843, 0.914], FoundationGeo 0.682 / 0.712 [0.689, 0.736]. A Bayes guess with fixed noise would have the two equal, whatever its (Gaussian) prior. (b) Without DIODE, T is +0.171 [-0.057, +0.400], +0.231 [+0.128, +0.334], +0.402 [+0.236, +0.568] and +0.293 [+0.077, +0.509] in the same order. This says little: leaving DIODE out made 95 of 100 made-up sets DISAGREE although the pull was exactly true.

## 2. E76: the retrained model R158
R158 is MoGe-2 ViT-L retrained on 158 scene groups. Measured: size error, raw, **U**, in ln, short side 384 px, 1,728 tokens unless stated. **+ = R158 better, except in the last column and for raw AbsRel, where minus is better.** G = O + P. O is what R158's own mean move, taken from the *other* scenes, reproduces. P* gives both models their best constant with the help of true depth (a diagnosis). The last column is **aligned**: shape, not size. Under 3 scenes: no interval.

| Set | scenes / photos | G, whole gain | O, offset part | P, per-image part | O - P | P* (true depth used) | upper limit (fitted on the test photos) | aligned AbsRel, change |
|---|---|---|---|---|---|---|---|---|
| **Booster, both roles: decides** | 24 / 24 | +0.0174 [-0.0004, +0.0353] | +0.0162 [+0.0005, +0.0319] | +0.0012 [-0.0125, +0.0149] | +0.0150 [-0.0084, +0.0384] | -0.0055 [-0.0410, +0.0300] | +0.0406 [-0.0045, +0.0857] | -0.0007 [-0.0028, +0.0013] |
| Booster, role confirm | 10 / 10 | +0.0346 [+0.0034, +0.0658] | +0.0427 [+0.0178, +0.0676] | -0.0081 [-0.0298, +0.0136] | +0.0508 [+0.0161, +0.0855] | +0.0139 [-0.0479, +0.0757] | +0.0566 [+0.0015, +0.1117] | -0.0014 [-0.0053, +0.0026] |
| Booster, role final | 14 / 14 | +0.0052 [-0.0166, +0.0270] | +0.0045 [-0.0075, +0.0165] | +0.0007 [-0.0214, +0.0228] | +0.0038 [-0.0244, +0.0319] | -0.0261 [-0.0723, +0.0202] | +0.0292 [-0.0486, +0.1069] | -0.0003 [-0.0030, +0.0023] |
| Booster, 3,600 tokens | 24 / 24 | +0.0064 [-0.0133, +0.0261] | +0.0139 [-0.0002, +0.0279] | -0.0074 [-0.0209, +0.0060] | +0.0213 [+0.0021, +0.0405] | +0.0110 [-0.0303, +0.0524] | +0.0335 [-0.0143, +0.0813] | -0.0007 [-0.0028, +0.0014] |
| SPECTRA | 2 / 17 | +0.0214 | +0.0213 | +0.0001 | +0.0211 | -0.0005 | +0.1843 | -0.0084 |
| SPECTRA, 3,600 tokens | 2 / 17 | +0.0217 | +0.0203 | +0.0014 | +0.0189 | +0.0024 | +0.2197 | -0.0064 |
| TUM | 3 / 9 | +0.0478 [+0.0005, +0.0951] | +0.0478 | +0.0000 | +0.0478 | -0.0038 | +0.1112 [+0.0801, +0.1424] | -0.0067 [-0.0230, +0.0096] |
| DSEC | 3 / 9 | -0.0008 [-0.0647, +0.0631] | +0.0013 | -0.0020 | +0.0033 | -0.0026 | +0.0112 [-0.0317, +0.0540] | +0.0011 [-0.0036, +0.0059] |

- **Verdict: NO GAIN SHOWN, UNCLEAR.** A near miss: G = +0.0174 [-0.0004, +0.0353]. The plain percentile interval [+0.0014, +0.0346] lies above 0, but `SPEC.md` fixed beforehand that it decides nothing. This is not a negative result: in made-up sets with a real gain in 10 of 24 scenes the same verdict came in 26 to 33 of 100 (every error halved: 0; one constant: 2 to 3). The other verdicts there, first / second program: every error halved UNCLEAR 75 / 79, BOTH 24 / 21, MOSTLY PER IMAGE 1 / 0; one constant MOSTLY ONE OFFSET 97 / 95, UNCLEAR 1 / 2; 10 of 24 halved UNCLEAR 50 / 37, MOSTLY ONE OFFSET 24 / 30.
- **What may no longer be cited:** R158 as proof that broader training teaches size photo by photo, or as proof against it. Nor role confirm alone (raw AbsRel, U, 0.1299 to 0.1011): role final shows no gain (raw AbsRel +0.0007 [-0.0191, +0.0204]; minus would be better), so quoting confirm would pick the winner.
- **Described only**, also where an interval lies above 0: the roles apart, 3,600 tokens, SPECTRA, TUM, DSEC, and camera known (K): Booster G +0.0176 [+0.0049, +0.0304], O - P +0.0210 [+0.0080, +0.0340], P* -0.0064 [-0.0215, +0.0087]; SPECTRA G -0.0074. One common offset for both families in place of one each (second program's print): Booster O +0.0150, P +0.0025; SPECTRA O +0.0234, P -0.0020.
- Coverage: Booster and TUM 100%; lowest shared coverage 99.1% (SPECTRA) and 97.7% (DSEC). Left out: SPECTRA photo 2024-11-29-11-13-51_1732875313566951675, no measured depth.

## 3. E28: tracing only
Source: `E28_trace.md` **as corrected by its parts "Check" and "Corrections"**. No depth map was opened.
- "The run used fx = 886.81": **SETTLED** for the old archive's K scores of Metric3D and DA3 (DA3 takes 906.9, the mean of fx and fy; checked indoors only). For MoGe-2 it is SETTLED that a short focal ran, because the depth moves the way only a short focal can move it; the exact value comes from the code. **LIKELY** for UniDepthV2, MoGe-3 and the V2 to V5 training. "The run used fx = 1321.38": **SETTLED** for the Mac photo set, so for E12 above, and for the later Block B panel; **LIKELY** for the public DIMED benchmark.
- "The right DIODE focal is **NOT SETTLED**." The official file says 886.81; the one public check of the depth maps points to about 1321 (quoted). "The run took the stored DIODE depth as distance along the axis: **LIKELY**." What the files really hold is NOT SETTLED, and the archive and the Mac set used two different depth files.
- "The gap 0.117 against 0.357 is **LIKELY**; the cause is the focal." (Metric3D, ETH3D, K, raw AbsRel, no interval stored.) Its released loader puts in a fixed 2,000 px (quoted) where the true value is 3,405 to 3,430 px (calculated). Our 0.117 stands.
- **This LIKELY is a ruling of the lead (D108), milder than the letter of `SPEC.md` 4.3.** The paper names no cause and says it used the official focal. By the letter that is "The gap 0.117 against 0.357 is NOT SETTLED, no cause was found, and Metric3D's ETH3D numbers stay out of every ranking." D108 does not say whether the ranking rule applies. **Open, for the lead.** This page ranks nothing with these numbers.
- "Every number marked F, D or C is conditional; the test that would settle it needs DIODE validation data (2.77 GB) and the owner's yes." The checker adds: flat walls in the 80 DIODE depth maps already stored could test part of it without a download; that goes beyond Stage A and is the owner's to allow (D109).
- **Conditional on this page:** size errors and H on DIODE, all K values on DIODE, every five-set mean that holds them, Fix B and N3. Not conditional: the shares, the zoom error under U, and Z of the fixes A.
- **The list of older numbers that hang on this is written:** `E28_DEPENDENT.csv`, 165 rows; it replaces a first one that missed the paper draft. A reviewer drew 20 rows: 4 had a faulty cell, and one row was missing. A search for the same kinds of fault then gave 21 rows with a repaired label (four of them the reviewer's); no quoted number that was checked was wrong. By `SPEC.md` 4.4 ("more than one wrong or missing row: the list is redone") the lead has to rule whether the repair is enough.
- **What the paper draft loses if DIODE is left out** (calculated from published per-photo errors, exposed, raw size error, six sets): the average of five models over MoGe-2 with the **true camera**, 10.0% [.8, 17.4], becomes 5.9% [-5.8, 14.7], so that gain is no longer shown. With the camera **unknown**, five of 18 runs clearly better than MoGe-2 become three, with UniK3D right on the border (11.5%, low end -.3 to +.1 by the random draws). "None of the 18 with the true camera" stays. More in `E28_trace.md`, "Corrections".

## 4. Agreement of the two programs
- Two programs were written apart from the same rules (`research_autonomy/code/x12/`). My recount from the two json files: 1,973 shared point values equal to about 1e-12, 1,700 interval ends within 2.2% of the interval's width (5% allowed), all 159 verdict entries equal, 23 sentences equal but for the last printed digit of an interval end in two. No verdict hung on the 5% rule. The values known before (`SPEC.md`, section 5) came out again.
- **Printed by one program only**, so not checked twice: intervals of the AbsRel estimate, raw AbsRel of E76, reasons for borrowed slopes, the 1.5x share without NYU and KITTI (first program); constants of Fix B, 99% intervals of the 1.5x share, the common offset and further mixes of role, tokens and camera in E76 (second). None decides a verdict. Agreement does not rule out a misreading shared by both, or an error in the stored records.

## 5. Deviations and slips
1. **Not blind.** The writers of the two programs had seen single real values before the run (told to me by the lead; no file here says which). `SPEC.md`, section 5, lists more that was known. The marks were frozen before the programs were written.
2. Before the run the programs differed in 18 points and shared 4 flaws, one a crash; all were settled from `SPEC.md` on made-up data. One wording goes beyond it ("is not confirmed by the AbsRel estimate"); the real run never used it. Some test commands took 2 to 6 minutes, over the limit of one.
3. Names differ from rule 10: `stage_a_a`, `stage_a_b` in place of `e12`, `e76`; the programs lie in `code/x12/`.
4. **Added after the run, not in `SPEC.md`:** the signed zoom error, the enlarging factors, the averages without NYU. They come from my own small script. The reviewer's separate code gives the same values, and so does a third script written for this repair. The blur numbers and the true-focal comparison for ETH3D and DIODE outdoor came in with the repair; they are stored values, no new test. The shares are in both json files; the first version of this page printed my own intervals for them, two ends off by 1, and now has the stored ones. The lead's separate check of ViT-L's shares (NYU 112, KITTI 66, ETH3D 84, DIODE 62 and 89%) weighs photos, not scenes, equally. These numbers explain; they decide nothing.
5. E28: its two csv files were not written in the first round; stored E020 values were averaged although no score was to be computed; one search printed at least three single ETH3D lines from files that also hold reserved scenes (one from scene terrains, two unnamed); the checker opened one file of the main test's folder and printed two ETH3D cameras. None of this is used.
6. The interval rule was tested on normal data. On strongly skewed made-up values the 95% interval covered 91.6% (quoted from the review).

## 6. What this means for the ideas in the owner's file
| State | Ideas |
|---|---|
| **Closed for MoGe-2 ViT-L** (exposed records, calculated) | the five slope fixes of E12; E45, focal de-shrinkage (already eliminated in the file); E18, the crop test that needed a living zoom fix |
| **Closed, narrowly** | "FoundationGeo's prior is this mix of cameras"; beta1 and beta2 as its Bayes weight; one fixed beta as a Bayes weight in NYU (all four models) |
| **Stopped, not refuted** | the rank-1 edit of the size head: not tested here, it has lost its gate and stays unopened |
| **Undecided** | N3 for our base (waits for the DIODE focal); E76 (cannot be settled from these records); in E28 the right DIODE focal and depth kind, and whether Metric3D's ETH3D numbers may be ranked |
| **Settled or adopted** | E13: the +0.405 at 1.5x (K) is DA3's, by construction; E59: the reporting rule, used here |
| **Untouched by Stage A** | E01, E02, E29, E53, E61, E67. A gain "with the true camera" that includes DIODE, as quoted for E01, is conditional (section 3). Literature: `LITERATURE.md` |

Nothing passed, so Stage A opens no run.

## Correction (2026-12-23, after `FULL_FILE_CHECK.md` and `E28_second_draw.md`)
Added at the end; nothing above was changed. **No verdict and no number changes.** "l." = line of the owner's ideas file. Read these points in place of the text above.
1. **Section 3, "needs DIODE validation data (2.77 GB)": wrong for the focal.** The sentence was fixed in `SPEC.md` 4.4 and stands in `E28_trace.md` too. The focal can be tested on photos alone, without true depth (l.1764, 2598): two photos from one spot turned by 20 degrees shift by 481 px at 1321 and by 323 px at 887 (calculated, 1,024 px wide). Small copies of 80 DIODE photos lie on this disk; another session reports 675 such pairs on the cluster (not checked). Axis or ray is not settled by this.
2. **Section 3, "points to about 1321": a condition is missing.** It holds only if the files store distance along the axis. If they store ray length and the true focal is about 887, the same fit gives a focal 1.22 to 1.58 times too long (l.1447, 1529, derived there); the ratio seen is 1.49. NOT SETTLED stays.
3. **"In short" and section 6: E18 is not closed.** It lost its gate and was not run; its question (lost context or lost resolution) is unanswered. The same holds for the focal gain of the canonical warp (l.449). The rank-1 edit was already eliminated in the file, as E20 (l.2666).
4. **E45: the firmest reason was missing.** The file's own mark kills it if beta differs between sets by more than +-0.1 (l.299). The measured shares of 62 to 112% break that without any straight-line calculation. The file wrote E45 for a *known* crop factor; that form was not tested.
5. **Error on the crop itself, not printed above** (stored E020 values as quoted in l.863 to 864; ViT-L, 1.5x, raw, photos equal, on the crop's pixels): size error of the whole photo's prediction to that of the crop's, U .127 to .196, K .095 to .119.
6. **Section 3, open points, now ruled (D113).** Metric3D's ETH3D numbers stay out of every ranking. `E28_DEPENDENT.csv` did **not** pass its second draw: 5 of 20 rows wrong and at least 3 missing. It is to be made again.
7. Smaller points of wording: `FULL_FILE_CHECK.md`, part 1.
