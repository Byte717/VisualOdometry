# K24: the designer's draft, kept as written (2026-12-23 14:55 EST)

> **Not in force.** The owner decided at 15:00 EST (D83): the arms (sections 3 to 11) are **not trained**. Only section 2, part 0, goes on, after its own ruling, review and commit. The rest is kept as a record.

# K24, amendment 1: do more places help, at the same number of photos?

**Status:** draft, written 2026-12-23 before any K24 training run, prediction or error. It overrules `context/driver/X3_ideas.md`, section "K24", wherever the two differ. The marks stay: PASS 6%, KILL under 2%.

**Purpose.** K24 is an **explanation** of why C1 stopped improving. It is not a gate that a new method can pass through by itself. Reason: the open sets we have hold far too few new places (section 7).

## 1. Words
- *Place* = C1's site: a home, a drive, a room, a landmark, a YouTube video, a generated world.
- *Group* = places that may show the same thing. They always stay on the same side. Hypersim: scene volume (48). Argoverse 2: drives with frames within 30 m of each other (209). Other families: the place itself.
- e = ln(predicted depth / truth), median per photo. New e = stored e + ln S of the run - ln S of frozen MoGe-2, both at 1,200 tokens.
- *Five families* = ARKitScenes, Argoverse 2, Hypersim, MetricScenes, PanoInfinigen.

## 2. Part 0: photo or place? (CPU, 0 GPU hours, no mark)
K23 could not tell whether C1 learned its places or its photos. Its stored predictions can partly answer this. MetricScenes videos have so many frames that each C1 run never drew about 2,700 of them.
- **Photos.** Training places of MetricScenes-video. For each run b0, b1, b2, replay the sampler. A photo is *never drawn* if neither its full view nor its crop was drawn in that run.
- **Main version.** Places with both drawn and never drawn photos: 91, 98 and 101 in the three runs.
- **Strict version.** Never drawn photos count only if their whole clip folder was never drawn: 22, 21 and 22 places, over 500 folders. Reason: neighbouring frames of one clip are nearly the same photo.
- **Number.** q = C1's mean |e| / MoGe-2's mean |e| on the same photos, places equal, averaged over runs. P = (ln q_new - ln q_drawn) / (ln q_stop - ln q_drawn). q_stop uses the 33 clean video places of the stop set. The interval comes from 10,000 redraws of places.
- **Reading.** P near 0: C1 is good on new photos of known places, so it learned the *places*. P near 1: it learned the *photos*. "Mostly places" only if the 95% interval lies below .5 in both versions. "Mostly photos" only if it lies above .5 in both. Anything else: not resolved.
- One family only. It decides nothing about sections 3 to 7.

## 3. Arms
The training places of each family are cut into two halves by group, balanced within photo/video and indoor/nature. Everything is done twice with the halves swapped (fold 1, fold 2). **No arm is ever scored on a place or group it trained on.**

Arms use only places with at least 4 usable full views. Four photos per place are chosen by hash.

| Arm | Places | Photos per place | Photos (fold 1 / 2) |
|---|---|---|---|
| **S**, few places | a quarter of L's places | 4 | 884 / 880 |
| **L**, many places | 4 times as many | 1 | 884 / 880 |
| **A**, many places, all photos | same places as L | 4 | 3,536 / 3,520 |

Nested: S's places lie inside L's, and A holds every photo of S and L.

| Family | Places in L (= photos in S and in L), fold 1 / 2 | Places in S | Draws per photo in S and L | Draws per photo in A |
|---|---|---|---:|---:|
| ARKitScenes | 188 / 184 | 47 / 46 | 71 to 73 | 18 |
| Argoverse 2 | 164 / 164 | 41 / 41 | 82 | 20 |
| Hypersim | 84 / 84 | 21 / 21 | 160 | 40 |
| MetricScenes (96 photo and 144 video places in L) | 240 / 240 | 60 / 60 | 56 | 14 |
| PanoInfinigen (188 indoor and 20 nature places in L) | 208 / 208 | 52 / 52 | 65 | 16 |
| **Sum** | **884 / 880** | **221 / 220** | | |

- **Why 4 against 1.** No other split gives 4 times the places at equal photos. ARKitScenes has 4 photos per place, Hypersim 5, Argoverse 2 has 6, PanoInfinigen 1 to 5.
- **Why arm A.** Without it a KILL could not be read, because both S and L repeat each photo far more often than C1 did (9 to 27 times). A repeats photos about as often as C1. L against S gives the effect of places. A against L gives the effect of more photos of the same places. A against S is the test as first written (12.5% against 50% of the places).
- **CARLA and TartanAir are in no arm.** With 6 and 46 training places they cannot form such arms. They become a free look at families the arms never saw (section 6).

## 4. Training
- C1's setting (b): `lr=4.5e-6 new=0 steps=700 warm=95 hold=230 tail=30 every=100`. 96 photos per step, 1,200 tokens, C1's loss and colour changes, 80% full views and 20% crops, frozen scale head.
- The five families are drawn equally. MetricScenes photo : video = 2 : 1, as in C1.
- Fold 1 uses seed 0, fold 2 seed 1. That is two runs per arm, six in all.
- **Step used:** the lowest five-family mean |e| on the 147 clean stop places, checked every 100 steps, separately for each run. `best.pt` and `last.pt` are kept.
- Stop errors go to a file that nobody reads before all six runs have ended.

## 5. Scored places
The half of the training places that the arm did not see. Every full view counts, except ARKitScenes views that show the scanning team's posters (234 views).

| | Places | Groups | Photos |
|---|---:|---:|---:|
| Fold 1 | 1,102 | 981 | 6,502 |
| Fold 2 | 1,125 | 996 | 6,573 |
| **Both** | **2,227** | | **13,075** |

Per family (both folds): ARKitScenes 380, Argoverse 2 332, Hypersim 175, MetricScenes 648, PanoInfinigen 692.

**Fingerprints of the lists** (sha256, first 16; `results/x3/K24/design/lists.json` on the cluster, md5 49e77e7f2913a1f819a1199a37db40fe):

| | S | L | A | Scored |
|---|---|---|---|---|
| Fold 1 | 1d0912eec43c6ba4 | e39d1fd72b8edc09 | 9d457538ed0dc33d | 9972c283ee597ee9 |
| Fold 2 | 21c551ae5fc94ebe | a2aabc3cb8af3b9b | 706ea222d7fe6ce5 | be3bcf03837fcd4a |

## 6. Measure
- E(arm) = mean |e|: photos equal in a place, places equal in a family, families equal. Each place is scored by the one run of that arm that did not train on its half.
- **G = 1 - E(L) / E(S).** This alone carries the marks.
- Interval: 95%, 10,000 redraws of groups within family and fold, the same redraw for all arms.

**Printed beside it, decides nothing:**
- G in each family; geometric mean of the family ratios; all places equal with families pooled; G without MetricScenes.
- The same numbers at the last step, and on places with 4 or more photos only.
- A against L, and A against S.
- The 147 clean stop places. The step was chosen on them, so they flatter every arm.
- For L: seen photos, unseen photos of its own training places, unseen places. This is Part 0's question in all five families.
- TartanAir (49 places) and CARLA (7 towns), which no arm trained on: each arm against MoGe-2, and L against S.
- S0 (all places, 700 steps, already trained) against A, on the stop places only.

## 7. Marks and what they open

| Verdict | Rule |
|---|---|
| **PASS** | G at least 6%, **and** its interval above 0, **and** G at least 3% in each fold |
| **KILL** | G under 2% |
| **Between** | anything else: "not shown". No third fold, no extra seed |

**PASS**
- We may write: "On new places of the same kinds, four times as many places at the same number of photos lowers the error by G." Nothing about new kinds of scenes or benchmarks.
- It does **not** start X3.1's prototype. That also needs enough *new, open, measured, eye-level* places, counted before any training. The number comes from G by this rule: d = 2 ln(.95) / ln(1 - G), N = 2,295 x (2^d - 1). It is what a 5% gain needs, X3.1's own limit, if the gain carried over fully to other data. C1's corrections did not (slope .48 at home, .11 on the benchmarks), so N is a lower limit.

| G | 6% | 8% | 10% | 12% | 15% | 20% |
|---|---:|---:|---:|---:|---:|---:|
| New places needed, N | 4,950 | 3,090 | 2,210 | 1,710 | 1,260 | 860 |

- Rendered rooms do not count towards N until a separate test shows that they act like real places.
- X3.1's own second mark (at least 3% better than the same number of new photos from old places) stays.

**Between:** X3.1 stays parked. K11 is not touched.

**KILL**
- X3.1 is closed.
- K11 is still scored by its own marks. If it passes, its prototype may not start with the reason "more places". The lead must first write another one, for example "a new kind of scene".
- We may not write "places do not matter", only "not much, at this number of photos and on these families".

**How A changes the words, never the verdict**

| | A at least 6% better than L | A less than 2% better than L |
|---|---|---|
| **PASS** | Both places and photos were short | Places were short; more photos of the same place add little |
| **KILL** | Photos were short, not places. More frames from the sets in use would be the cheap cure. A new idea with its own test; nothing opens | Neither is the limit at this size. C1's plateau has another cause |

Between 2% and 6%, A's effect is called "not resolved".

**Two fixed sentences**
- If G without MetricScenes is under 2%, the result must say "carried by MetricScenes" next to the verdict.
- If PASS holds but TartanAir's interval for L against S includes 0, the result must say "shown at home only".

## 8. Guards
- Index lines of gate places are used only to rebuild the split, then dropped (275 places). The script stops if any gate place is in an arm or a scored list. Expected: 13,309 training and 1,129 stop views.
- It also stops if a group is on both sides, if S is not inside L or L not inside A, if S and L differ in photos in any family or part, or if a fingerprint differs.
- The sampler is replayed before training: draws per family must agree between the arms within 3%.
- Never opened: benchmarks, `data/reserved`, locked or fresh sets.
- Code is reviewed and committed before the first training run. All six runs end before the one scoring command. No extra run after a look.

## 9. Known before scoring
C1's and S0's errors on the stop places; K23's four results; MoGe-2's stored errors on the training places. No arm of K24 exists.

## 10. Limits
- Held-out places of the same families say nothing about new families.
- In three families the correction a photo needs changes inside a place almost as much as between places. The place's share of its variance is .09 (ARKitScenes), .16 (Hypersim), .21 (PanoInfinigen), .53 (Argoverse 2), .66 (MetricScenes). There, four photos of one place already act like 2.4 to 3.1 separate places, so L against S is a weak contrast.
- 85 of 453 video places hold several clips, perhaps of different streets. This also weakens the contrast.
- S and L see only about 880 photos. C1 had 13,309.
- PanoInfinigen's nature worlds are 39% of its scored places but 10% of its training places, because few have 4 usable views.
- The interval leaves out the luck of a single run and of which places S got (see power).

## 11. Cost
Six runs of 1.3 h (measured: S0 took 77 to 78 minutes) plus about 12 minutes of predictions each: **8.9 GPU hours**. About 7 GB on the node disk. Part 0: CPU only.

# Designer's notes: power

**How it was computed.** Made-up arms, real spreads. Each scored place gets C1's real errors from a randomly drawn K23 stop place. Added to that:
- place noise of k times the real difference between C1's seeds;
- a shift per family for the luck of which places an arm trains on, from MoGe-2's stored errors.

The middle case (k = 2) gives a run-to-run spread of 1.9%. The logs show 1.6% (three S0 seeds at step 700) and 2.0% (b0 to b2 at step 1,700). The wide case (k = 3) gives 2.6%. K24's arms see different photos, so I would plan with the wide case. 200 draws per line, 120 for the full PASS rule.

**Design as written (halves swapped, all three PASS conditions)**

| True gain | PASS, middle / wide | KILL, middle / wide |
|---:|---:|---:|
| 0% | 0 / 0% | 92 / 80% |
| 2% | 0 / 2% | 49 / 50% |
| 4% | 5 / 15% | 5 / 16% |
| 6% | 51 / 46% | 0 / 2% |
| 8% | 96 / 84% | 0 / 0% |
| 10% | 100 / 98% | 0 / 0% |

**The literal reading of the old text** (one half trained, the other half scored, two seeds) is worse. A true 8% passes in 90 / 75%, a true 4% in 12 / 20%, a useless change in 1 / 4%. Swapping scores twice as many places and gives two independent choices of S's places for the same GPU hours.

**The printed interval is too narrow.** Its half width is 1.3 to 1.9 points. The real spread of G (one sd) is 1.3 to 2.2 points, so an honest 95% range is about plus or minus 3 to 4 points.

**Side numbers** (sd of G at a true 8%, middle / wide):

| | sd in points |
|---|---:|
| Without MetricScenes | 1.4 / 2.3 |
| ARKitScenes | 1.6 / 2.3 |
| Argoverse 2 | 3.2 / 5.0 |
| Hypersim | 2.5 / 3.5 |
| MetricScenes | 2.3 / 3.5 |
| PanoInfinigen | 2.8 / 4.5 |

Single families can therefore only show gains of about 5 to 10%. MetricScenes and PanoInfinigen make up 65% of the summed error.

**Part 0.** Rough guess only, from the real spread between places (.70 of the mean) and no pairing: P is known to about .15 to .2 in the main version and .25 in the strict one. That separates "place" from "photo" only if the answer is clear.

**My forecast (judgement, not a calculation):** KILL 25%, between 35%, PASS 40%, G of 10% or more about 10%. Two facts speak for a small G:
- S0 had 59 to 70% of its home gain after 100 steps, when most photos had been drawn at most about twice.
- In three of the five families, photos of one place already differ almost as much as photos of different places.

# Designer's notes: gpu_hours

8.9

# Designer's notes: easier_or_harder

The 6% and 2% numbers are unchanged. Every change against the old text:

| Change | Effect on PASS |
|---|---|
| Same number of photos in both arms (before: 4 times the places *and* 4 times the photos) | **Harder.** The larger arm loses the help of more photos |
| Interval above 0, and at least 3% in each fold | **Harder** |
| Halves cut by scene volume, by street within 30 m, and without poster views | **Harder.** Such leaks would favour the arm with more places |
| PASS no longer starts X3.1's prototype; a counted supply of N new places is needed too | **Harder** |
| Best step on the stop places instead of an unnamed step | Probably harder: it protects the small arm from training too long. Last step is printed |
| Halves swapped, 2,227 places scored once, instead of 1,100 places scored by two seeds | **Mixed.** True gains up to 4% pass less often (5 / 15% against 12 / 20%), a true 8% passes more often (96 / 84% against 90 / 75%). Less luck, not a lower bar |
| CARLA and TartanAir left out of training | **Direction unknown, I expect it to be small.** The arms now differ in the whole batch, not in five sevenths of it. This is the one change that might make PASS a little easier |
| Only places with 4 or more usable views enter the arms | Unknown, probably small |
| Third arm A | None. It has no mark and opens nothing |
| Part 0 | None. It has no mark |
| KILL: rule unchanged, but wording limited, and K11 loses "more places" as a reason | None for PASS |

If the lead wants no doubt about the CARLA and TartanAir line, keep both in all arms as an identical background, as in S0. The cost is the only look at families the arms never saw.

# Designer's notes: worth_it

**As a gate for a new method: no. That part should be closed on paper. As an explanation: Part 0 yes, now. The six runs only on idle GPUs, and only if the lead accepts them as explanation.**

**Why a PASS cannot open much**
- X3.1 must gain 5% on the exposed photos. At K24's pass line (6% for four times the places, 3% per doubling) that needs about 4,950 new places on top of C1's 2,295.
- The open, measured, eye-level training sets that are ready hold about **260 to 400 places**. At the pass line that gives **.5 to .7%**. The driver already found "under 1%" (`X4_ideas.md`, section 7.1).
- Even those numbers assume that a gain at home carries over in full. C1's corrections followed the needed ones with slope .48 at home and .11 on the benchmarks. In K5, a linear readout of frozen features carried nothing over to a left-out family.

**What we really have for training only**

| Source | New places | State |
|---|---:|---|
| OctoSense (car, laser) | about 205, minus 20 recordings near New York or without position | on disk |
| ORAD-3D (off-road, laser) | 9 recording days, at most 145 sequences | sample read |
| M3ED 15, EventKitchen 13, ACME 6, KUCL 2, WildCross 2, BoatScenes 2, SEEmear 2, Helvipad 1, Robot@Home2 a few | about 45 | open; ACME calibration rough |
| LingBot-Depth 59, RoboSense 22 | 81 | licence texts conflict |
| Homes of New York, real SANPO, HOI4D | 0 | rejected (no camera data); barred by D31; refuses scripts |
| Rendered: Infinigen2 4,000, WMGStereo indoor 3,625, InFlux++ 818 | over 8,000 rooms or scenes | mostly PanoInfinigen's own generator; not shown to count as places |
| Rendered: PBR-Rooms 1,000, CM-EVS 326 | 1,326 | open; true size of CM-EVS not confirmed |
| **K11, Panoramax with GPS size** | 1,782 foot tracks (108 contributors), 21,960 bike tracks (208 contributors) | not scored yet |

So X3.1's text (1,700 real new places) is out of date.

**What K11 could add.** It is the only large real source, outdoors only.
- The planned 400 tracks give .7% at the pass line. All 1,782 foot tracks give 2.5%.
- They become enough for 5% only if G is about 12% or more. That would be about 700 GB of photos plus the reconstruction time.
- K11's prototype already has its own marks and does not wait for K24.

**What K24 can still change**
1. A KILL closes X3.1 and takes the reason "more places" away from K11's prototype (about 6 GPU hours and 100 to 160 GB, if K11 passes).
2. A G of 10 to 12% or more would argue for a much larger K11 prototype. I give that about 10%.
3. It answers K23's open question for the report: too few places, or the same photos too often? Part 0 answers it for one family at no GPU cost. The runs answer it for five.

**My advice**
- Do Part 0 first.
- File K24 as "explanation only", like K1b and K53.
- Run it if GPUs are idle and the sentence is wanted in the report.
- If GPUs are needed elsewhere, or nobody would print the sentence, close it on paper with the supply argument above.
- I put the chance that K24 leads to a method that passes the final mark at under 1%.

# Designer's notes: open_points

**For the lead to decide**
1. Explanation, or closed on paper? If it runs, the job list and D78 should say "explanation only". D78's 6.3 GPU hours become 8.9 with arm A, or about 6 without it. I advise against dropping A: a KILL could then not be read.
2. Swapped halves or the literal "same other half for both seeds"? I chose swapped. No arm is scored on a place it saw, but each half is training data in one fold and scored in the other.
3. CARLA and TartanAir: out of training (my choice), or an identical background in all arms?
4. Part 0 is a new look at K23's stored predictions. I only counted photos and places and computed no error. It needs its own review and commit before its one score.
5. Is the supply rule (N from G) accepted as the condition for X3.1? It is new, and it only makes things harder.
6. X3.1's data line needs a correction note: Homes of New York, SANPO and HOI4D are out.

**For the builder**
7. `train_c1.py fit` cannot be used as it is. It picks the best step by the mean over seven families, with the leaky stop places included, and it prints stop errors. K24 needs five families, the 147 clean places, and a file nobody reads.
8. C1's file of frozen ln S values can be reused, with the photo order of C1's own list.
9. The design scripts and lists are in `results/x3/K24/design` on the cluster: `lists.py` and `arms.py` make the lists, `power.py` the simulation, `replay.py` and `never.py` Part 0's counts. `power.py` contains a Mac path. The builder should write independent code and match the fingerprints.
10. No timing run was made. S0's three runs of the same length took 77 to 78 minutes.
11. GPUs: 8 jobs were listed on ilab1 (8 cards) when I first looked, 5 a little later. "Idle" has to be checked at the start.

**For the opponent to attack**
12. S and L repeat each photo 56 to 160 times. Is their difference still about places, or about how fast each arm over-trains? Arm A and the last-step line are the only guards.
13. A YouTube video counts as one place, as in C1, even if it holds many clips.
14. The groups for Argoverse 2 use saved frames only, so two drives on one street with frames more than 30 m apart can be missed. MetricScenes videos of one landmark without its name cannot be found.
15. The interval leaves out run luck. The rule "3% in each fold" is the only protection.

**Not checked**
- Whether more rooms could be taken from PanoInfinigen or more folders from MetricScenes. PanoInfinigen used one panorama per file, so more rendered houses exist.
- The number of separate OctoSense places after its 20 recordings are left out.
- The accuracy of OctoSense's laser depth, which its makers do not state.

**State.** No training, no error on held-out places, no gate place kept: index lines of 275 gate places were used for the split and dropped. Only counts, stored numbers and made-up draws were used. No repo file or git state was changed, and none of my processes is still running. Mac copies of the scripts are in /private/tmp/claude-501/s/926784174036/scratchpad/k24.
