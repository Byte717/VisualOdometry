# Batch X9: tests that need no cluster

> **Lead, 2026-12-23 13:41 EST (D60):** rulings in D60. K25 stays, last in the queue. Commons: no. X8 stage 0: new words accepted. X9.1, X9.2 and K52: dropped, agreed.

Driver, 2026-12-23. Exposed photos only, locked ETH3D scenes skipped by name. No model was run and no new data was opened.

**Answer: none is worth running.**
- No open test can be scored on the Mac as it was ruled.
- Two new ideas came up. I drop both on paper.
- Numbers already on file settle one thing (K25, part A) and weaken one of my own rules (X8, stage 0).
- Section 5 lists what to copy at the next login, so that the next closure is not idle.

---

# 1. Every open test, and why the Mac cannot decide it

| Test | What is missing here | Advice |
|---|---|---|
| K3 | Its job was in Slurm when the login closed | Read it first after the login |
| K4, K22, K49, K50, K51 | K3's score, and for most its stored features | Wait |
| K44, then X5.2 | MoGe-2 with the true focal on C1's stop photos. The published runs with and without camera would only give the benchmark comparison that the ruling deleted | Wait. No preview |
| K23 A, C, D | New predictions on the cluster | Wait |
| K23 B | Almost possible here: b0 and b1 are stored at the right step, b2 only at step 1,360 instead of 1,700 | **Do not.** It comes free with A, C and D, and nothing waits for it |
| **K25** | The three weight files | **Close it, section 2** |
| K40 | The average's own focal per photo (Block B's file). The published files hold no focal | Wait. CPU minutes once two small files are here |
| K41, K1b, K2, K18 | Photos, and for K2 a GPU | Wait |
| K47 | .3 GPU hour | Wait |
| K11 | The list step needs no GPU and can end as "not run". But its first pass is on the cluster, and reading it again brings the traffic to about 5.02 GB. The hard stop is 5.0 | Wait for the file |
| K13 | Part A needs an address that the site's robots file forbids | **Answer its open question with no.** Park X2.4 as "not run", not as failed |
| K48 | The same reason; the owner's letter | Wait |
| K8, K9 | The owner's yes to the terms | Wait |
| K10c, K13c, K16, K19, K24 | Parked, on hold, or behind another test | No change |

---

# 2. K25: close it

**Part A** (average the weights of C1's three seeds) needs a gain of at least 3%. It is killed below 1%.

The final report already shows that averaging the three *outputs* turns .126 into .124. With more digits:

| Seven exposed sets, 4,325 photos, sets equal | |
|---|---:|
| Mean error of the three seeds | .1256 |
| Error after averaging their outputs | .1244 |
| **Gain** | **.93% [.70, 1.20]** |
| Largest gain in one set (ETH3D) | 1.8% |
| Spread between seeds, per photo | .023 |

Two seeds typically differ by .023 x 1.41 = .033, about a quarter of the error. The judge wrote that a 3% gain needs about .42 of it, and that a KILL is certain below about .24.

- **Limit.** Averaging weights is not the same as averaging outputs. [2203.05482](https://arxiv.org/abs/2203.05482) (abstract read) ties how alike they are to how flat the loss is. We have not measured that here.
- **This is not K25's score.** The number mixes both halves of the photos and had no mark. Record it as "closed on paper, not run".

**Part M** (halfway back to MoGe-2) stays unanswered. I would drop it too: a PASS only lets a later run name that output in advance, and I advise no later run. **The lead decides.** Saved: one review, one look at the dev half, some GPU minutes.

---

# 3. A weak point in my X8 plan

X8, stage 0, stops the "other trunk" path if the trunk repeats more than .80 of the average's error. I argued that growing a model from small to large lowers this share by only 0 to .1, "in two published size series".

1. **One of the two series does not count.** For MoGe-2 I used an average that contains MetricAnything, which starts from MoGe-2's weights. That pushes its .97 and .98 up by an amount I have not measured. I should have seen this.
2. **The other is one maker with a wide interval.** Depth Pro 2, small to large: the share falls to .89 [.74, 1.04] of its value. So .80 could end at .71, but anywhere from .59 to .83.

(Shares today: small .91, large .82, giant .45. X8 had .88, .79, .54. Today I count photos equally inside a place, and every DDAD photo as a place.)

**Proposal, before K3 is scored:** keep the limit, change the words. Not "closed", but "**not worth the next 170 GPU hours**". The limit saves money. It proves nothing about the trunk.

---

# 4. New ideas, both dropped

### X9.1 Grow the size trunk (architecture)
**Idea.** Repeat C1 on a giant trunk (MoGe-3's, 1.25 billion weights against 370 million). A larger trunk may know more things and their sizes.

**Closest work.** Size series of MoGe-3 and Depth Pro 2. For language models, larger ones are reported to make *more* similar errors ([2506.07962](https://arxiv.org/abs/2506.07962), [2502.04313](https://arxiv.org/abs/2502.04313) [S]). I found nothing on this for depth, in two searches.

**Why I drop it.** All size errors were already printed in K42:

| Maker | Small | Base | Large | Giant |
|---|---:|---:|---:|---:|
| UniDepthV2 | .241 | .193 | .158 | - |
| UniK3D | .205 | .159 | .124 | - |
| MoGe-2 | .182 | .158 | .141 | - |
| Depth Pro 2 | .175 | .159 | .128 | .108 |
| **MoGe-3** | - | - | .149 | **.144** |

- Size helps a lot up to "large". C1 is already there.
- The step to giant buys 3% in the line we could start from, and 16% in Depth Pro 2, whose licence only the owner can accept.
- C1 used 16.5 GB at 8 photos a step. A trunk 3.4 times as large does not fit our 24 GB cards in the same way.
- It would still be a member of the MoGe line. X7's answer stands: only another maker's model gets there.

This is a judgement about cost, not proof that a giant trunk cannot help.

### X9.2 One size for several photos of a place
**Idea.** Join a few photos of one place, then average their size guesses.

**Why I drop it.** It is no longer depth from a single photo, and averaging scale over views is common practice in video work (from memory, not searched). It gives no photo new information about metres.

---

# 5. The nearest miss, written out so that you can overrule me

**K52. Does the shared part of the error shrink when a model grows?** (for X9.1 and X8's limit)

| | |
|---|---|
| **1. Why true size** | If the shared part falls with size, larger trunks read something from the photo that the others miss. If only the private part falls, growth cleans up noise |
| **2. Cheapest kill test** | Published errors of UniDepthV2, UniK3D and MoGe-2, small and large, no camera. Share = slope on the average of large models from *other* lines: MetricAnything and FoundationGeo for the first two, UniDepthV2 and UniK3D for MoGe-2. R = share of large / share of small, mean of the three series |
| **3. Mark** | R ≤ .75 with the upper end below .875: raise X8's limit to .70 / R, at most .95. Otherwise the limit stays |
| **4. Data** | On the Mac. The errors have been seen, these shares have not |
| **5. GPU hours** | 0; seconds of CPU, plus a judge and a review |

**Why not.** It changes something only if K3 passes (about 1 in 4), the trunk's share lands just above .80 (about 1 in 3), *and* R is that low (about 1 in 10). Together **below 1%**. These are my guesses. "Small to large" is also only a rough stand-in for "frozen to trained".

**Also looked at and not proposed:** separate errors for objects and background. The published files have them only for HAMMER (371 photos, 7 scenes), too few to judge the region ideas.

## What to copy at the next login
Small files, dev rows only, **filtered on the cluster before copying** so that no judge row reaches the Mac:

| File | Then possible on the Mac |
|---|---|
| K3's result, with errors per photo | Stage 0 of X8 |
| Block B's `truth.jsonl` and blind index, dev rows | K40, whole |
| K11's `pass1.parquet` and `bytes.json` | K11's list step: about 4.8 of 5.0 GB in all. It may end K11 without a GPU |
| K3's stored features, if small enough | K4, and the heads of K22 |

---

# 6. Count and limits

- **Ideas:** 70 proposed (68 + X9.1, X9.2). Both new ones are closed on paper, not tested.
- **Tests:** K52 is written, not run. K25 is proposed for closing, not scored.
- **Looks:** two numbers computed today without a mark: the seed average and the interval in section 3. Both were on file in rounded form. They are descriptions of exposed photos and may not be quoted as tests.
- **Not checked:** whether averaged weights behave like averaged outputs for C1; the memory a giant trunk really needs; whether K11's list step runs on the Mac; the size of K3's features; the state of any cluster job. The two papers on language models are known to me from search summaries only.
- **My standing advice does not change:** finish X5.2, K3 and K22, then stop the method search.
