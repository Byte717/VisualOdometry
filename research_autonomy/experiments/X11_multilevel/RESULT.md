# Result of the multilevel test: training by groups of coupled weights
**2026-12-24, third version, corrected after an outside check (`REVIEW_result.md`); a second program, written only from the rules, gives the same choices and the same result on the real runs (`recheck/COMPARE.md`). 4.7 of 40 GPU hours used. Fashion-MNIST, one small network. The test ended early by its own rule; the final test images were never opened.**

**The word fixed by the plan: FAILS.** Speed: **FAILS** (the groups "did not reach the target within the budget"). Coupled against random groups: **UNCLEAR**.

**In plain words:** training in four groups never held the accuracy of ordinary training, whichever way the groups were made. So there was no race; seconds on four GPUs were not measured. To reach an accuracy 1 point lower, coupled groups needed about six times the compute of ordinary training. Coupled and random groups came out about equal there (1% apart), but four repeats are too few to tell: chance allows random groups anything from 37% less to 56% more.

## What was compared
Four groups of neurons train side by side, then a leader step decides how much of each group's change is kept. *Coupled groups* hold neurons that influence each other, *random groups* are drawn by lot, *layer groups* are whole layers. The rivals are ordinary training and the usual way to use four GPUs: each trains the whole network on its own images, and the four are averaged now and then. Every method got its own search for its best setting. *Compute* is all calculating added up over the GPUs; 1 unit is one ordinary step with 512 images.

## What came out (four repeats per setting, development images)
The target is ordinary accuracy minus 0.3 points.

| Method | Runs of the whole search that held the target | Compute to reach 1 point below the target, best setting | Against ordinary |
|---|---|---|---|
| Ordinary training | 14 of 50 (smaller budget) | 470 | 1 |
| Usual way on four GPUs | 24 of 49 | 511 | 1.1 times |
| Layer groups | 0 of 50 | 1,455 | 3.1 times |
| Random groups | 0 of 50 | 2,869 | 6.1 times |
| **Coupled groups** | **0 of 46** | **2,901** | **6.2 times** |

- **Budget:** all groups and the usual way on four GPUs could use five times the compute that ordinary training needs for the target; ordinary training itself got 2.7 times. The target is not easy: at its best setting ordinary training held it in three of four repeats.
- **Accuracy:** the best setting of each kind of group reached 90.3 to 90.4% on average, ordinary training 91.1%. In the second half of the budget the groups gained only about 0.2 points or less.
- **Shared by four GPUs** (calculated from compute, not measured; perfect sharing, no time for sending data): coupled groups would need about 1.5 times what ordinary training needs on one GPU. Layer groups would need about 0.8 times, but still almost three times the usual way on four. In seconds the gaps may be smaller, because the best settings of the rivals use small steps, which a GPU handles less efficiently.
- **Larger batches are not the main reason.** The groups had to use 512 images per step. Ordinary training with 512 needs 580 units, the usual way on four GPUs 998.

## Why "unclear" for coupled against random
The plan compares the two only at a target that **both** reach in all four repeats within 70% of the budget, and there was none. At the lowest target allowed, coupled groups managed it in four of their six settings with four repeats, random groups in none of seven: each time at least one run came too late.

Hints, no verdict:
- **For coupled groups:** they were steadier. At their own best setting random groups needed 22% more (chance allows 23% less to 94% more). Measuring the coupling cost them about 7% of their compute.
- **Against:** at the best setting of random groups, random groups needed 17% less than coupled ones (45% less to 25% more).

## Why it probably does not work in this form (our reading, not proven)
1. **The groups' changes do not add up.** Each group trains as if the others stood still. Added together, the changes made the network worse, with coupled groups less than with random ones (Stage 1). The leader step then keeps only a part of each change: 10 to 30% in Stage 1, and in the full runs of the best coupled setting about 30% early and 5% late. So much of the work probably has no effect.
2. **The groups are real, but better groups showed little gain.** In the real network coupled groups hold about twice as much coupling as random ones, and early in training this could be measured reliably. In a made-up network with four truly separate parts the method found them almost perfectly. At equal settings that saved up to 18%; with each kind at its best setting it saved nothing we could see (4% more compute, chance allows 31% more to 18% less).
3. **Splitting the images works better than splitting the network** here: at its best setting it reached the target in three of four runs (as ordinary training did), with about 1.2 times the compute.

## What this does not say
One small network, one easy image set, four groups, three versions of the method, and only **one level** of leaders, not the several levels of the owner's idea. The groups always used 512 images per step; whether they do better with fewer was not tested. It says nothing about very large networks that do not fit on one GPU, where splitting the network is a must. No depth model was trained.

## Recommendation
**Stop here, and do not use this for our depth work.** This is a judgement about where to spend time, not proof that the idea is wrong: FAILS means this version on this test. To equal the usual way on four GPUs, coupled groups would have to become almost six times cheaper in compute and layer groups almost three times, so I advise no further test of layer groups either.

**Untried, and open on paper:** leaders that also move while the groups train, overlapping groups, and real levels (training a narrow copy of the network, `LATER.md`). To keep the direction alive, the cheapest next step is a stop-or-go test of real levels, about 0.5 GPU hours. The odds, written before this test: 1 in 6 that it saves 10% compute, below 1 in 20 that it beats the usual way on four GPUs. Nothing runs without the owner's yes.

*Record:* `SPEC.md` sections 9.6 and 12, `stage2_results/`, `STAGE1_REPORT.md`, `GPU_HOURS.md`, `recheck/`.
