# After X11: the idea in FINE-TUNING ("solve the groups apart, then their leaders together")

2026-12-23. A design on paper: reading and small sums only, nothing run, nothing downloaded. (calc) = my arithmetic, (guess) = my judgement, [O] = page opened, [S] = search result only.
**F** = one forward pass of one image through ViT-B/16 = 17.56 billion multiply-adds [O](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html).

## Answer first
- **Fine-tuning suits the idea better than training from scratch, but not through groups trained apart on several GPUs. That form is dead here:** the lowest group needs 2F per image and step, because its error signal comes down through the whole network; data-parallel LoRA needs 0.5F per GPU (calc).
- What can save work is **a few large calculated steps instead of hundreds of small ones**: every group is solved by algebra from one shared pass, then the leaders are solved together. If 10 rounds do what 300 LoRA steps do, that is 2.9 times less work. If it takes 20 rounds against 200 steps, nothing is gained (calc; both counts are guesses).
- **The first half is already published, five days ago.** NG-LoRA ([2612.31559](https://arxiv.org/html/2612.31559v1) [O]) solves every layer apart in one step. Without any training it equals LoRA after 1,000 steps on Qwen2.5-7B (56.5 against 56.3; start 48.9), but gains only 0.6 points on Mistral-7B. It leaves out the coupling between layers, names that as a limit, and tests no cure. **That gap is the owner's leader step.**
- **The coupling probably does not pay for itself.** Measuring it makes a round 1.44 times dearer (calc). The only published figure I found for what it saves is 1.4 times fewer steps, in pretraining ([2510.09378](https://arxiv.org/html/2510.09378v1) [O]).
- Odds (guess): all of it together less than 1 in 10. The test that can kill it costs 0.7 GPU hours.

## The design, one round
1. **Group** = the attention half or the MLP half of one block: 24 groups in ViT-B/16. The two matrices of a half follow each other directly, so they depend on each other most (guess). Finding them costs nothing.
2. **Solve the groups apart.** One forward and backward pass over 256 images serves all 24 at once: gradient plus input and error statistics (from every 8th token). Each matrix gets its best rank-8 step by algebra, as in NG-LoRA. **The network stands still and is not run while the groups are solved.**
3. **Leader** of a group = the step just found for it. On 128 other images, one forward and two backward passes (true label; one label drawn from the model) give the coupling M (24 x 24) and the fit b.
4. **Join:** factors = (M + ridge)^-1 b. Groups that repair the same error share it; a group that does not help gets about 0. This replaces NG-LoRA's fixed cap (no layer may move more than 5% of its size).
5. **Repair:** add the steps to the weights and start the next round there. If its first pass shows a higher loss on the new images, halve the last step.
6. **Only groups that matter:** drop a group if the predicted gain falls by less than 1% without it. If the lower half of the blocks drops out, its output is stored once and a round costs half. The same trick halves LoRA's cost, so it is no advantage over choosing layers.

## Arithmetic (calc), 1,000 images
| Way | Work |
|---|---|
| Full fine-tuning | 3F per image and step |
| LoRA, all layers | 2F per image and step, so 128F per step of 64. Published schedule: 100 passes = 200,000F ([2206.04673](https://ar5iv.labs.arxiv.org/html/2206.04673) [O]) |
| LoRA, top quarter, its input stored | 1F once, then 0.5F per image and step |
| Classifier on stored features of all layers | 1F once |
| **This design** | 1,000F once (classifier), then 873F for the groups + 387F for the coupling = **1,260F a round, or 10 LoRA steps** |

- **One GPU:** 10 rounds = 13,600F; 300 LoRA steps with the same classifier start = 39,400F: 2.9 times. 20 rounds against 200 steps: 26,200F against 26,600F, no gain.
- **Four GPUs:** split the images, not the groups. A round must add up 1 GB of statistics, so it runs 3.0 times faster, LoRA 3.9 times (assumed: 1 ms per F, 10 GB/s). The 2.9 becomes 2.3.
- **The coupling alone:** it must save 31% of the rounds to break even. "1.4 times fewer" is 29%.

## Where it would show first
ViT-B/16 (weights Apache-2.0 [O](https://huggingface.co/google/vit-base-patch16-224-in21k)) on **dSprites-location**: 1,000 training images, 16 classes, 19 MB, Apache-2.0 [O](https://github.com/google-deepmind/dsprites-dataset).
- LoRA reaches 75.7, a new classifier alone 12.5 (2206.04673). A classifier on all layers is 21 points behind fine-tuning there, 53.3 against 74.5 (Head2Toe, [2201.03529](https://ar5iv.labs.arxiv.org/html/2201.03529) [O]), so the layers themselves must change. LoRA passes 100 times over the data, so there is something to save.
- Second: SVHN (85.3 against 36.6). It is "for non-commercial use only" [O](http://ufldl.stanford.edu/housenumbers/), so ask the owner first.

## Nearest published work, and what is different
- **NG-LoRA:** step 2, once, layer by layer, usually followed by LoRA training. CG-LoRA ([2603.29824](https://arxiv.org/html/2603.29824v1) [O]) is similar, as a start for LoRA only.
- **Gauss-Newton study** (2510.09378): layers solved together or apart, but pretraining, with steps 4 to 5 times slower than ordinary ones.
- **Two-level K-FAC** ([2011.00573](https://arxiv.org/abs/2011.00573) [O], abstract): a coarse correction on top of layer blocks, not for fine-tuning.
- **Choosing layers** ([2210.11466](https://ar5iv.labs.arxiv.org/html/2210.11466) [O]): on corrupted CIFAR-10 images the best block gives 82.8, all layers 79.9, the cheap automatic choice 81.4. For LoRA, choosing layers was 15 to 28% faster ([2604.15351](https://arxiv.org/abs/2604.15351) [O], abstract).
- **New would be:** a measured coupling between layers in place of the cap, repeated rounds, and work counted against LoRA. A new combination, not a new principle. About eight searches aimed at it; no theses or patents. One code library (onnax, pull request 201 [O]) already fits LoRA with damped Gauss-Newton steps on a made-up problem; its page does not say whether the layers are solved together.

## Smallest test that could kill it
- **A, 0.7 GPU hours (calc), needs a yes to about 370 MB of downloads.** 5 seeds, at most 20 rounds: leaders together; groups apart with a cap of 2, 5 or 10% (the best one counts); LoRA in its published schedule. **Dead if** after 20 rounds it is more than 1 point below LoRA, **or** if the groups apart need less than 1.10 times its work to come within 1 point of LoRA. In the second case only the published method is left.
- **B, 3 GPU hours, only if A passes.** LoRA tuned for least work, LoRA on each quarter of the layers, classifier on all layers, a second task. **Dead if** the cheapest rival needs less than 1.10 times its work at equal accuracy (within 1 point).

## Odds (guess) and weak points
- Calculated steps beat tuned LoRA by 10%: 1 in 4. The coupling pays for itself by 10%: 1 in 5. Both, and every rival beaten: less than 1 in 10.
- **It cannot beat ordinary fine-tuning** if LoRA needs under about 100 steps, if a small sample does not settle the change (Mistral), or if a classifier on stored features is as good (EuroSAT: 95.0 and 95.0, Head2Toe).
- **Weakest point:** the steps are straight lines. One straight-line solve of all weights stayed 1.4 to 6 points behind fine-tuning on four image sets ([2203.06176](https://ar5iv.labs.arxiv.org/html/2203.06176) [O]), and dSprites needs a large change.
- 128 images give only 5 rows per unknown factor. The algebra is about 2% of a round on paper, but in NG-LoRA's 7B run the pass took 30 to 60 of 204.5 seconds; it must be timed.
- **What X11 tells us:** if its leaders help (CP against CP0), my odds for the coupling rise. If its grouping FAILS, this design still stands, because it does not group neurons.
