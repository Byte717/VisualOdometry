# Literature review: backward threading (looping a trained network back on itself)

2026-12-24. Written by a separate chat that was allowed to use the web. The lead's chat had no internet.
No experiment was run and nothing was downloaded except web pages and arXiv abstracts. No other file was
edited. This file is for picking controls for the small CPU experiments in `SPEC.md` and for saying what
is already known.

**How the sources were read.** Papers were opened as arXiv HTML, ar5iv or publisher pages.
- **me** = I read the named sections from the page text myself. Done for the closest works: Lys et al.
  2026 (full text), Chen et al. 2026 (abstract, Sec. 1 to 3.4, 3.7, App. G and J.4), McLeish et al. 2025
  (Sec. 1 to 4.4, App. B, C.1.1), Marchenko et al. 2026 (abstract, Sec. 4, 5.1, 5.3, 6), Kapl et al. 2026
  (abstract, Sec. 3 and 4 text and captions), Bae et al. 2024 (Sec. 3.2 to 3.6), Saunshi et al. 2025
  (Table 3), Schwarzschild et al. 2021b (Sec. 2 to 3.1), Bansal et al. 2022 (Tables 3 to 5), Flamingo
  (the gating paragraph and its ablation).
- **agent** = a reader agent opened the page. Long pages came back as a verbatim first part (about 40k
  characters: abstract, method, first results) plus a machine summary of the rest. Numbers that rest on
  the summary are marked *(summary, unconfirmed)*.
- *(abstract)* = only the arXiv abstract (via the arXiv API). *(secondary)* = only a search snippet or
  another paper's description. *(mem)* = from memory, not checked.
- Venues: arXiv pages rarely show them. A venue is given only when the arXiv comment, the proceedings page
  or a conference listing showed it; otherwise it is marked *(mem)* or left out.

## 0. The idea in the lead's notation
From `THEORY.md` section 0: hidden layers 1..L, u = h_{i-1}, block B = layers i..j. Pass 1: z_1 = B(u).
Pass t >= 2: z_t = B(c(u, z_{t-1})). T = number of passes (T = 1 is the plain net). Feedback rules:
`rep` c = z (the owner's literal idea), `add` c = u + alpha z, `lin` c = u + F z, `mlp` c = u + small MLP(z)
(new layers on the backward path). Effective depth = L + (T - 1)(j - i + 1). In the literature:
- re-adding u (or the network input x) every pass is called **input injection** or **recall**;
- `rep` with no injection is the plain "looped" or "weight-tied" block;
- papers count loops differently. Below, every count is converted to passes T where possible.

## 1. Verdict

| part of the owner's idea | verdict | closest published work | what may still be new |
|---|---|---|---|
| A. Re-run a block i..j with the same weights T times (the mechanism) | **known** | trained from scratch: Universal Transformer (2018), Liao & Poggio (2016), Schwarzschild et al. 2021b (MLPs, ConvNets, ResNets on CIFAR-10 / SVHN / EMNIST), DEQ (2019), looped transformers (2023-2025), Geiping et al. (2025), bViT (2026) | nothing in the mechanism |
| B. Do it to an **already trained** net with **no training** | **known for LLMs (2024-2026); partly for ResNets (2018)** | Lys et al. 2026 and Chen et al. 2026 (middle-block loops of frozen LLMs), Sun et al. 2024, Kapl et al. 2026; Jastrzebski et al. 2018 (unrolling the last block of a trained ResNet-110). **Naive loops hurt in almost every case**; damped or averaged loops give small gains (section 3) | a measurement over all (i, j) pairs and T for small MLPs and CNNs on classification, and any measurement on nets **without residual connections** (not found) |
| C. Thread a late layer back to an early one (long loop, up to the whole net) | **known** | whole-decoder loop of pretrained Qwen3-1.7B with a scalar input gate (Marchenko et al. 2026); top-down feedback in CNNs (Zamir et al. 2017; CNN-F 2020; Predify 2021); the last hidden state fed back as the next input along the sequence (Coconut 2024) | nothing; note that without training, looping the whole net collapses (Chen et al. App. G.3) |
| D. Convert a trained net into a looped one, then fine-tune | **known** | Relaxed Recursive Transformers (Bae et al. 2024), retrofitted recurrence (McLeish et al. 2025), Encode-Think-Decode (2025), Closing the Loop (Marchenko et al. 2026), Kapl et al. 2026 | only the small-scale MLP / CNN version |
| E. New layers on the backward path | **partly known** | feedback decoders or gates on a **frozen** pretrained CNN: dasNet (2014), Predify (2021), ISFS (2026); jointly trained: CNN-F (2020), AbSViT (2023); in loops: per-pass LoRA (Bae et al.), a linear input adapter (Geiping; McLeish), one scalar gate (Marchenko) | a controlled study of backward-path size against plain nets at equal parameters **and** equal compute (not found) |
| F. Accuracy and cost against plain nets | **known pattern, mostly from LMs** | at equal parameters, loops usually win; at equal inference FLOPs they tie or win on reasoning and lose on memorisation and perplexity; at equal training compute they lose on LM loss (Saunshi; Kapl; Schwethelm; section 4). In image classification, recurrence matches depth at equal effective depth (Schwarzschild et al. 2021b) but loses when the net is narrow (bViT-S, -10 points) | the same three comparisons on small MLPs, with an untrained-loop control |
| G. "How much the model can learn" (capacity) | **partly known** | knowledge and memorisation track unique parameters, not loops (Saunshi Table 3 closed-book QA; Kapl Sec. 3; Ouro: about 2 bits of knowledge per parameter for looped and plain models alike; the authors credit the gains to manipulating knowledge, not storing more) | a direct random-label memorisation test with loops (not found) |
| H. All controls in one study: equal parameters, equal FLOPs, untrained loop, and equal extra training | **partly known** | equal params + equal FLOPs: Saunshi, Kapl, Takase & Kiyono, Marchenko; untrained-loop analogues: naive frozen loops and a matched-noise control (Lys), models never trained to loop (Kapl); equal extra training: Marchenko, ETD, Bae | the full set together, with several seeds, at small scale |

**One-line summary.** The mechanism and the step of converting a trained net are published. Without training,
looping a trained net hurts unless the loop is damped and placed in the middle of a residual net. With
training, loops buy accuracy per parameter and on tasks that need iteration, not per FLOP on ordinary
classification. A small study would be a replication with tighter controls, not a new method.

## 2. Q1: Published methods that are this idea or close to it

### 2.1 Weight-tied or looped depth (trained from scratch)

| work | link | loop and injection | main finding for us | read |
|---|---|---|---|---|
| Dehghani, Gouws, Vinyals, Uszkoreit, Kaiser, *Universal Transformers*, ICLR 2019 *(mem)* | [arXiv 1807.03819](https://arxiv.org/abs/1807.03819) | whole stack tied; no injection; position + step embedding added each step (Eq. 5); optional ACT halting | bAbI 10K error 0.23 vs 15.2 (Transformer), Table 1; LAMBADA ppl 142 (UT + halting) vs 7321, Table 3; WMT14 BLEU 28.9 vs 28.0 at equal parameters per the caption (Table 7). No equal-FLOP baseline | agent |
| Schwarzschild, Gupta, Ghiasi, Goldblum, Goldstein, *The Uncanny Similarity of Recurrence and Depth*, ICLR 2022 *(mem)* (here: 2021b) | [arXiv 2102.11011](https://arxiv.org/abs/2102.11011) | projection layers, one recurred module, head; MLPs with one recurred layer, effective depth 3-10 (Sec. 2.1); no injection | recurrence imitates depth: recurrent and feed-forward nets of the same effective depth track each other closely on CIFAR-10, SVHN, EMNIST (Fig. 2, no numbers in text); MLP accuracy is not always monotone in depth on CIFAR-10 (Sec. 3). With BN: one BN layer **per iteration** is needed (Sec. 3.1); 3.56M recurrent 93.99 vs ResNet-18 11.2M 94.69 on CIFAR-10 (Table 1) | me (Sec. 2-3.1), agent (tables) |
| Schwarzschild, Borgnia, Gupta, Huang, Vishkin, Goldblum, Goldstein, *Can You Learn an Algorithm?*, NeurIPS 2021 *(mem)* (here: 2021a) | [arXiv 2106.04537](https://arxiv.org/abs/2106.04537) | conv encoder, 4-layer recurrent residual block, conv head; no injection found | more iterations at test solve harder problems: maze models trained with 20 iterations reach above 70% on large mazes with 5 extra iterations (Sec. 4.2). Equal-depth FF loses on 40-bit prefix sums: 24.96-35.22 vs 22.17-24.78 (Table 1) | agent |
| Bansal, Schwarzschild, Borgnia, Emam, Huang, Goldblum, Goldstein, *End-to-end Algorithm Synthesis ... Without Overthinking*, NeurIPS 2022 *(mem)* | [arXiv 2202.05826](https://arxiv.org/abs/2202.05826) | **recall**: input x concatenated every iteration, one conv maps back (Sec. 3.1); **progressive loss**: run n iterations without gradient, then k with (Alg. 1) | the input-injection reference. Numbers in section 5 | me (Tables 3-5), agent |
| Anil, Pokle, Liang, Treutlein, Wu, Bai, Kolter, Grosse, *Path Independent Equilibrium Models Can Better Exploit Test-Time Computation*, NeurIPS 2022 *(mem)* | [arXiv 2211.09961](https://arxiv.org/abs/2211.09961) | f_w(x, z), input injection built in | weight tying **and** input injection are both needed for path independence (Sec. 4.1); path-independent models improve monotonically with test iterations, others degrade (Sec. 1) | agent |
| Bai, Kolter, Koltun, *Deep Equilibrium Models*, NeurIPS 2019 *(mem)* | [arXiv 1909.01377](https://arxiv.org/abs/1909.01377) | z^{i+1} = f(z^i; x), z^0 = 0, x passed every iteration (Eq. 3); solve for the fixed point; implicit gradient | WT103 ppl 24.2 (43M) vs Transformer-XL 24.3 (44M) *(summary, unconfirmed)*; solver iterations grow during training (Fig. 2, summary) | agent |
| Bai, Koltun, Kolter, *Stabilizing Equilibrium Models by Jacobian Regularization*, ICML 2021 *(mem)* (page title: *Accelerating Equilibrium Models by Stabilizing Their Jacobians*) | [arXiv 2106.14342](https://arxiv.org/abs/2106.14342) | as DEQ | a DEQ can need more than 3x the solver iterations by the end of training; without a final LayerNorm it diverges after about 25K training iterations (Sec. 3.1, 3.3). Jacobian penalty fixes it | agent |
| Winston & Kolter, *Monotone Operator Equilibrium Networks*, NeurIPS 2020 *(mem)* | [arXiv 2006.08591](https://arxiv.org/abs/2006.08591) | z = ReLU(W z + U x + b) with W constrained so the fixed point is unique (Prop. 1) | the small-MLP-scale equilibrium model with a convergence guarantee. MNIST fully connected 98.1% *(summary, unconfirmed)*; no comparison with untied nets | agent |
| Graves, *Adaptive Computation Time for RNNs*, arXiv 2016 | [arXiv 1603.08983](https://arxiv.org/abs/1603.08983) | input re-presented each step with a flag (Sec. 2) | parity: error about 40% without ACT, below 5% with ACT for tau <= 0.03 (Sec. 3.1); results are sensitive to the ponder penalty (Sec. 2.1) | agent |
| Banino, Balaguer, Blundell, *PonderNet*, 2021 | [arXiv 2107.05407](https://arxiv.org/abs/2107.05407) | x presented each step; probabilistic halting; loss over all steps | parity trained on 1-48 elements, tested on 49-96: PonderNet nearly perfect, ACT at chance (figure only) | agent |
| Saunshi, Dikkala, Li, Kumar, Reddi, *Reasoning with Latent Thoughts: On the Power of Looped Transformers*, ICLR 2025 *(mem)* | [arXiv 2502.17416](https://arxiv.org/abs/2502.17416) | k layers looped L times; no injection found | **the cleanest equal-params vs equal-FLOPs table** (section 4) | me (Table 3), agent |
| Geiping, McLeish, Jain, Kirchenbauer, Singh, Bartoldson, Kailkhura, Bhatele, Goldstein, *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, 2025 | [arXiv 2502.05171](https://arxiv.org/abs/2502.05171) | prelude, shared core, coda; injection by a linear adapter on [state, embedding] (Sec. 3.2); random initial state; passes sampled per sequence, mean 32; backprop through the last 8 only | 3.5B, 0.8T tokens: ARC-E 49.07 / 65.11 / 69.49 / 69.91 at 4 / 8 / 16 / 32 passes (Table 1). Early runs collapsed; fixed by sandwich norm, the adapter, a lower learning rate (Sec. 4.3) | agent |
| Schwethelm, Rückert, Kaissis, *How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models*, NeurIPS 2026 *(secondary: conference listing)* | [arXiv 2604.21106](https://arxiv.org/abs/2604.21106) | 2 + shared block + 2 layers, linear injection layer before each pass | sharing raises validation loss at matched training compute (abstract); a 410M looped model at 4 passes matches a 580M plain model but costs the training of a 1B one (abstract) | agent |
| Zhu et al. (33 authors), *Scaling Latent Reasoning via Looped Language Models* (Ouro), 2025 | [arXiv 2510.25741](https://arxiv.org/abs/2510.25741) | whole stack looped, no injection term (Eq. 1); learned exit gate | 8 passes gave loss spikes and oscillating gradients, so training used 4 (Sec. 4.3). Knowledge capacity about 2 bits per parameter for looped and plain alike (contributions) | agent (ar5iv copy of v1) |
| Jolicoeur-Martineau, *Less is More: Recursive Reasoning with Tiny Networks* (TRM), 2025 | [arXiv 2510.04871](https://arxiv.org/abs/2510.04871) | one 2-layer net; latent z updated 6 times from (x, y, z), x re-injected every step (Sec. 4.3); deep supervision | Sudoku-Extreme, 1K training examples: 87.4% (5M params) vs HRM 55.0% (27M) (Table 1). Ablations in section 6 | agent |
| Byra et al., *Investigating Single-Block Recurrence in Vision Transformers* (bViT), 2026 | [arXiv 2605.10661](https://arxiv.org/abs/2605.10661) | one ViT block run as many times as the ViT has blocks | ImageNet at equal FLOPs: bViT-S 0.681 vs ViT-S 0.782; B 0.779 vs 0.789; L 0.805 vs 0.808 (Table 1). The gap is width-dependent | agent |
| Gruszczynski et al., *Training Crossroads for Recurrent Vision Transformers*, 2026 | [arXiv 2608.04879](https://arxiv.org/abs/2608.04879) | one block run 12 times, CIFAR-100, small scale | ViT better at matched FLOPs, bViT better at matched parameters (Fig. 2 caption, no numbers). Extra passes at test collapse accuracy (section 5) | agent, full text |
| Other looped transformers | Giannou et al. 2023 [2301.13196](https://arxiv.org/abs/2301.13196); Yang et al., ICLR 2024 [2311.12424](https://arxiv.org/abs/2311.12424); Fan et al., ICLR 2025 [2409.15647](https://arxiv.org/abs/2409.15647); McLeish et al. 2024 [2405.17399](https://arxiv.org/abs/2405.17399); Csordás et al. (MoEUT), NeurIPS 2024 [2405.16039](https://arxiv.org/abs/2405.16039); HRM, Wang et al. 2025 [2506.21734](https://arxiv.org/abs/2506.21734) | | Yang: looped transformers match standard ones on in-context data fitting with under 10% of the parameters. Fan: an adaptive number of passes improves length generalisation a lot. McLeish 2024: input injection and recurrent layers help; 99% on 100-digit addition after training on 20 digits. MoEUT: layer sharing cuts the parameter count sharply at equal width | *(abstract)* |

### 2.2 Feedback and recurrence in vision nets

| work | link | where the loop goes | controls and finding | read |
|---|---|---|---|---|
| Zamir, Wu, Sun, Shen, Shi, Malik, Savarese, *Feedback Networks*, CVPR 2017 *(secondary: CVF page in search)* | [arXiv 1612.09508](https://arxiv.org/abs/1612.09508) | ConvLSTM stack, weights shared over time, loss at every step (Eq. 4) | CIFAR-100 top-1 at virtual depth 12 / 24 / 36 / 48: feedback 67.94 / 70.57 / 71.09 / 71.12 vs "Feedback Disconnected" (loss only at the end) 36.23 / 62.14 / 67.99 / 71.34 (Table 4). No parameter- or FLOP-matched FF baseline found | agent |
| Liao & Poggio, *Bridging the Gaps Between Residual Learning, Recurrent Neural Networks and Visual Cortex*, arXiv 2016 | [arXiv 1604.03640](https://arxiv.org/abs/1604.03640) | multi-state recurrent net incl. feedback; a ResNet with shared weights = a shallow RNN | shared weights better than non-shared on CIFAR-10 in every case shown (Fig. 4A caption); trained at t = 13, tested at 7-23: generalises well, very small gain at larger t (Fig. 5A). Their models had 60 epochs vs 200 for the ResNet rows (Table 1 caption) | agent, full text |
| Kubilius et al., *Brain-Like Object Recognition with High-Performing Shallow Recurrent ANNs* (CORnet-S), NeurIPS 2019 *(mem)* | [arXiv 1909.06161](https://arxiv.org/abs/1909.06161) | recurrence within areas only; the original input of an area is discarded after the first step (Sec. 2.1); BN not shared over time | ImageNet top-1 73.1% (Intro). No matched FF control; the reported epoch was picked by the benchmark score (Sec. 4.2) | agent |
| Spoerer, McClure, Kriegeskorte, *Recurrent Convolutional Neural Networks: A Better Model of Biological Object Recognition*, Front. Psychol. 8:1551, 2017 | [doi 10.3389/fpsyg.2017.01551](https://www.frontiersin.org/articles/10.3389/fpsyg.2017.01551/full) | 2 conv layers; lateral (L) and top-down (T, layer 2 to layer 1) recurrence; 4 steps; BPTT | **parameter-matched FF controls**: B-F (more features, 38,218 params), B-K (bigger kernels, 26,794) vs BLT (37,546). Digits with heavy debris, error %: BLT 9.32, B-K 29.58, B-F 68.49 (Table 2) *(summary, unconfirmed)*. The two controls differ a lot from each other | agent |
| Nayebi et al., *Task-Driven Convolutional Recurrent Models of the Visual System*, NeurIPS 2018 | [arXiv 1807.00053](https://arxiv.org/abs/1807.00053) | local recurrence and long-range feedback in deep CNNs | plain RNN and LSTM cells work poorly inside deep CNNs; cells with **bypassing and gating** do | *(abstract)* |
| Nayebi et al., Neural Computation 2022, on recurrence trading task performance against network size | [MIT DSpace 1721.1/148761](https://dspace.mit.edu/handle/1721.1/148761) | ConvRNNs | recurrence lets a net reach high performance with fewer **units** (size measured in units, not parameters) | *(secondary)* |
| Wen et al., *Deep Predictive Coding Network for Object Recognition*, 2018; Han et al., *... with Local Recurrent Processing*, 2018 | [arXiv 1802.04762](https://arxiv.org/abs/1802.04762), [arXiv 1805.07526](https://arxiv.org/abs/1805.07526) | feedback carries predictions down, errors go up, several cycles | PCN beats its feed-forward-only counterpart in all reported cases on CIFAR, SVHN, MNIST and improves with more cycles (abstract); whether the counterpart is parameter- or FLOP-matched is not stated there | *(abstract)* |
| Liang & Hu, *Recurrent Convolutional Neural Network for Object Recognition*, CVPR 2015 | [CVF](https://openaccess.thecvf.com/content_cvpr_2015/html/Liang_Recurrent_Convolutional_Neural_2015_CVPR_paper.html) | recurrent cells on a shallow 5-layer CNN | page refused the reader (HTTP 403); described only by CORnet (Sec. 2.3) | *(secondary)* |
| Linsley et al., *Stable and expressive recurrent vision models*, NeurIPS 2020 | [arXiv 2005.11362](https://arxiv.org/abs/2005.11362) | recurrent vision models trained with contractive recurrent backprop (C-RBP), O(1) memory | argues BPTT's memory cost is what keeps recurrent vision models small | *(abstract)* |

### 2.3 Converting a trained network into a looped one (with training)

| work | link | what is looped, what is added | training and controls | read |
|---|---|---|---|---|
| Bae, Fisch, Harutyunyan, Ji, Kim, Schuster, *Relaxed Recursive Transformers*, ICLR 2025 *(mem)* | [arXiv 2410.20672](https://arxiv.org/abs/2410.20672) | Gemma 2B (18 layers) becomes 9 shared layers run twice; tied layers initialised by "Stepwise", "Average" or "Lower"; optional per-pass LoRA initialised by SVD of the residual | 15B or 60B uptraining tokens. Two baselines: the full model uptrained on the same tokens, and a "reduced-size" model of equal parameters **pretrained from scratch** on the same recipe (Sec. 3.2). Results in section 4 | me (Sec. 3.2-3.6), agent |
| McLeish, Li, Kirchenbauer, Kalra, Bartoldson, Kailkhura, Schwarzschild, Geiping, Goldstein, Goldblum, *Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence*, NeurIPS 2025 *(secondary: conference listing)* | [arXiv 2511.07384](https://arxiv.org/abs/2511.07384) | early layers = prelude, later layers = recurrent block and coda; the middle layers are **removed**; a new linear adapter on [prelude output, state] (Sec. 3); random initial state | curriculum on the number of passes (Sec. 4.2); truncated backprop through the last 8 passes; the non-recurrent parent is post-trained on the same data in the same order (Sec. 4.3.2). Muon optimiser; AdamW loss went to NaN (Fig. 4) | me |
| Koishekenov, Lipani, Cancedda, *Encode, Think, Decode* (ETD), ICLR 2026 *(secondary: conference listing)* | [arXiv 2510.07358](https://arxiv.org/abs/2510.07358) | OLMo-2 1B (16 layers) as 7 + 4 x k + 5; the 4 looped layers chosen by angular distance between layers (Sec. 2.1); no new parameters | mid-training on 1.25% of the pretraining tokens; the baseline gets the same mid-training (Sec. 3.1) | agent |
| Marchenko, Bezrukov, Kashurin, Fedorova, Bocharov, Shakhvalieva, Tikhonova, Ternovskii, *Closing the Loop: Practical Training Recipes for Looped Language Models*, arXiv 2026 | [arXiv 2610.00673](https://arxiv.org/abs/2610.00673) | **the whole decoder** of Qwen3-1.7B-Base run 3 times (j = L, i = 1); injection z_t = w e + (1 - w) h_{t-1}, w = sigmoid(a), **one scalar**, initialised at w = 0.99 (Sec. 4.1); smoothed exit loss | 60B or 84B tokens; the dense baseline is the same checkpoint continued on the same data for the same number of steps (Sec. 5.3); Qwen3-4B as the inference-compute reference. **Closest to the owner's idea with the right control** | me |
| Kapl, Angelis, Maile, von Oswald, Bauer, *From Growing to Looping*, arXiv 2026 | [arXiv 2602.16490](https://arxiv.org/abs/2602.16490) | looped, depth-grown and plain SmolLM models (360M, 1.7B); also looping depth-grown models at inference | compares iso-param, iso-inference and training FLOPs (Fig. 1); results in sections 3 and 4 | me (Sec. 3-4) |
| Hao et al., *Coconut*, 2024 | [arXiv 2412.06769](https://arxiv.org/abs/2412.06769) | GPT-2: the last hidden state is fed back as the **next input embedding** (a loop along the sequence, not a block loop) | GSM8K 34.1 vs chain-of-thought 42.9 vs no-CoT 16.5 (Table 1); without its curriculum 14.4 | agent |
| Kim et al., *SOLAR 10.7B* (depth up-scaling), 2023; Wu et al., *LLaMA Pro* (block expansion), 2024 | [arXiv 2312.15166](https://arxiv.org/abs/2312.15166), [arXiv 2401.02415](https://arxiv.org/abs/2401.02415) | copies of layers inserted (untied). LLaMA Pro: new blocks with **zero-initialised** output projections, so each new block starts as the identity (Sec. 3.2) | SOLAR: the duplicated model first scores below the base, then recovers with continued pretraining (Sec. 2; no numbers in the part read). LLaMA Pro: only new blocks trained, 80B tokens | agent |
| Other conversions | Fu et al., *Think-at-Hard*, ICML 2026 [2511.08577](https://arxiv.org/abs/2511.08577); Pintea et al., *Recurrent knowledge distillation*, ICIP 2018 [1805.07170](https://arxiv.org/abs/1805.07170) | Think-at-Hard: loop only on hard tokens, per-pass LoRA; reports latent overthinking: tokens correct after one pass are revised into errors later. Pintea: several residual layers of a teacher distilled into one recurrent student layer | | *(abstract)* |

### 2.4 New layers on the backward path

| work | link | base net, frozen? | backward path and its init | clean accuracy and cost | read |
|---|---|---|---|---|---|
| Stollenga, Masci, Gomez, Schmidhuber, *Deep Networks with Internal Selective Attention through Feedback Connections* (dasNet), NIPS 2014 *(mem)* | [arXiv 1407.3068](https://arxiv.org/abs/1407.3068) | trained Maxout CNN, **frozen** | a policy reads activations and class outputs and sets multiplicative gates on feature maps; 5 steps; gates **start at 1** (identity) | CIFAR-10 / 100 test error 9.61 / 34.54 -> 9.22 / 33.78 (Table 1). Not compared with fine-tuning the base | agent |
| Choksi, Mozafari, Biggs O'May, Ador, Alamia, VanRullen, *Predify*, NeurIPS 2021 *(mem)* | [arXiv 2106.02749](https://arxiv.org/abs/2106.02749) | ImageNet VGG16 and EfficientNetB0, **all feed-forward weights frozen** | a decoder per layer predicts the layer below; additive update rule (Eq. 2); decoders trained with a reconstruction loss | clean accuracy falls slightly over 15 steps: VGG16 71.63 -> 71.47, EfficientNetB0 77.29 -> 75.35; Gaussian noise sigma 0.5: 35.61 -> 38.59 (Table S4) *(summary, unconfirmed)*. Only the t = 0 net as control | agent |
| Huang, Gornet, Dai, Yu, Nguyen, Tsao, Anandkumar, *Neural Networks with Recurrent Generative Feedback* (CNN-F), NeurIPS 2020 *(mem)* | [arXiv 2007.09200](https://arxiv.org/abs/2007.09200) | small CNN / WideResNet; frozen or not: not stated | generative feedback from the top layer down; gates ReLUs by the feedback sign (Eq. 3); 1-2 iterations | CIFAR-10 clean 79.09 -> 80.27, PGD 42.31 -> 48.72 (Table 3) *(summary, unconfirmed)* | agent |
| Chandan J & Sastry, *Adaptive Feature Selection in CNNs through a Novel Feedback Mechanism* (ISFS), arXiv Dec 2026 | [arXiv 2612.05712](https://arxiv.org/abs/2612.05712) | ResNet-18/34, VGG-19, **frozen**; only the feedback generators trained, about 1% of ResNet-18's weights | from the pooled last conv layer + softmax to binary channel masks on blocks 2-4; 2 passes; first pass all-ones mask | ImageNet-1K ResNet-18 0.673 -> 0.685 (Table 2, ten runs). Extra 3.627 GFLOPs per image, i.e. 2x *(summary, unconfirmed)*. Random masks with the same number of ones: 0.71 on ImageNet-10 *(summary)* | agent |
| Shi, Darrell, Wang, *Top-Down Visual Attention from Analysis by Synthesis* (AbSViT), CVPR 2023 *(mem)* | [arXiv 2303.13043](https://arxiv.org/abs/2303.13043) | ViT, trained jointly with the feedback | one linear decoder per layer feeds the output back to each attention's values; one extra pass | ViT-Ti ImageNet 72.5 -> 74.1 at 1.3 -> 2.6 GFLOPs *(summary, unconfirmed)*; no FLOP-matched control found | agent |
| Hwang et al., *TransformerFAM*, 2024 | [arXiv 2404.09173](https://arxiv.org/abs/2404.09173) | Flan-PaLM 1B-24B, LoRA fine-tuned 50k steps | feedback attention memory between blocks | the main control got the same base and the same 50k steps (a same-training control) *(summary)* | agent |
| Adapter-style zero starts used elsewhere | Flamingo, NeurIPS 2022 [2204.14198](https://arxiv.org/abs/2204.14198); ControlNet [2302.05543](https://arxiv.org/abs/2302.05543); ReZero [2003.04887](https://arxiv.org/abs/2003.04887) | frozen pretrained nets with new layers | Flamingo: new layer output times tanh(alpha), alpha = 0 at init, so the model starts as the original; without the zero-initialised gate, training became unstable (ablation). ControlNet: zero-initialised convolutions. ReZero: one zero-initialised gate per residual branch | | me (Flamingo), *(abstract)* (others) |

**Reading.** The loop itself is old (2016-2019). Converting pretrained LLMs into looped ones is an active
2024-2026 topic with at least five papers. Feedback paths added to frozen CNNs exist since 2014 (dasNet).
Nothing found combines the owner's three pieces at small scale: a plain MLP, a learned backward path, and
equal-parameter, equal-FLOP and untrained-loop controls in one study. Absence in a search is not proof
of absence.

## 3. Q2: What happens when a trained net is looped with no training

| work | net | manipulation | what was measured | read |
|---|---|---|---|---|
| Lys, Gripon, Pasdeloup, Marmoret, Mauch, Cardinaux, Boukli Hacene, *Inner Loop Inference for Pretrained Transformers*, arXiv 2026 | [arXiv 2602.14759](https://arxiv.org/abs/2602.14759): Gemma 2 2B, 9B; Llama 3 8B | repeat layers s..e-1 R times (R = 3 in the naive sweep); regularised versions average the looped state with the plain one (Eq. 7-12) | **naive**: every looped configuration scored below the baseline, some near chance (Gemma2-2B, WinoGrande, every start-end pair; Sec. IV-A; numbers only in their repo). **Uniform averaging**: WinoGrande 2B 68.75 +/- 1.30 -> 69.53 +/- 1.29; GSM8K 2B 25.02 -> 26.00; Llama 8B MMLU 34.50 -> 33.95; most changes are inside the error bars (Table I). Best window: layers 10-13 of Gemma2-2B; 40-60% of depth for all models (Sec. IV-B). A **matched-magnitude noise control** does worse than the structured loops and often falls below baseline (Table I). Pre-norm Llama responds less consistently than Gemma (pre + post norm) | me, full text |
| Chen, Li, Liang, Lao, Liu, *Training-Free Looped Transformers*, arXiv 2026 | [arXiv 2605.23872](https://arxiv.org/abs/2605.23872): Qwen3 0.6B-30B, Llama-3.2, Moonlight, DeepSeek-V2-Lite | loop a window of about 4 middle layers; naive loop vs **damped sub-steps** z <- z + (1/K)(g(z) - z), i.e. the same total step split into K pieces (Sec. 2.3) | naive loops degrade performance in nearly all cases (Sec. 2.3). Qwen3-0.6B, naive 4 passes: LAMBADA ppl about 13 -> 1054.12, 16-task macro -10.21 pp (App. G.1). Naive macro 37.89% at K = 6, -17.71 pp (Fig. 4b). Whole network looped (28 layers): ppl 6.3 x 10^5 (App. G.3); wider windows are worse (G.3). Damped: +2.64 pp MMLU-Pro (Qwen3-4B-Instruct), +1.14 CSQA (Qwen3-30B-A3B), +1.20 OBQA (Moonlight-16B) (abstract). Best window centre at depth fraction 0.43-0.71 for models > 1.7B, 0.25-0.56 for sub-1B (Sec. 3.2). Higher-order ODE solvers lose to damped Euler (G.4). **Tiny MLP** (pre 4->2, 3 residual layers 2->2, post), Fig. 2: naive loop endpoints drift further into high-loss regions as K grows; damped endpoints stay in the low-loss valley | me |
| Sun, Pickett, Nain, Jones, *Transformer Layers as Painters*, 2024 | [arXiv 2407.09298](https://arxiv.org/abs/2407.09298): Llama2-7B, BERT-Large, frozen | skip, middle repeat, reverse, shuffle, parallel | repeating a single layer was the most damaging manipulation (Sec. 3.8); skipping early layers is catastrophic, middle layers are robust (Fig. 2); math tasks most order-sensitive (Sec. 3.6). Numbers only in figures | agent |
| Lad, Lee, Gurnee, Tegmark, *The Remarkable Robustness of LLMs: Stages of Inference?*, 2024 | [arXiv 2406.19384](https://arxiv.org/abs/2406.19384): GPT-2, Pythia | delete, swap, repeat | deletion and swaps keep 72-95% of top-1 accuracy (abstract); intervening on the first layer is catastrophic; repeats in the latter half lower the output entropy (Sec. 4.4). Repeats at 80-90% depth improving benchmarks: *(summary, unconfirmed)* | agent |
| Kapl et al. 2026 | SmolLM-style 360M / 1.7B | repeat a 4-layer middle block at inference | depth-grown models gain up to 2x on a reasoning primitive; the plain baseline rarely benefits from extra repetitions (Fig. 6 caption); looped models trained with a fixed number of passes often get worse, not better, with more passes (Sec. 4, citing earlier work) | me |
| Li, Li, Zhou, *Skip a Layer or Loop it?* (CoLa), 2025 | [arXiv 2507.07996](https://arxiv.org/abs/2507.07996): LLaMA-3-8B | per-example skip / repeat path chosen by tree search | recurrence-only ARC-C 42.60 -> 69.00 (Table 1), but the search uses the gold answer per example, so this is an oracle, not a usable method | agent |
| Jastrzebski, Arpit, Ballas, Verma, Che, Bengio, *Residual Connections Encourage Iterative Inference*, ICLR 2018 *(secondary: ICLR listing)* | [arXiv 1710.04773](https://arxiv.org/abs/1710.04773): ResNet-110, CIFAR-10 | apply the last residual block 20 extra times | naive unrolling makes activations explode; with an added output scaling: train loss 0.0012 -> 0.001, test loss rises, borderline test examples 43% -> 53% correct (Sec. 4.4) | agent |
| Veit, Wilber, Belongie, *Residual Networks Behave Like Ensembles of Relatively Shallow Networks*, NeurIPS 2016 *(secondary)* | [arXiv 1605.06431](https://arxiv.org/abs/1605.06431) | delete or reorder layers at test | deleting any single VGG layer drops accuracy to chance; in ResNets only downsampling blocks matter much (Sec. 4.1) | agent, full text |
| Gruszczynski et al. 2026 | bViT trained with 12 passes, CIFAR-100 | 4 or 8 extra passes at test | accuracy 0.658 -> 0.029 and 0.017 (Table 2) | agent, full text |
| Marchenko et al. 2026; McLeish et al. 2025 | Qwen3-1.7B; Llama-3.2-1B | loop + surgery, then training | Marchenko: without re-injection, after training passes 2 and 3 stay 0.01 and 0.02 nats worse than pass 1 (Sec. 4.1). McLeish: the converted model starts at a **higher** loss than a random init, then wins (Fig. 2 caption) | me |

**Reading.** Every measurement on a residual LLM agrees. Feeding a block's output back into the same
block without training moves the hidden state away from what the later layers were trained on, and
accuracy falls. The fall grows with T and with window width. The first layers and the whole network are
worst. A narrow middle window (about 4 layers, 40-60% depth in LLMs, earlier in small models) is least
bad. Small gains need a fix that keeps the state close to the trained one: averaging (Lys), damped 1/K
steps (Chen), output scaling (Jastrzebski). Even then gains are about 0-2.6 points and often inside the
error bars. Kapl et al. add that a plain-trained model rarely benefits, while models trained with
repeated blocks do. **Not found:** any zero-shot loop on a net without residual connections, or on a small
MLP / CNN for classification over all (i, j). The only plain-net evidence is indirect: deleting any VGG
layer gives chance accuracy (Veit). This supports `THEORY.md` section 1 and prediction HT1 (`mlp64`
hurt more than `res64`). The mechanism measure the lead plans, |z_2 - z_1| / |z_1|, matches Chen et al.'s
argument that the looped block is not a contraction (App. G.1).

## 4. Q3: With training, do loops beat a plain net?
All numbers are as reported. "Loop" = the looped model. Matching is stated per row.

### 4.1 Equal parameters (the plain net has the same unique parameters, so it is shallower or narrower)

| work | scale, task | loop vs plain, same parameters | where |
|---|---|---|---|
| Saunshi et al. 2025 | ~1B-scale LM on the Pile; 12 layers looped twice vs 12 layers | ppl 7.90 vs 8.16; closed-book QA 9.3 vs 8.2; open-book QA 30.8 vs 26.9; math word problems 34.3 vs 26.7; reasoning primitives 51.2 vs 35.7: **loop better everywhere** | Table 3 (me) |
| Takase & Kiyono, *Lessons on Parameter Sharing across Layers in Transformers*, 2021 ([arXiv 2104.06022](https://arxiv.org/abs/2104.06022)) | WMT16 En-De | 6 unique layers used 12 times ("cycle (rev)", 61M) 27.08 vs vanilla 6 layers (61M) 26.48 BLEU (Table 1); parameter-matched newstest2014 De-En 32.12 vs 30.96 (Table 3) | agent |
| Jastrzebski et al. 2018 | ResNet, CIFAR-10 / 100 | shared ResNet-110 with unshared BN (570k params) vs ResNet-38 (565k): test error 6.62 vs 6.99 (C10), 29.94 vs 29.66 (C100): **mixed** | Table 1 (agent) |
| Marchenko et al. 2026, from scratch | 1.4B LoopLM vs parameter-matched dense, same data and tokens | +14 GSM8K, +10 MATH, +22 DROP; better on all 12 benchmarks | abstract (me) |
| Kapl et al. 2026 | SmolLM 360M, 1.7B | looped models often beat iso-param baselines | Table 1 caption (me) |
| Spoerer et al. 2017 | 2-layer CNNs on digit images with debris | BLT (37,546) vs B-F (38,218) vs B-K (26,794): heavy-debris error 9.32 vs 68.49 vs 29.58 | Table 2 *(summary, unconfirmed)* |
| Bae et al. 2024 | Gemma 2B -> 1B recursive vs a 1B model pretrained from scratch on the same 15B tokens | 51.7% vs 38.2% few-shot average. **Confounded**: the loop inherits 3T tokens of pretraining, the baseline does not | Sec. 3.4 (me) |
| ALBERT, Lan et al., ICLR 2020 *(mem)* ([arXiv 1909.11942](https://arxiv.org/abs/1909.11942)) | BERT-base shape | **same width, not same parameters**: all-shared (12M) 80.1 vs not-shared (89M) 81.6 average at E = 128 (Table 4). Sharing costs 1.5-2.5 points at equal width | agent |

### 4.2 Equal inference FLOPs or effective depth (the plain net is deeper and has more parameters)

| work | scale, task | loop vs plain, same FLOPs | where |
|---|---|---|---|
| Saunshi et al. 2025 | as above; 12 x 2 vs 24 layers | ppl 7.90 vs 7.40; closed-book 9.3 vs 11.2; open-book 30.8 vs 33.9 (**loop worse**); math 34.3 vs 29.3; reasoning primitives 51.2 vs 47.5 (**loop better**). A "middle loop" (4 unique, 4 looped x 4, 4 unique; 12x params, 24x FLOPs) gets primitives 56.5 and closed-book 11.0 | Table 3 (me) |
| Schwarzschild et al. 2021b | MLPs, ConvNets, ResNets on CIFAR-10, SVHN, EMNIST; mazes | same effective depth: recurrent and FF curves track each other closely (Fig. 2); a 12M recurrent ResNet ~ a 31M 15-layer FF ResNet on CIFAR-10 (Sec. 3). Mazes, depth 8/12/16/20: 75.07/90.41/94.70/95.19 vs 75.59/90.58/93.84/95.00 (Table 2): **tie** | me / agent |
| bViT, 2026 | ImageNet ViTs | S 0.681 vs 0.782; B 0.779 vs 0.789; L 0.805 vs 0.808: **loop worse, much worse when narrow** | Table 1 (agent) |
| Gruszczynski et al. 2026 | CIFAR-100, small ViT | ViT better at matched FLOPs | Fig. 2 caption (agent) |
| Takase & Kiyono 2021 | WMT16 En-De | 6 unique layers x 18 (61M, speed x0.98) 27.31 vs 18 untied layers (149M, x0.96) 26.94: **loop better** | Table 1 (agent) |
| Koishekenov et al. 2025 (ETD) | OLMo-2 1B, math average | at 28 layer-passes: ETD 29.62 vs a FLOP-matched alternative loop 29.27 | Table 4 (agent) |
| Kapl et al. 2026 | SmolLM 360M, 1.7B | iso-inference: looped models trail the full baseline on knowledge and general language modelling, and exceed it on reasoning primitives when they keep about 50% of the unique parameters | Sec. 3 (me) |
| Marchenko et al. 2026, conversion | looped Qwen3-1.7B (2 passes) vs Qwen3-4B-Base (22% more FLOPs) | loop worse on every benchmark, e.g. GSM8K 70.96 vs 82.87 | Table 3 (me) |
| Schwarzschild et al. 2021a | prefix sums trained at 32 bits, tested at 40, depth 40/44/48 | recurrent 24.96/31.02/35.22 vs FF 22.17/24.78/22.79 (Table 1): **loop better when extrapolating** | agent |

### 4.3 Equal training compute, and equal extra training for a converted net

| work | setting | result | where |
|---|---|---|---|
| Schwethelm et al. 2026 | from-scratch LMs, iso-depth sweep | looping raises validation loss at matched training compute; a 410M looped model matches a 580M plain one but pays the training cost of a 1B one (abstract); one recurrence is worth phi = 0.46 in their scaling law | agent |
| McLeish et al. 2025 | TinyLlama / OLMo / Llama 1B converted, 50B math tokens; parent post-trained on the same data | at the same training FLOP budget, the recurrent models (fewer parameters) reach higher math accuracy than the non-recurrent parent (Sec. 4.3; Figs. 5-6, numbers in figures). Table 1 (TinyLlama, a separate 52B-token data-mix run, two-phase, trained at mean 4 passes): GSM8K 26.5 (1 pass) / 51.2 (32 passes) vs parent 45.2; MATH 9.7 / 14.2 vs 12.8; Arc-C 31.6 / 37.7 vs 36.5; MMLU 36.2 / 44.8 vs 44.4. At 32 passes it uses far more inference FLOPs than the parent | me |
| Marchenko et al. 2026 | looped Qwen3-1.7B vs the same checkpoint continued on identical data and steps | better on 9 of 11 benchmarks (curated mix) and 8 of 8 (web mix). Clear gains only on the curated mix: GSM8K 66.64 -> 70.96, MMLU-Pro 30.76 -> 34.52, MATH 51.14 -> 53.34; other gains within about two points (Table 3, Sec. 5.3). Training compute **not** matched: at equal training compute the dense baseline could have seen about 4x the tokens (Sec. 6) | me |
| Koishekenov et al. 2025 | OLMo-2 1B, same mid-training for both | GSM8K 44.05 -> 56.56 at k = 5; MATH 4.57 -> 6.22 at k = 3 but 4.33 at k = 5 (Table 3) | agent |
| Bae et al. 2024 | Gemma 2B, 60B tokens with distillation | relaxed recursive with rank-512 LoRA 58.4% vs the original 3T-token model 58.6% (Sec. 3.3) | me |
| Mixture-of-Recursions, Bae et al. 2025 ([arXiv 2507.10524](https://arxiv.org/abs/2507.10524)) | from scratch, 16.5e18 training FLOPs | MoR 167M average 43.1 vs vanilla 315M 42.3 (Table 3) *(summary, unconfirmed)* | agent |
| ALBERT 2020 | equal wall-clock | ALBERT-xxlarge (235M) 88.7 after 32 h vs BERT-large (334M) 87.2 after 34 h (Table 6); the shapes differ (ALBERT-xxlarge is much wider) | agent |

**Reading.** Three regimes, consistent across papers:
1. **Equal parameters**: loops usually win, because they buy depth with no new weights.
2. **Equal inference FLOPs**: a tie or a loss on memorisation, perplexity and ordinary classification;
   a win only on reasoning or iteration-heavy tasks. On image classification, recurrence imitates depth
   (Schwarzschild 2021b) but narrow weight-tied nets lose badly (bViT-S).
3. **Equal training compute**: loops lose on LM loss (Schwethelm). The positive conversion results
   (McLeish, Marchenko, ETD) are for math and reasoning benchmarks, with gains of a few points over a
   same-data baseline.
No paper found reports a gain on ordinary classification at equal FLOPs from a looped or fed-back
version of a trained net. Feedback added to frozen CNNs (Predify, ISFS, dasNet) or trained jointly with a
ViT (AbSViT) changes clean accuracy by about -2 to +1.6 points and mostly helps robustness, at about 2x
or more compute.

## 5. Q4: Tasks that need iteration; more passes at test than in training

**Where loops clearly help.** Every large gain is on a task with an iterative solution:
- Bansal et al. 2022 (me, Tables 3-5; trained with 30 iterations; peak accuracy over test iterations):
  prefix sums trained on 32 bits, tested on 48 bits: FF 27.15 +/- 2.56, recurrent without recall 94.61,
  with recall 99.97. Tested on 512 bits: FF 0.00, recurrent without recall 0.00 (alpha = 0) or 11.26
  (alpha = 1), with recall 96.19 (alpha = 0) or 97.12 (alpha = 1). Mazes trained on 9 x 9, tested 59 x 59:
  FF 0.00, without recall 0.00, with recall 82.72 +/- 15.14 (alpha = 0) or 97.30 +/- 0.68 (alpha = 0.01).
  Chess: FF 61.17, recall 82.69. **Recall (input injection) is what makes extrapolation work.**
- Anil et al. 2022: path-independent loops improve monotonically with test iterations; others degrade.
- TRM (agent): tiny recursive nets beat larger models on Sudoku-Extreme (87.4% vs 55.0%, Table 1).
- Parity: ACT cuts in-distribution error from about 40% to below 5% (Graves Sec. 3.1); on longer test
  inputs than in training, PonderNet is nearly perfect while ACT is at chance (Banino, figure only) (agent).
- Length generalisation and arithmetic: Fan et al. 2025, McLeish et al. 2024 *(abstract)*.
- Reasoning primitives in LMs: Saunshi Table 3; Kapl Fig. 6.

**Ordinary classification.** Recurrence behaves like depth, no more (Schwarzschild 2021b, Fig. 2). Feedback
CNNs show modest clean gains with unmatched baselines (Zamir Table 4; Wen et al. abstract) or small
losses with robustness gains (Predify).

**More passes at test than in training.**
- Helps or holds: trained with recall and progressive loss (Bansal: 74% of 201 x 201 mazes solved with
  2,000 iterations; of the 100 test mazes, 20 were wrong by one pixel, none by more than seven; Sec. 4 and
  footnote 3); trained with sampled pass counts
  (Geiping, McLeish); Liao & Poggio (a very small gain, Fig. 5A); Jastrzebski (slight, with scaling).
- Hurts, mostly in models trained with a fixed pass count and no injection: Crossroads bViT 0.658 ->
  0.029 (Table 2); Ouro MMLU 67.45 at 4 passes -> 64.49 at 8 *(summary, unconfirmed)*; Kapl Sec. 4;
  overthinking in Bansal (Fig. 6: only models with recall avoid it) and in Think-at-Hard *(abstract)*.

## 6. Q5: Design choices that matter

- **Input injection (keep u or x in reach of every pass).** The strongest single factor for
  extrapolation (Bansal Tables 3-4 above). Weight tying plus injection is needed for path independence
  (Anil Sec. 4.1). In a converted net, the full decoder looped without re-injection made later passes
  worse; one learned scalar w e + (1 - w) h, initialised at w = 0.99, made them better (Marchenko
  Sec. 4.1, Fig. 9). A learned per-step projection failed there: its gate switched off the middle pass
  (same section). McLeish: an additive adapter gave higher training loss but about the same evaluation
  accuracy as the concatenation adapter (Fig. 14). Pass-through injection did not train in Schwethelm
  (Table 5) *(summary, unconfirmed)*. Counter-example: CORnet-S discards the area input after step 1.
  In the SPEC, `add`, `lin` and `mlp` inject u; `rep` does not.
- **Start as the trained function (zero or closed gate).** Flamingo (tanh gate at 0; without it,
  training was unstable), LLaMA Pro (zero output projections), ControlNet, ReZero, dasNet (gates
  start at 1), ISFS (all-ones first mask), Marchenko (w = 0.99). One counterpoint: Bae et al. found SVD
  initialisation of per-pass LoRA better than zero initialisation by up to 6.5 points (Sec. 3.5, Fig.
  6c): starting near useful weights can beat starting exactly at the old function. The SPEC's
  zero-path start (`THEORY.md` section 2) follows the majority practice.
- **Which layers.** Without training: middle windows, about 4 layers, not the first layers, never the
  whole net (Chen Sec. 3.2, G.3; Lys IV-B; Sun Fig. 2; Lad). Small models: the safe window starts
  earlier (Chen). With training: McLeish keeps early layers as prelude and later layers as loop and coda
  (Fig. 12); ETD picks 4 of 16 layers by angular distance; Saunshi's middle loop beats a full loop on
  primitives (56.5 vs 51.2, Table 3); Kapl: fully looped models are less robust to layer swaps than ones
  with unique first and last layers (Fig. 5). In CNNs, loops stay inside a stage of equal shape
  (Schwarzschild 2021b, Jastrzebski, Liao & Poggio).
- **Normalisation.** Use separate BN statistics per pass (Schwarzschild 2021b Sec. 3.1; Jastrzebski:
  unsharing the BN statistics matters most, Fig. 9; CORnet-S). Lys et al. found pre-norm Llama responds
  less reliably to loops than Gemma with pre + post norm, and attribute it to the norm placement
  (Sec. III-A, IV-C, V). Sandwich norm fixed collapse in Geiping (Sec. 4.3). A final LayerNorm prevents
  DEQ divergence (Bai 2021 Sec. 3.3). The SPEC's MLPs have no normalisation, so watch for growth of
  |z_t| with t (the representation explosion of Jastrzebski, abstract).
- **Damping.** z <- z + (1/K)(B(z) - z) (Chen) or averaging over passes (Lys) for zero-shot loops; a
  state-subtracted update dz/dt = F(z) - z gave 0.1 to 4 points on CIFAR-100 (Crossroads Table 1). Higher-
  order solvers did not help (Chen G.4; Crossroads: RK4 diverged in one setting).
- **Gradient through the loop.** Full backprop through the last recursion beat a 1-step gradient, 87.4 vs
  56.5 on Sudoku (TRM Table 1). Truncation to the last 8 passes is standard at scale (Geiping, McLeish)
  but lowered the value of a recurrence from phi = 0.46 to 0.38 although validation loss went down
  (Schwethelm abstract). Progressive loss = truncated BPTT with a random start (Bansal Alg. 1). At toy
  scale, full BPTT is cheap; truncation is an optional ablation.
- **Pass count in training.** Fixed counts do not extrapolate (section 5). Sampled counts (Geiping) or a
  curriculum from 1 upward (McLeish Fig. 3) help at scale. A loss at every pass (Zamir Eq. 4; TRM deep
  supervision) is common; Crossroads found deep supervision did not raise accuracy.
- **Stability.** Loss spikes at 8 passes (Ouro Sec. 4.3); AdamW went to NaN where Muon did not (McLeish
  Fig. 4); DEQ solver steps grow over training (Bai 2021). Count divergences, as the SPEC does.

## 7. Q6: Controls and pitfalls named or visible in these papers

1. **Equal-parameter baseline without the same starting point.** Bae et al.'s reduced-size baseline is
   trained from scratch on the same recipe (Sec. 3.2) while the loop inherits pretraining.
   The fix: give every arm the same trained start (the SPEC's `ft-noloop`, `ft-adapter` do).
2. **Extra training steps.** A converted loop gets extra training; the plain net must get the same data
   and steps (Marchenko Sec. 5.1.2 and 5.3: same data, same number of steps;
   ETD; Bae's full-size uptrained baseline; TransformerFAM).
3. **New parameters, not the loop.** Marchenko's looped model also untied its output head (+311M); they
   checked that after one pass the same weights are level with or below the baseline on most
   benchmarks (Table 22). The SPEC's `ft-adapter` is this control.
4. **Training compute.** Matching tokens is not matching compute (Marchenko Sec. 6; Schwethelm Sec.
   3.2: their plain reference matches loss at the same data, not the same compute). Geiping's
   non-recurrent baseline saw 180B tokens vs 800B (Sec. 4.2). Count the training FLOPs of loops; with
   truncated backprop McLeish uses (6 N1 + 2 N2) D (Sec. 3).
5. **Parameters, depth and FLOPs move together.** Schwethelm's iso-depth design separates them; report
   all three for every arm, including the injection or path FLOPs (Schwethelm: r/120 overhead).
6. **How the equal-parameter plain net is built matters.** Spoerer's two controls (more features vs
   bigger kernels) differ by 39 points on heavy debris *(summary, unconfirmed)*. Use more than one shape, or a
   frontier.
7. **Selection on test data.** CORnet picked the epoch by benchmark score (Sec. 4.2); Crossroads reports
   the mean of each run's best test accuracy; Lys chose the loop window on WinoGrande and also report
   WinoGrande; Chen's position search overfit their 16-task screen (G.5) and their Table 17 lists positive cells only;
   CoLa's search uses gold answers; Bansal report the **peak** accuracy over test iterations (Tables 3-5),
   i.e. T chosen on test. Pick (i, j), T and any exit rule on validation data.
8. **Unequal training.** Liao & Poggio trained 60 epochs vs 200 for the compared ResNets (Table 1
   caption); several papers copy baselines from other papers (PonderNet, CORnet).
9. **Seeds and error bars.** Marchenko used one seed; Jastrzebski's Table 1 has no spread; Lys's gains sit
   inside their error bars. Saunshi picked the best seed rather than the mean *(summary, unconfirmed)*.
10. **An untrained-loop control exists in two forms.** (a) Run the trained loop path without training
    (naive frozen loops: Lys IV-A, Chen G.1, Kapl Fig. 6). (b) Replace the loop's effect by noise of the
    same size (Lys Table I). Form (b) separates "this loop" from "any perturbation".

## 8. What a fair small experiment needs
Mapped onto `SPEC.md`. Most of it is already in the pre-registration. Items marked **add** are suggested
by the sources and are not in the SPEC as I read it.

1. **Zero-shot loops (T1.1).** Expect HURTS in nearly all cells, worst for early i and wide windows, less
   for `res64` (sections 3, 6). Report every cell, as planned. **Add, cheap:** (a) a damped or averaged
   zero-shot variant for `res64` (Chen's 1/K step, Lys's running average), because that is the published
   way to make zero-shot loops help; (b) a matched-noise control (replace z_T - z_1 by noise of the same
   norm), to tell "this loop hurts" from "any change hurts"; (c) record |z_t| for each t to catch the
   explosion Jastrzebski reports.
2. **Fine-tuning with the loop (T1.2-T1.3).** The controls the sources demand are all present: same steps
   without a loop (`ft-noloop`), same new parameters without a loop (`ft-adapter`), same MACs untied
   (`ft-deeper`), and a frozen random path (`ft-loop-random`). The literature predicts small or no gains on
   ordinary classification (HT2 FAILS or UNCLEAR is consistent with Marchenko, McLeish, ETD gaining only on
   reasoning tasks). **Add:** after training, report the learned alpha or path norm. Marchenko saw a learned
   projection switch the middle pass off; a loop that learns to switch itself off is not a loop.
3. **From scratch (T2).** The four plain controls match the three regimes of section 4. The literature
   predicts: loop > `sc-plain-same` (equal parameters), loop <= `sc-plain-flop` (equal MACs), loop <
   `sc-plain-train` (equal training compute) on the standard tasks. bViT suggests the gap to the
   MAC-matched net grows at small width, so `mlp32` may differ from `mlp64`. Schwarzschild 2021b found MLP
   accuracy is not monotone in depth on CIFAR-10, so `sc-plain-flop` may not beat `sc-plain-param`.
4. **Capacity (T2.4).** The sources predict memorisation tracks unique parameters, not passes (Saunshi
   closed-book QA; Kapl knowledge; Ouro's estimate of about 2 bits per parameter for looped and plain
   models). No direct random-label test with loops was found, so HT7 would be a new small measurement.
5. **A task that needs iteration (T3).** This is where the literature expects loops to win (section 5).
   Two cautions from Bansal: `rep` without injection should fail to extrapolate, and accuracy can fall
   with too many passes ("overthinking"). **Add:** report accuracy for T beyond K + c, not only at K + c,
   to show overthinking if it happens; choose c on validation (the SPEC does), not the test peak as
   Bansal's tables do.
6. **CNN (T3.3).** Keep loops inside layers of equal shape. The SPEC's CNN has no BN; if BN is added,
   give each pass its own BN statistics (section 6).
7. **Training detail.** Full BPTT through all passes is cheap here and avoids the truncation effects
   above. Count divergences (the SPEC does). Use the same optimiser grid for every arm (the SPEC does).
8. **Reporting.** Parameters, inference MACs including the path, and training MACs for every arm; ten
   seeds with paired confidence intervals; test read once. This is stricter than most papers above.

## 9. Notes on `THEORY.md` section 6 *(mem)* citations
Checked against the pages above. All named works exist with the stated first authors and roughly the
stated years: Dehghani et al. (arXiv 2018), Lan et al. (ALBERT), Giannou et al. 2023, Yang et al. (ICLR
2024 per arXiv), Geiping et al. 2025, Schwarzschild et al. 2021, Bansal et al. 2022, Bai et al. 2019,
Graves 2016, Banino et al. 2021, Zamir et al. 2017, Liao & Poggio 2016, Kubilius et al. 2019, Bae et al.
(arXiv Oct 2024). Liang & Hu 2015 was not opened (HTTP 403). Two corrections:
1. `THEORY.md` section 3 names Schwarzschild et al. 2021 for input injection. The reader agent found no
   input injection in that paper. "Recall" (concatenating x every iteration) was introduced by Bansal et
   al. 2022 (Sec. 3.1). DEQs do pass x every iteration (Bai et al. 2019, Eq. 3).
2. Section 6's "repeating layers of trained LLMs" now has sources: Sun et al. 2024, Lad et al. 2024, Lys
   et al. 2026, Chen et al. 2026 (no training); SOLAR and LLaMA Pro (copies, then training). Montufar et
   al. 2014 and Net2Net were not checked here (Net2Net was confirmed in
   `../partition_gradient/LITERATURE_CHECK.md`, Appendix A).

## 10. Limits of this review
- **Reading depth.** I read the closest works myself (listed at the top). For the rest, reader agents saw
  about the first 40k characters of each page verbatim and a machine summary of the rest; numbers from the
  summary are marked. Several tables quoted by agents could not be checked against figures that have no
  numbers in the text.
- **Coverage.** Searches were arXiv-centred and in English. Not read beyond the abstract: Fan et al.,
  Yang et al., Giannou et al., McLeish et al. 2024, MoEUT, HRM, the Feedback Transformer ([arXiv
  2002.09402](https://arxiv.org/abs/2002.09402)), Linsley et al., Nayebi et al., the PCN papers, Recurloop
  ([arXiv 2612.03907](https://arxiv.org/abs/2612.03907)), Loopback ([arXiv 2611.07226](https://arxiv.org/abs/2611.07226)),
  Hidden-Fold Networks ([arXiv 2111.12330](https://arxiv.org/abs/2111.12330)). Not read at all: Liang & Hu
  2015 (blocked), Kietzmann et al. 2019, Maniquet et al. 2024 (CCN; a search snippet
  says recurrent nets did as well as size-matched unrolled feed-forward nets), the ARC Prize analysis of HRM.
- **Scale.** Almost all controlled comparisons are on LLMs of 0.3-30B parameters or ImageNet models. The
  only small-MLP evidence is Schwarzschild et al. 2021b (trained from scratch) and Chen et al.'s Fig. 2
  toy MLP (zero-shot). Transfer to 5 x 64 MLPs is an assumption.
- **Moving targets.** Ten of the closest works are 2025-2026 preprints; numbers and versions may change.
- **Nothing here tests anything.** The review says what is published, not what the T-series will find.
