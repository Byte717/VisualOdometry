# Literature check: seed + low-rank update, compression in the K-FAC metric (E6a, E6c, E6d)

2026-12-24. Read-only check against primary sources, done because `REPORT.md` section 7 asked for one
before any GPU-scale plan. No model was run, nothing was downloaded except web pages, no existing file
was edited. Web search was allowed in this session; the toy exploration itself had no internet, so
every citation in `THEORY.md` was from memory.

**How the sources were read.** Papers were opened as arXiv HTML or ar5iv pages.
- **me** = I extracted the section text and equations from the page myself. Done for the closest works:
  KFAC-SVD / LEMS (Sec. 3 to 5.2 and 6), GFWSVD v1 (Sec. 3.2 to 3.3, Theorem 1), Schuessler et al. 2020
  (Sec. 1, 2, 4, Fig. 1 and 5 captions), and the IO-SVD abstract.
- **agent** = a reader agent opened the page. Long pages came back as a verbatim part (typically the
  first 25 to 50%: abstract, method, first results) plus a machine summary of the rest. Claims that rest
  on the summary part are marked *(summary, unconfirmed)*.
- *(abstract)* or *(secondary)* = only the abstract page or a search snippet / third-party description.
Nothing below is from memory unless marked *(mem)*.

## 0. Verdict

| idea | verdict | closest published work | what may still be new |
|---|---|---|---|
| 1. Store the random start as a seed plus a low-rank (or sparse) copy of Delta W = W_T - W_0, post hoc | **partly known; the core observation is published** | **Schuessler et al., NeurIPS 2020, Sec. 4 and Fig. 5(b)**: an LSTM trained from a random init, then "keep W_0, truncate Delta W" reaches final training accuracy at rank 10, while truncating W needs more than half of the 256 ranks (exactly E6a's comparison, as analysis, not as storage). Seed costs nothing: Li et al. 2018 Sec. 3.1. Storing a fine-tuned model as base + low-rank residual with layer-wise rank allocation: ERE (Ryu et al. 2023); Delta-CoMe (2024). Sparse delta: TIES trim, LT-SFT. Seed + trained low-dim object: PRANC, SupSup, LottaLoRA (= E6f's `lora-scratch`) | only the storage framing for nets trained **from scratch** (seed + post-hoc truncated SVD of W_T - W_0, compared at equal stored values) was not found. It is a small step, and E6f shows that at toy scale it loses to training a small net |
| 2. Truncate W in the metric S_g^1/2 (.) S_h^1/2 and allocate rank greedily across layers | **known** | same closed form W' = S_g^-1/2 [S_g^1/2 W S_h^1/2]_r S_h^-1/2: GFWSVD (Chekalina et al. 2025, Thm 1); KFAC-SVD (Thoma et al., ICML 2026, Eq. 3-4, with E6c's own per-example K-FAC moments in Eq. 8-9); FACTS and WCA (2026). Two-sided metric + global greedy pruning of whitened components by a loss estimate: IO-SVD (2026). Global allocation by a loss proxy: Zhang et al. 2015 (greedy, same shape as E6d's rule), EigenDamage 2019, LLM Surgeon 2024, SVD-LLM V2 2025, LEMS 2026. Statistical root: generalized least-squares matrix decomposition (Allen et al. 2014) | nothing in the method; E6c and E6d re-derived it at toy scale. LEMS reports that spectral-energy allocators like E6d's are uncalibrated and beaten by an error-model allocator |
| 3. Both together: base (seed or pretrained) + low-rank Delta W truncated in the K-FAC metric, greedy allocation | **apparently new only as an exact combination; each half is published** | D^2-MoE (ICML 2025): deltas of MoE experts from a shared base, truncated after **input-side** whitening (the one-sided version). ERE: global rank allocation for deltas, plain SVD. KFAC-SVD, GFWSVD, IO-SVD: two-sided metric, applied to W only | the two-sided (input and output-gradient) truncation of a delta and the seed-as-base storage format. Mathematically it is KFAC-SVD with W replaced by W - W_base (same closed form, same derivation), so a novelty claim would be weak; any value would be empirical |

## 1. What exactly was tested (so the comparison is exact)
From `SPEC_E6.md` and `code/e6c_kfac.py`, `code/e6d_alloc.py`:
- Per linear layer z = W h (W is m x n): S_h = mean h h^T and S_g = mean delta delta^T, with delta the
  per-example gradient of the training loss at the layer output (true labels, i.e. the empirical-Fisher
  side), recorded over the last 30% of training steps. Damping: + 0.01 x mean eigenvalue x I before the
  square root.
- `kfac`: W' = B^-1 [B W A]_r A^-1, A = S_h^1/2, B = S_g^1/2. `seed+kfac-dW`: W_0 (from its seed) + the
  same truncation of Delta W = W_T - W_0.
- `kfac-greedy` (E6d): one global list of the singular components of B Delta W A over all layers, taken in
  order of sigma^2 / (m + n) (squared whitened singular value per stored number) until the stored-value
  budget is used.
- No fine-tuning after compression; MLPs of 5 x 64 units; toy tasks; CPU.

## 2. Idea 1: seed of the random start + compact copy of the update

| work | link | what is stored, relative to what | when the compact form is chosen | protocol, headline | where | read |
|---|---|---|---|---|---|---|
| Schuessler, Mastrogiuseppe, Dubreuil, Ostojic, Barak, *The interplay between randomness and structure during learning in RNNs*, NeurIPS 2020 (oral) | [arXiv 2006.11036](https://arxiv.org/abs/2006.11036) | analysis, not storage: W = W_0 + Delta W; Delta W of unconstrained training is low rank although W_0 is full rank | **post hoc**: truncate Delta W to rank R and keep W_0, versus truncate W | RNNs (N = 256, tanh) on 3 neuroscience tasks: loss after truncating Delta W to rank R (Fig. 1 j-l). Two-layer LSTM, movie-review sentiment: keeping W_0 and truncating Delta W to rank 10 reaches the final training accuracy; truncating W needs more than half of the rank (Fig. 5b). Explains why in a linear RNN (Sec. 3) | Sec. 1, 2, 4; Fig. 1, 5 | me, Sec. 1, 2, 4 and captions verbatim |
| Li, Farkhoor, Liu, Yosinski, *Measuring the Intrinsic Dimension of Objective Landscapes*, ICLR 2018 | [arXiv 1804.08838](https://arxiv.org/abs/1804.08838) | theta = theta_0 + P theta_d: theta_0 random init and P random projection, both from seeds; only theta_d (d numbers) is learned and stored | trained in the subspace **from the start** (theta_d starts at 0) | MNIST FC (D = 199,210, d_int90 about 750): about 260x smaller (793 kB to 3.2 kB); MNIST LeNet about 150x | Eq. 2, Sec. 2.1; compression stated in Sec. 3.1, which contrasts itself with post-hoc compression | agent, full text verbatim |
| Aghajanyan, Zettlemoyer, Gupta, *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*, ACL 2021 | [arXiv 2012.13255](https://arxiv.org/abs/2012.13255) | same form with theta_0 = **pretrained** weights; task stored as theta_d + seed | trained in the subspace from the start | RoBERTa-Large reaches 90% of full MRPC performance with d = 207 (Table 1) | Eq. 1, Sec. 3; storage Sec. 5 | agent, full text verbatim |
| Ryu, Seo, Yoo, *Efficient Storage of Fine-Tuned Models via Low-Rank Approximation of Weight Residuals* (ERE), arXiv 2023 | [arXiv 2305.18425](https://arxiv.org/abs/2305.18425) | fine-tuned model as pretrained base + low-rank residual (plain SVD), optionally quantised | post hoc | residuals have lower effective rank than base weights; global rank allocation under a parameter budget from a fitted log-linear tail-energy model, solved by Lagrangian + binary search, blended toward uniform (alpha = 0.5) (Sec. 4.1-4.2, Alg. 1). RoBERTa-L GLUE (Table 1), diffusion / StyleGAN (Table 2), Dolly 3B/7B (Table 3) | Sec. 4 | agent, full HTML (long-page truncation possible) |
| *Delta-CoMe*, NeurIPS 2024 (authors not checked) | [arXiv 2406.08903](https://arxiv.org/abs/2406.08903) | SVD of the **fine-tuning delta**; singular vectors quantised with GPTQ (input-aware quantisation, not input-aware truncation), more bits for larger singular values, the smallest dropped | post hoc | 8+3+2-bit split by singular-value index, same in every layer (Table 2, Eq. 6, App. B, D); Llama-2/3, Mistral, CodeLlama, Llava; compares with low-rank and low-bit delta baselines *(abstract)* | Eq. 3-6 | agent, full HTML |
| Yadav et al., *TIES-Merging*, NeurIPS 2023; Ansell et al., *Composable Sparse Fine-Tuning* (LT-SFT), ACL 2022 | [arXiv 2306.01708](https://arxiv.org/abs/2306.01708), [arXiv 2110.07560](https://arxiv.org/abs/2110.07560) | TIES "trim": keep the largest-magnitude entries of a task vector (magnitude pruning of a fine-tuning delta). LT-SFT: keep the entries that moved most in full fine-tuning, re-tune only those | post hoc (TIES); select then re-train (LT-SFT) | merging and cross-lingual transfer, not storage | abstracts | *(abstract / secondary)* |
| Nooralinejad, Abbasi, Kolouri, Pirsiavash, *PRANC*, ICCV 2023 | [arXiv 2206.08464](https://arxiv.org/abs/2206.08464) | theta = sum_j alpha_j theta_j over k seeded random basis nets; **no theta_0 term**; seed + alpha stored (BatchNorm kept) | trained in the subspace from the start. Post-hoc regression of a trained net onto the basis gives chance accuracy (AlexNet C10 10.0% vs 84.8%, Table 5, Sec. 5.5) | ResNet-20 C10 with 10,000 coefficients 81.5% vs 88.9% full (Table 1); no SVD baseline | Sec. 3, Tables 1, 4, 5 | agent, full text verbatim |
| Koohpayegani et al., *NOLA*, ICLR 2024 | [arXiv 2310.02556](https://arxiv.org/abs/2310.02556) | LoRA factors A, B each a linear combination of seeded random matrices; base = **pretrained** W | trained from the start | GPT-2 L E2E: NOLA 0.036M parameters 70.1 BLEU vs LoRA r = 4 0.77M 70.4 (Table 1) | Eq. 1-2, Sec. 2 | agent, verbatim to Sec. 3.4 |
| Hazan, Zhang, Hartl, Levin, *A Little Rank Goes a Long Way: Random Scaffolds with LoRA Adapters Are All You Need* (LottaLoRA), arXiv 2026 | [arXiv 2604.08749](https://arxiv.org/abs/2604.08749) | frozen seeded random W (scaled by a learned beta) + trained LoRA B A; stores seed + factors | **trained from scratch** (E6f's `lora-scratch` arm plus beta) | 9 benchmarks up to 900M-parameter Transformers, 96-100% of full training with 0.5-40% of the parameters *(abstract)*; no equal-storage small dense model seen in the part read | Eq. 1, Sec. 3 ("seed-based reconstruction") | agent, verbatim about 20%; numbers *(abstract / summary, unconfirmed)* |
| Zhou, Lan, Liu, Yosinski, *Deconstructing Lottery Tickets*, NeurIPS 2019; Wortsman et al., *Supermasks in Superposition*, NeurIPS 2020 | [arXiv 1905.01067](https://arxiv.org/abs/1905.01067), [arXiv 2006.14769](https://arxiv.org/abs/2006.14769) | binary mask on the untrained random init; Zhou: one sentence notes mask + seed reconstructs the net, no sizes (Sec. 5, after Fig. 7). SupSup: seed + one sparse mask per task (Sec. 3.2, Sec. 4.1 "Computation") | masks learned or chosen; weights never trained | Zhou: learned masks on untrained weights, MNIST FC 95.3%, CIFAR Conv6 65.3% (Table 1); mask criteria incl. movement abs(w_f - w_i) (Sec. 2) | as given | agent, main text verbatim |
| Konečný et al., *Federated Learning: Strategies for Improving Communication Efficiency*, 2016 | [arXiv 1610.05492](https://arxiv.org/abs/1610.05492) | update H = W_client - W_global each round: low rank A B with A random from a seed (only B trained), or values on a seeded random mask; or sketched (subsampled, quantised, rotated) | structured: during local training; sketched: post hoc | random mask beats low-rank structured updates (Fig. 1); sketching to 6.25% + 2 bits costs little (Fig. 3) | Sec. 1-4 | agent, full text verbatim |
| Lialin et al., *ReLoRA: High-Rank Training Through Low-Rank Updates* | [arXiv 2307.05695](https://arxiv.org/abs/2307.05695) | Delta W as a sum of periodically merged low-rank updates, from a **full-rank warm start** (5k steps) | train time | 60M-1.3B LMs on C4: ReLoRA 17.27 vs full 16.83 perplexity at 1.3B (Table 2); without warm start 29.77 vs 25.04 at 130M (Table 6). Figs. 3-4: Delta W of full-rank training from the warm start is far from low rank | Sec. 2-4 | agent, main text verbatim; venue unconfirmed |

**Reading.** E6a's central comparison (keep the random W_0, truncate only Delta W, versus truncate W) was
published by Schuessler et al. in 2020 for RNNs and an LSTM, with the same direction and a larger gap
(rank 10 vs more than 128 of 256). That the random start costs nothing to store if it comes from a seed is
stated outright by Li et al. 2018 (Sec. 3.1). Storing a model as a known base plus a low-rank residual, with
rank allocated across layers, is ERE (2023) for fine-tuned models. What I did not find is the combination
as a storage format for nets trained from scratch, with equal-storage comparisons. Two facts bear on it:
PRANC's post-hoc projection onto a *random* subspace fails (Table 5), so the subspace must come from
Delta W itself, as in E6a and Schuessler et al.; and ReLoRA's Figs. 3-4 suggest that the Delta W of long
full-rank pretraining is not low rank. So the E6a margin may shrink when |Delta W| / |W_0| is large (the E6
reviewer flagged the same dependence; not measured).

## 3. Idea 2: truncation in the Kronecker (K-FAC) metric and greedy rank allocation

### 3.1 The truncation itself

| work | link | metric and closed form | how the two factors are estimated | allocation across layers | protocol, headline | where | read |
|---|---|---|---|---|---|---|---|
| Thoma et al., *Advancing SVD-based LLM Compression via Layer-Wise Error Model Search* (KFAC-SVD + LEMS), ICML 2026 (PMLR 306) | [arXiv 2610.32878](https://arxiv.org/abs/2610.32878), code [lems-svd/lems](https://github.com/lems-svd/lems) | Eq. 3: minimise the norm of G^1/2 (W - W') A^1/2 over rank r; Eq. 4: W' = G^-1/2 U_r S_r V_r^T A^-1/2 from the SVD of G^1/2 W A^1/2. States that G = I gives SVD-LLM | **K-FAC, per token**: G = mean delta delta^T, A = mean x x^T over N tokens (Eq. 8-9). This is E6c's estimator (per example instead of per token). Argues GFWSVD's per-sequence estimator has rank at most k and collapses spectrally (Eq. 6-7) | **LEMS**: integer program over a calibrated layer-wise error model with a depth bias (Sec. 4.2); argues that spectral-energy proxies are uncalibrated and that errors are not additive across depth | Mistral-7B, Llama 3-8B, Qwen3-8B; WikiText2 / C4 / PTB perplexity, 6 zero-shot tasks; 256 x 2048-token calibration sequences. At 0.8 of parameters kept, Llama 3-8B WikiText2 perplexity: uniform 10.61, greedy MRCS 10.54, SVD-LLMv2 allocation 10.61, LEMS 8.04 (Table 1). KFAC-SVD vs FWSVD, ASVD, SVD-LLM, SVD-LLMv2, Dobi-SVD, GFWSVD: lowest perplexity in most settings; GFWSVD degrades badly (Table 2, Sec. 5.2) | Sec. 3, 4.1, 4.2, 5 | me, Sec. 3 to 5.2 and 6 verbatim |
| Chekalina et al., *Generalized Fisher-Weighted SVD* (GFWSVD), arXiv 2505.17974 v1 (May 2025) | [arXiv 2505.17974](https://arxiv.org/abs/2505.17974) | Theorem 1, Eq. 7: W_r = L_B^-T [L_B^T W L_A]_r L_A^-1 for Fisher = A (x) B; matrix square roots may replace Cholesky factors (Sec. 3.2); assumes W at an MLE optimum so that Hessian = Fisher | **nearest Kronecker product** fitted to the empirical Fisher of k per-sequence or per-batch weight gradients (rank-1 SVD of a rearranged matrix, Sec. 4) | BERT: uniform rank (Sec. 5.1); LLaMA: importance adapted from ASVD *(summary, unconfirmed)* | BERT-base on GLUE, fine-tune then compress; macro GLUE at rank 100: GFWSVD 0.66, FWSVD 0.56, ASVD 0.46, SVD 0.47 (Table 2, v1) | Sec. 3.2-3.4, 5 | me: Sec. 3.2-3.3 and Thm 1 proof; agent: rest. v2 (July 2026) is retitled, names the method MFF and changes the author list |
| Abbasi, Thrash, Qin, Pirsiavash, Kolouri, *IO-SVD: Input-Output Whitened SVD for Adaptive-Rank LLM Compression*, arXiv May 2026 | [arXiv 2605.15626](https://arxiv.org/abs/2605.15626) | two-sided whitening C^1/2 W R^1/2: R = input second moment, C = output-side curvature J^T H J of a top-K KL loss (Eq. 2-3, 5): close to, but not the same as, the K-FAC output-gradient factor | calibration data | **greedy and global**: whitened singular components scored by a first-order loss estimate, the least sensitive removed under a global budget (Sec. 3.2, Alg. 1-2) | LLaMA, LLaMA-2, OPT, Vicuna, LLaVA; also SVD + 8-bit hybrid | Sec. 3 | me: abstract; agent: Eq. and Alg. numbers (full HTML) |
| *Mind the Approximation: Fisher-Weighted SVD Compression for ViTs* (FACTS), arXiv Sept 2026 | [arXiv 2609.07155](https://arxiv.org/abs/2609.07155) | same whitening B^1/2 W A^1/2, truncate, map back (Sec. 3.1) | compares KFAC-reduce, KFAC-expand, Shampoo-style and GFWSVD estimators: closeness to the empirical Fisher (cosine) does not predict accuracy (Fig. 1c); proposes FACTS | MILP (CoRS) | ViTs and hybrids; +5.8 points top-1 on Swin-B over the best SVD baseline (abstract) | Sec. 1, 3, 4.1 | agent, verbatim about 25% |
| Ge et al., *Whitened-Core Adaptation* (WCA), arXiv 2026 | [arXiv 2605.02829](https://arxiv.org/abs/2605.02829) | Eq. 1: minimise the norm of C_g^1/2 (W - W') C_x^1/2 with ridge C + tau I, tau = 1e-4 tr(C)/dim; closed form as above | separate input and output-gradient second moments from 1,024 downstream examples | common retention ratio | compresses W, then trains a small update on the k x k core; Llama2-7B (Tables 1-2) | Method | agent, verbatim about 40% |
| Hsu et al., *Language Model Compression with Weighted Low-Rank Factorization* (FWSVD), ICLR 2022 | [arXiv 2207.00112](https://arxiv.org/abs/2207.00112) | **one-sided, diagonal**: each input row weighted by its summed diagonal Fisher (Eq. 5-6, Sec. 4) | empirical Fisher of task-loss gradients (Eq. 3) | fixed rank ratio (Sec. 5.2.2) | BERT-base GLUE without fine-tuning: FWSVD 59.4 vs SVD 42.9 average (Table 1) | Sec. 2.2, 4, 5 | agent, verbatim to Sec. 5.5 |
| Yuan et al., *ASVD* (arXiv 2023) | [arXiv 2312.05821](https://arxiv.org/abs/2312.05821) | **one-sided, diagonal**: S_ii = (mean abs activation)^alpha, alpha = 0.5 (Eq. 8); Cholesky variant ASVD+ (Eq. 9) | activations only | perplexity when each layer alone is truncated (Sec. 3.4) | LLaMA 7B, LLaMA-2 7B/13B | Sec. 3.3-3.4 | agent, verbatim to Sec. 4.2 |
| Wang et al., *SVD-LLM* (ICLR 2025) and *SVD-LLM V2* (NAACL 2025) | [arXiv 2403.07378](https://arxiv.org/abs/2403.07378), [arXiv 2503.12340](https://arxiv.org/abs/2503.12340) | **one-sided, full**: whitening by the Cholesky factor of X X^T (input side = E6c's `act` arm); truncation loss equals the dropped singular value (Thm 3.2). V2 replaces Cholesky by two SVDs (Sec. 3.2) | activations only | SVD-LLM uniform; V2 per-matrix ratio from the theoretical truncation loss within groups of one matrix type (Sec. 3.1, Alg. 1) | V2, LLaMA-3 8B at 20%: WikiText2 perplexity 8.01 vs 11.82 for SVD-LLM (Table 2) | as given | agent, verbatim to Sec. 4.1; venues from the citation check |
| Allen, Grosenick, Taylor, *A Generalized Least Squares Matrix Decomposition*, JASA 2014 | [arXiv 1102.3074](https://arxiv.org/abs/1102.3074) | two-sided weighted low rank (generalized PCA); cited by GFWSVD for its Eq. 5 | n/a | n/a | n/a | | *(secondary)* |

### 3.2 Related, but a different subspace or a different compression type
- **EigenDamage** (Wang, Grosse, Fidler, Zhang, ICML 2019, [arXiv 1905.05934](https://arxiv.org/abs/1905.05934)):
  rotates W into the eigenbases of the two K-FAC factors separately (W' = Q_A^T W Q_S, Eq. 15) and prunes
  whole rows / columns there by an OBD / OBS saliency (Alg. 2). The result is a bottleneck (low-rank)
  layer, but the kept subspace is a subset of the two eigenbases, not the truncated SVD of the whitened
  matrix. One global saliency threshold across layers (Alg. 2, Sec. 5.4). Compared with CP decomposition,
  not with a K-FAC-weighted SVD (Sec. 5.4, Fig. 7). VGG19 on CIFAR-10 at 90% pruning: 92.29% (Table 1).
  Agent; section numbers unconfirmed (the HTML rendering is titled "Supplementary Material").
- **The LLM Surgeon** (van der Ouderaa et al., ICLR 2024, [arXiv 2312.17244](https://arxiv.org/abs/2312.17244)):
  structured (rows / columns), 2:4 and unstructured pruning with K-FAC curvature (G output-gradient
  factor, A input factor, Eq. 9-10) and one global threshold across layers (Sec. 3.3). Its low-rank part is
  a first-order correction between pruning shots, not a low-rank compression of W. Agent, verbatim to Sec. 3.4.
- **Optimal Brain Compression** (Frantar, Singh, Alistarh, NeurIPS 2022, [arXiv 2208.11580](https://arxiv.org/abs/2208.11580)):
  layer Hessian 2 X X^T, input side only (Sec. 4); pruning and quantisation, no low rank; non-uniform
  budgets via SPDY dynamic programming (Sec. 2). Agent, verbatim to Sec. 4.
- **Zhang, Zou, He, Sun, *Accelerating Very Deep Convolutional Networks*** (TPAMI 2016, [arXiv 1505.06798](https://arxiv.org/abs/1505.06798)):
  data-aware low rank that reconstructs the layer's output responses (PCA over responses, Eq. 4;
  reduced-rank regression by generalized SVD, Eq. 8; asymmetric version, Eq. 12). **Rank allocation is
  greedy**: maximise the product of kept PCA energies over layers under a complexity budget, removing at
  each step the eigenvalue with the smallest relative energy loss per unit of complexity saved
  (Sec. 3.4, Eq. 13-14). This is the same shape of rule as E6d's sigma^2 / (m + n) greedy, ten years
  earlier. Agent, verbatim to Sec. 3.4.
- Allocators named by LEMS as baselines (not read): MRCS (Azizi et al. 2025; "greedy" in LEMS's words),
  ARS (Gao et al. 2024, gradient based), ATP (Huang et al. 2025).

**Reading.** E6c's `kfac` arm is KFAC-SVD's Eq. 4 with KFAC-SVD's Eq. 9 estimator (per example rather
than per token); the same closed form is GFWSVD's Theorem 1 (May 2025). E6c's `act` arm is SVD-LLM and its
`grad` arm is the output side alone. E6d's `kfac-greedy` is the IO-SVD / Zhang et al. kind of global greedy
rule, with sigma^2 / (m + n) as the score instead of a first-order loss estimate. What E6 adds is only a
toy-scale measurement: the output-gradient side helps on some tasks and not others (E6c), in line with
FACTS's finding that the choice of Kronecker estimator matters.

## 4. Idea 3: the combination
**The math is not new.** Replacing W_T by W_base + X (X of rank r) changes the loss, to second order, by
the norm of B (W_T - W_base - X) A, so the best X is the truncation of B (W_T - W_base) A: KFAC-SVD's
Eq. 3-4 with W replaced by Delta W. The derivations in GFWSVD (Thm 1) and LEMS (Eq. 1-3) expand the loss
around the trained weights and only see the error W_T - W', so they carry over unchanged.

**Closest published combinations** (from the delta-compression search, agent unless stated):
- **D^2-MoE**, Gu et al., *Delta Decompression for MoE-based LLMs Compression*, ICML 2025 (PMLR 267),
  [arXiv 2502.17298](https://arxiv.org/abs/2502.17298): each MoE expert = a shared base (a Fisher-weighted
  average of the experts) + its delta; the delta is truncated after **input-side** whitening by the
  Cholesky factor of the input Gram matrix, SVD-LLM style (Sec. 3.1-3.3, Eq. 3-8). Ablation (Table 6,
  Mixtral, 40% compression, WikiText-2 perplexity): vanilla SVD 6.22, activation-aware 5.91,
  truncation-aware 5.28. Allocation: one energy threshold per compression ratio (Table 12); layer-adaptive
  allocation only proposed (App. A.7). This is the one-sided version of idea 3, with a base that is not a
  pretrained model or a seed. Agent, full HTML; numbers not checked by me.
- **ERE** (Ryu et al. 2023, section 2): deltas of fine-tuned models, global rank allocation, plain SVD.
- **KFAC-SVD / LEMS, GFWSVD, IO-SVD, WCA** (section 3): two-sided metric and global allocation, on W only.
- Plain-metric delta compressors: Delta-CoMe (2024), Optimal Singular Damage ([arXiv 2511.02681](https://arxiv.org/abs/2511.02681), truncated SVD then sparsified factors), ImPart ([arXiv 2504.13237](https://arxiv.org/abs/2504.13237), sparsity per singular vector), Task Singular Vectors ([arXiv 2412.00081](https://arxiv.org/abs/2412.00081), plain SVD of task matrices, uniform fraction), PHLoRA ([arXiv 2509.10971](https://arxiv.org/abs/2509.10971), plain SVD of the delta at fixed rank), BitDelta ([arXiv 2402.10193](https://arxiv.org/abs/2402.10193), 1-bit sign + distilled scale; its plain-SVD low-rank baseline loses, Table 1), DeltaZip ([arXiv 2312.05215](https://arxiv.org/abs/2312.05215), activation-aware 2:4 pruning + quantisation of deltas, no low rank). Agent, full HTML each (long pages may be cut).
- A from-scratch analogue in analysis form: Schuessler et al. 2020 (section 2); [arXiv 2602.18649](https://arxiv.org/abs/2602.18649)
  takes a plain SVD of W_final - W_init at one rank on grokking transformers, with no storage claim (agent).

**Not found** (by the agent's 12 queries, listed in its report, and mine): a two-sided (Fisher, K-FAC
or input-and-output) truncation of a delta; a from-scratch net stored as seed + post-hoc low-rank or
sparse Delta W; a Fisher- or activation-aware LoRA extraction tool; a federated method that truncates
client updates in an activation or Fisher metric. Absence in a search is not proof of absence.

**Consequence.** E6's `seed+kfac-dW` and `kfac-greedy` are new only as a composition of published parts.
A paper on the method alone would not be novel. What would count is an empirical result at scale: whether
the output-gradient side adds anything on deltas beyond D^2-MoE's input whitening, and whether
base + update beats compressing W directly with KFAC-SVD + LEMS at equal storage.

## 5. Baselines a GPU-scale test would need
First decide the setting, because "the seed is free" means different things:
(a) **a fine-tuned model** (`REPORT.md` section 7's plan): the base is a public pretrained model, so idea 1
becomes delta compression and its competitors are below; (b) **a model trained from scratch**: the base is
the seeded init, which only exists for models one trains oneself or for suites that publish their step-0
checkpoints (Pythia does: 154 checkpoints per model including step 0, [arXiv 2304.01373](https://arxiv.org/abs/2304.01373),
[github.com/EleutherAI/pythia](https://github.com/EleutherAI/pythia); *(secondary)*, not opened).

The five baselines, at equal stored **bytes** (counting indices, scales and bit widths, not only values),
with one calibration set kept apart from evaluation:
1. **KFAC-SVD + LEMS on W itself** (Thoma et al., ICML 2026; code public). The strongest published form of
   idea 2. It answers: does "base + update" beat compressing the whole weight in the same metric with the
   best published allocator? Also run LEMS as the allocator on the delta, against E6d's greedy rule.
2. **Activation-whitened delta truncation** (SVD-LLM's whitening applied to Delta W, as in D^2-MoE). Isolates
   the value of the output-gradient factor S_g, which E6c found task-dependent.
3. **Plain SVD of the delta with global rank allocation** (ERE) **and Delta-CoMe** (mixed-precision delta
   SVD). They answer whether any data-aware metric beats the delta's own spectrum (E6d's `greedy` arm is
   the toy version). Add BitDelta as the 1-bit reference point when storage is counted in bytes.
4. **LoRA trained directly at the same storage** (Hu et al. 2021), with NOLA (2024) as the storage-matched
   variant. In setting (b), use LottaLoRA (2026) or an intrinsic-dimension-style subspace instead. This is
   the train-time alternative: if it matches, post-hoc compression only pays when a full fine-tune (or a
   full training run) already exists.
5. **A model that is small from the start at equal storage**: a smaller member of the same family, or one
   distilled from the large model. This is the E6f lesson (FAILS 3/3 at toy scale), and it is the
   baseline most compression papers above skip.

A sparse-delta arm also belongs in the plan, as a cheap extra rather than a sixth baseline: magnitude
top-k of Delta W (TIES trim, LT-SFT), with indices counted. In E6a `seed+prune-dW` beat `seed+lr-dW` at most
rhos, but with index storage ignored, and Konečný et al. (Fig. 1) found random-mask updates better than
low-rank ones.

Further findings from the sources that bear on the plan:
- Use a per-token K-FAC estimator (KFAC-SVD Eq. 9), not GFWSVD's nearest-Kronecker fit, which collapses
  spectrally when k sequences are few (KFAC-SVD Sec. 4.1 and 5.2). E6c's per-example estimator is already
  the right kind. FACTS warns that the K-FAC variant (reduce vs expand) matters for weight-shared tokens.
- LEMS reports that per-layer errors are not additive across depth and that spectral-energy scores are
  uncalibrated across matrix types. E6d's greedy rule assumes both, so it may lose to LEMS at scale.
- Measure the energy rank of Delta W and |Delta W| / |W_0| first; this is cheap. Schuessler et al. (LSTM,
  sentiment) found Delta W very low rank, while ReLoRA's Figs. 3-4 suggest that long full-rank pretraining
  gives a much higher-rank Delta W. Which regime a target model is in decides whether idea 1 can pay.
- Any GPU run, and any checkpoint download, needs the owner's approved plan; nothing here was run.

## 6. Corrections for THEORY.md
From the citation check (an agent checked all 36 items marked *(mem)* against arXiv / proceedings /
DBLP pages; titles, authors and years were right for nearly all) and from the sections above. Section
numbers refer to `THEORY.md`.
1. **Sec. 1.2, Zhang, Duchi & Wainwright.** Wrong as a source for curvature-weighted merging. Their
   one-shot estimator AVGM (JMLR 14, 2013) is a plain average of local estimates, and SAVGM adds a
   subsampled-bootstrap bias correction. The Hessian appears only in their analysis. Divide-and-conquer
   kernel ridge regression (JMLR 16, 2015) also just averages. Keep RegMean and Fisher merging as the
   citations for curvature-weighted merging.
2. **Sec. 1.2, RegMean** (Jin, Ren, Preotiuc-Pietro, Cheng, ICLR 2023): the closed form is right for linear
   layers, but in practice RegMean shrinks the off-diagonal Gram entries by alpha (0.9; 0.1 for T5-base),
   so it is not pure Gram weighting. **Fisher merging** (Matena & Raffel) is NeurIPS 2022 (arXiv 2021) and
   uses the diagonal Fisher.
3. **Sec. 1.5, c-BTM** (Gururangan et al. 2023): k-means runs on tf-idf vectors (reduced to 100 dims by
   truncated SVD), not on neural embeddings. At test time it is a top-k sparse ensemble of the experts'
   output distributions, weighted by a softmax of the negative distance to each cluster centre. The
   original BTM (Li et al. 2022) defines domains by metadata (data provenance), not by clustering.
4. **Sec. 1.5, Branch-Train-MiX** (Sukhbaatar et al., arXiv 2024): FFN weights become the MoE experts; the
   other parameters (attention included) are averaged; then the router is fine-tuned. Venue unconfirmed.
5. **Sec. 2.1, LCA** (Lan, Liu, Zhou, Yosinski, NeurIPS 2019): the two findings are right ("barely over 50%"
   of parameters help per iteration; some whole layers move against the gradient, which the authors
   attribute, as a hypothesis, to phase lag in an oscillatory process). Add: LCA is measured on the full
   **training** set and integrated with fourth-order Runge-Kutta (Simpson's rule here). The validation
   version (`lca_va`) is this project's extension, not LCA's.
6. **Sec. 2.2, LoRA** (Hu et al., ICLR 2022; arXiv 2021): the paper *hypothesises* that the update has low
   "intrinsic rank" (citing Li et al. 2018 and Aghajanyan et al. 2021) and backs it with an empirical rank
   analysis. "The reason LoRA works" overstates it.
7. **Sec. 2.2, information bottleneck**: the method is Tishby, Pereira & Bialek (arXiv physics/0004057,
   2000; the Allerton 1999 version is unconfirmed). Tishby & Zaslavsky 2015 and Shwartz-Ziv & Tishby 2017
   are the deep-learning application. Saxe et al. 2018 is right (compression with tanh, not with ReLU).
8. **Sec. 2.3 and Sec. 4 N2, "compress the update, not the weights"**: not new. Schuessler et al., NeurIPS
   2020, Sec. 4 and Fig. 5(b) (and Fig. 1 j-l) made the same comparison post hoc on RNNs / an LSTM. ERE
   (2023) stores fine-tuned models as base + low-rank residual. Li et al. 2018 (Sec. 3.1) stated the
   seed-is-free storage argument. Mark N2 as previously published.
9. **Sec. 2.4 and Sec. 4 N3, "compress in the metric of the recorded gradients"**: not new, and the
   citations are incomplete. The closed form B^-1 [B W A]_r A^-1 is GFWSVD (Chekalina et al., arXiv
   2505.17974, May 2025, Thm 1) and KFAC-SVD (Thoma et al., ICML 2026, Eq. 3-4 and 8-9), also FACTS, WCA
   and IO-SVD (2026). "Fisher-weighted SVD (~2022)" (FWSVD, Hsu et al., ICLR 2022) is one-sided and
   diagonal (row sums of the diagonal Fisher), not the Kronecker metric. EigenDamage (correct citation,
   ICML 2019) prunes in the Kronecker eigenbasis with a global threshold, which is not the whitened SVD.
   Add Zhang et al. 2015 (TPAMI 2016) for greedy, data-aware rank allocation across layers. The sentence
   "the owner's idea 2 is well-trodden ground in this form" is confirmed and should name these papers.
10. **Sec. 2.4, HAWQ**: HAWQ (Dong et al., ICCV 2019) uses the top Hessian eigenvalue; the Hessian trace is
    HAWQ-V2 (NeurIPS 2020, arXiv 1911.03852).
11. **Sec. 2.5, growing**: Firefly is Wu, Liu, Stone & Liu (NeurIPS 2020); splitting steepest descent is
    Liu, Wu & Wang (NeurIPS 2019). GradMax (ICLR 2022) keeps the function unchanged at insertion and
    finds the new weights by an SVD. RigL (ICML 2020) regrows by largest dense-gradient magnitude, with new
    weights starting at zero.
12. **Venues and years** to write in full: self-conditioning (Chen, Zhang, Hinton) ICLR 2023 (arXiv 2022);
    hypernetworks (Ha, Dai, Le) ICLR 2017 (arXiv 2016); OBD NIPS 2 (1989 meeting, 1990 volume), OBS NIPS 5
    (1992 meeting, 1993 volume); SVD-LLM ICLR 2025; ASVD arXiv 2023 (no venue found); DARE ICML 2024;
    BTM: NeurIPS 2022 workshop per mlanthology. arXiv-only: Filan et al. 2021, Unterthiner et al. 2020,
    LARS 2017, FreezeOut 2017, AutoFreeze 2021.
13. Confirmed as written (no change): Jacobs et al. 1991, Jordan & Jacobs 1994, Bottou & Vapnik 1992,
    model soups / task arithmetic, TIES / DARE, FedAvg / local SGD / SCAFFOLD (FedAvg via secondary
    sources only), Filan et al., Dhillon 2001, Wolpert 1992, Carreira et al. 2016, CondConv / dynamic
    convolution, weight-space networks, Papyan et al. 2020, Li et al. 2018, Martens & Grosse 2015,
    Molchanov et al., SNIP / GraSP / SynFlow, movement pruning, GaLore, LARS / LAMB, Net2Net, coherent
    gradients, GSNR, PCGrad. Verified titles and links: Appendix A.

Related wording in `REPORT.md` (not to be edited here; for whoever updates it): section 6 lists
"seed + low-rank update" and "compress in the K-FAC metric, greedy across layers" as new ideas from the
session; by the above, both are previously published, and only their combination is unpublished. Section
7's guess that "Fisher-weighted SVD and LoRA" are the closest prior work should read GFWSVD / KFAC-SVD and
Schuessler et al. / ERE.

## 7. Limits of this check
- **Reading depth.** I read the method sections of the four closest works myself. For the others, reader
  agents read a verbatim part (often 25-50% of a long page) and a machine summary of the rest; numbers
  from the summary part are marked. Some table and section numbers come from HTML renderings that may
  differ from the camera-ready versions (EigenDamage especially).
- **Coverage.** Searches were arXiv-centred and in English. Not read: MRCS, ARS, ATP, Zero Sum SVD
  ([arXiv 2602.02848](https://arxiv.org/abs/2602.02848)), PrinMix, D-QRELO, Delta-DCT, DeltaDQ, ComPEFT, LoRD, the
  "Kilobyte Models" preprint (arXiv 2608.00860, named by the delta search as a trained seed-based
  reparameterisation), FedFisher's compression appendix, and the Allen et al. paper itself.
- **Moving targets.** Several of the closest works are 2025-2026 preprints with revised versions
  (GFWSVD v2 changed title, method name and authors in July 2026). Venues stated as "arXiv" may since have
  changed.
- **Nothing here tests anything.** The check says what is published, not whether the E6 results would hold
  at scale.

## Appendix A. Verified versions of the THEORY.md *(mem)* citations
Checked by a reader agent against arXiv abstract / ar5iv pages, proceedings sites and DBLP. "Partly" and
"no" items are explained in section 6. Unconfirmed: BTX venue, c-BTM venue, the Allerton 1999 IB version,
Filan et al.'s exact clustering algorithm, FedAvg details (secondary sources only).

| THEORY item | verified citation | link | claim |
|---|---|---|---|
| RegMean | Jin, Ren, Preotiuc-Pietro, Cheng, *Dataless Knowledge Fusion by Merging Weights of Language Models*, ICLR 2023 | [2212.09849](https://arxiv.org/abs/2212.09849) | yes (alpha shrinkage, item 2) |
| Fisher merging | Matena & Raffel, *Merging Models with Fisher-Weighted Averaging*, NeurIPS 2022 | [2111.09832](https://arxiv.org/abs/2111.09832) | yes |
| one-shot divide and conquer | Zhang, Duchi, Wainwright, *Communication-Efficient Algorithms for Statistical Optimization*, JMLR 14, 2013 | [jmlr v14](https://jmlr.org/papers/v14/zhang13b.html) | **no** (item 1) |
| mixtures of experts | Jacobs, Jordan, Nowlan, Hinton, *Adaptive Mixtures of Local Experts*, Neural Computation 3(1), 1991; Jordan & Jacobs, *Hierarchical Mixtures of Experts and the EM Algorithm*, Neural Computation 6, 1994 | doi 10.1162/neco.1991.3.1.79 | yes |
| local learning | Bottou & Vapnik, *Local Learning Algorithms*, Neural Computation 4(6), 1992 | DBLP journals/neco/BottouV92 | yes |
| BTM, c-BTM | Li, Gururangan et al., *Branch-Train-Merge*, 2022; Gururangan, Li et al., *Scaling Expert Language Models with Unsupervised Domain Discovery*, 2023 | [2208.03306](https://arxiv.org/abs/2208.03306), [2303.14177](https://arxiv.org/abs/2303.14177) | partly (item 3) |
| BTX | Sukhbaatar et al., *Branch-Train-MiX*, arXiv 2024 | [2403.07816](https://arxiv.org/abs/2403.07816) | yes (item 4) |
| soups, task arithmetic | Wortsman et al., *Model soups*, ICML 2022; Ilharco et al., *Editing Models with Task Arithmetic*, ICLR 2023 | [2212.04089](https://arxiv.org/abs/2212.04089) | yes |
| TIES, DARE | Yadav et al., NeurIPS 2023; Yu et al., *Language Models are Super Mario*, ICML 2024 | [2306.01708](https://arxiv.org/abs/2306.01708), [2311.03099](https://arxiv.org/abs/2311.03099) | yes |
| local SGD, FedAvg, SCAFFOLD | McMahan et al., AISTATS 2017; Stich, ICLR 2019; Karimireddy et al., ICML 2020 | [1805.09767](https://arxiv.org/abs/1805.09767) | yes |
| clusterability | Filan, Casper, Hod, Wild, Critch, Russell, *Clusterability in Neural Networks*, arXiv 2021 | [2103.03386](https://arxiv.org/abs/2103.03386) | yes |
| co-clustering | Dhillon, *Co-clustering documents and words using bipartite spectral graph partitioning*, KDD 2001 | doi 10.1145/502512.502550 | yes |
| stacking | Wolpert, *Stacked Generalization*, Neural Networks 5(2), 1992 | doi 10.1016/S0893-6080(05)80023-1 | yes |
| iterative error feedback | Carreira, Agrawal, Fragkiadaki, Malik, CVPR 2016 | [1507.06550](https://arxiv.org/abs/1507.06550) | yes |
| self-conditioning | Chen, Zhang, Hinton, *Analog Bits*, ICLR 2023 | [2208.04202](https://arxiv.org/abs/2208.04202) | yes (year) |
| hypernetworks, CondConv, dynamic conv | Ha, Dai, Le, ICLR 2017; Yang et al., NeurIPS 2019; Chen et al., CVPR 2020 | [1609.09106](https://arxiv.org/abs/1609.09106), [1904.04971](https://arxiv.org/abs/1904.04971), [1912.03458](https://arxiv.org/abs/1912.03458) | yes |
| weight-space learning | Unterthiner et al., arXiv 2020; Navon et al., ICML 2023; Zhou et al., NeurIPS 2023 | [2002.11448](https://arxiv.org/abs/2002.11448), [2301.12780](https://arxiv.org/abs/2301.12780), [2302.14040](https://arxiv.org/abs/2302.14040) | yes |
| LCA | Lan, Liu, Zhou, Yosinski, *LCA: Loss Change Allocation for Neural Network Training*, NeurIPS 2019 | [1909.01440](https://arxiv.org/abs/1909.01440) | yes (item 5) |
| information bottleneck | Tishby & Zaslavsky, ITW 2015; Shwartz-Ziv & Tishby, arXiv 2017; Saxe et al., ICLR 2018 | [1503.02406](https://arxiv.org/abs/1503.02406), [1703.00810](https://arxiv.org/abs/1703.00810) | yes (item 7) |
| neural collapse | Papyan, Han, Donoho, PNAS 117(40), 2020 | [2008.08186](https://arxiv.org/abs/2008.08186) | yes |
| LoRA, intrinsic dimension | Hu et al., ICLR 2022; Li, Farkhoor, Liu, Yosinski, ICLR 2018 | [2106.09685](https://arxiv.org/abs/2106.09685), [1804.08838](https://arxiv.org/abs/1804.08838) | partly (item 6) |
| K-FAC | Martens & Grosse, ICML 2015 | [PMLR v37](https://proceedings.mlr.press/v37/martens15.html) | yes |
| OBD, OBS | LeCun, Denker, Solla, NIPS 2; Hassibi & Stork, NIPS 5 | NeurIPS proceedings | yes (years, item 12) |
| EigenDamage | Wang, Grosse, Fidler, Zhang, ICML 2019 | [PMLR v97](https://proceedings.mlr.press/v97/wang19g.html) | yes |
| FWSVD | Hsu et al., ICLR 2022 | [2207.00112](https://arxiv.org/abs/2207.00112) | yes, but one-sided (item 9) |
| ASVD, SVD-LLM | Yuan et al., arXiv 2023; Wang et al., ICLR 2025 | [2312.05821](https://arxiv.org/abs/2312.05821), [2403.07378](https://arxiv.org/abs/2403.07378) | yes |
| HAWQ | Dong et al., ICCV 2019; HAWQ-V2, NeurIPS 2020 | [1905.03696](https://arxiv.org/abs/1905.03696), [1911.03852](https://arxiv.org/abs/1911.03852) | **no** (item 10) |
| Taylor pruning | Molchanov et al., ICLR 2017; CVPR 2019 | [1611.06440](https://arxiv.org/abs/1611.06440), [1906.10771](https://arxiv.org/abs/1906.10771) | yes |
| SNIP, GraSP, SynFlow | Lee et al., ICLR 2019; Wang et al., ICLR 2020; Tanaka et al., NeurIPS 2020 | [1810.02340](https://arxiv.org/abs/1810.02340), [2002.07376](https://arxiv.org/abs/2002.07376), [2006.05467](https://arxiv.org/abs/2006.05467) | yes |
| movement pruning | Sanh, Wolf, Rush, NeurIPS 2020 | [2005.07683](https://arxiv.org/abs/2005.07683) | yes |
| GaLore | Zhao et al., ICML 2024 | [2403.03507](https://arxiv.org/abs/2403.03507) | yes |
| LARS, LAMB, FreezeOut, AutoFreeze | You et al. 2017; You et al., ICLR 2020; Brock et al. 2017; Liu et al. 2021 | [1708.03888](https://arxiv.org/abs/1708.03888), [1904.00962](https://arxiv.org/abs/1904.00962), [1706.04983](https://arxiv.org/abs/1706.04983), [2102.01386](https://arxiv.org/abs/2102.01386) | yes |
| growing | Net2Net, ICLR 2016; splitting steepest descent, NeurIPS 2019; Firefly, NeurIPS 2020; GradMax, ICLR 2022; RigL, ICML 2020 | [1511.05641](https://arxiv.org/abs/1511.05641), [1910.02366](https://arxiv.org/abs/1910.02366), [2102.08574](https://arxiv.org/abs/2102.08574), [2201.05125](https://arxiv.org/abs/2201.05125), [1911.11134](https://arxiv.org/abs/1911.11134) | yes (authors, item 11) |
| gradient agreement | Chatterjee, *Coherent Gradients*, ICLR 2020; Liu et al., GSNR, ICLR 2020; Yu et al., PCGrad, NeurIPS 2020 | [2002.10657](https://arxiv.org/abs/2002.10657), [2001.07384](https://arxiv.org/abs/2001.07384), [2001.06782](https://arxiv.org/abs/2001.06782) | yes |
