# Three ways to use scarce indoor depth labels

I would run **`extent_vote`** first if intrinsics are available, and **`analogue_ratios`** first for RGB alone. The former has a direct test of whether apparent size explains metric scale errors. The latter changes only training and costs nothing extra at inference. **`plane_transfer`** is the bet on improving shape in rooms with large, slanted surfaces.

These are hypotheses. No training, timings, literature search or accuracy measurements were performed. All prior-work pointers below are **unverified**; the proposed combinations may have precedents. Comparisons refer only to `arms/structures.py`.

## Common setup

The scarce sampler draws from 12 visits, including bursts of nearby views. A model can see many labels for the same furniture. It also sees random zoom from 0.8 to 1.25, displaced crops and flips; the sampler updates $K$ and leaves depth in metres unchanged. The three experiments respectively exploit apparent size, repeated appearances and the geometry of indoor surfaces. None consumes pose pairs, visit IDs, extra photos, a teacher network or stored examples.

Each uses one shared encoder and decoder pass. The base objective on the final prediction is `base.log_l1 + 0.5 * base.grad_loss`. Depth means optical-axis $Z$, not distance along a unit ray. Labels outside the scoring range are ignored. A patch is a 14 by 14 pixel cell. Label means within patches use valid pixels only; $c_i$ is their fraction. Weighted patch losses divide by total weight floored at one per image, then average images. Predictions are clipped to the scoring range at inference.

| Arm | Inference | Parameters beyond shared encoder and standard decoder, DINOv2-S | Main diagnostic |
|---|---|---:|---|
| `extent_vote` | K | 37,731 | `size` and scale drift under zoom |
| `analogue_ratios` | U | 577 | matched depth-ratio error and `absrel` |
| `plane_transfer` | U | 13,442 | `absrel_oracle` and error on slants |

The counts include output convolutions. One float32 patch affinity matrix is $16\times300\times300$, about 5.8 MB; several intermediates can coexist. Plane fitting backpropagates through these affinities. The other two compute matches without gradients. The ratio arm compares just one other photo per image and discards the matching path at inference.

## 1. `extent_vote` — estimate one scale correction from many apparent sizes

**Hypothesis.** A familiar part, such as a cupboard door, may have a more predictable physical extent than a predictable depth. A single photograph offers many noisy opportunities to estimate that extent. Pool their disagreement with the dense map so a reliable part can correct a blank wall too.

Let $x_i$ be the second encoder tap minus its within-image token mean. Define a soft area in patch units and its square-root extent on the pinhole plane at $Z=1$:

$$
A_i=\max\left(1,\sum_j \sigma((\cos(x_i,x_j)-0.45)/0.07)
                 \exp(-\|p_i-p_j\|^2/32)\right),\qquad
s_i=14\sqrt{A_i/(f_x f_y)} .
$$

Here $p$ is in patch units. For a frontoparallel region at depth $Z_i$, its equivalent square width is $Z_i s_i$ metres. Principal point cancels from the area. Under ideal zoom by $a$, area grows by $a^2$ and both focal lengths by $a$, so $s_i$ stays fixed. Moving the object twice as far at fixed focal length ideally halves $s_i$. The finite window, tokenization and changing DINO features make this approximate.

A shared MLP on detached $x_i$ outputs $u_i,h_i$. It gets no explicit area, camera or dense depth input. Its implied log-depth vote and log Laplace scale are

$$
v_i=\log(0.4\,\mathrm{m}/s_i)+u_i,\qquad b_i=\operatorname{clip}(h_i-0.7,-3,1).
$$

For target $t_i=\operatorname{mean}_i\log Z$, add 0.1 times the $c_i$-weighted mean of $e^{-b_i}|v_i-t_i|+b_i+3$. The constant makes the logged term nonnegative. This teaches log physical extent because $v_i-t_i=u_i+\log(0.4\,\mathrm{m})-(t_i+\log s_i)$. Gradients from this term cannot change the region definition directly.

For raw dense log prediction $l$, set $d_i=v_i-\operatorname{mean}_i l$ and

$$
w_i=\operatorname{stopgrad}\frac{e^{-b_i}}{\sqrt{A_i}(1+(d_i/0.5)^2)},\qquad
l'=l+0.4\operatorname{clip}\left(\frac{\sum_i w_i d_i}{\sum_i w_i},-1,1\right).
$$

Large repeated regions get less weight per token. The disagreement factor limits the influence of inconsistent votes. The correction cannot change within-photo log differences. Repeated wallpaper, cropping, oblique surfaces and the single-patch area floor can make votes confidently wrong. A badly biased raw prediction can also suppress good votes.

**Gap in the copies.** Metric3D applies one global focal conversion. UniDepth conditions the decoder on estimated rays. MoGe predicts scale from one class token. None measures a region's apparent area, trains a local physical width predictor and combines its votes against the current shape. Unlike the pair-based size idea in `PRIOR_IDEAS.md`, this has no tracking, triangulation or cluster memory.

**Cheapest falsification.** On cached features from a plain checkpoint, fit only the small width MLP with scarce labels. On dev, compare raw `size` with corrected `size` and repeat with $A_i$ fixed to the training median during fitting and scoring. If the measured areas fail to beat the constant-area control, drop the size mechanism. Also compare the same visible interiors under two known zooms with updated $K$; a correction that follows zoom is suspect.

**Prior work (unverified):** familiar-size cues in perception; object-size constraints in monocular SLAM; CAM-Convs for camera-aware features; robust estimation with Cauchy weights.

## 2. `analogue_ratios` — require different distances for lookalikes when the labels demand it

**Hypothesis.** A learner can put most chairs at a typical distance and still fit many pixels. Compare two visually similar patches across photos. The depth ratio removes any additive log-depth bias shared by that appearance. The remaining error specifically tests whether the model responds to differences in scale or context. No assumption of physical correspondence or equal size is needed.

Pair each photo with the previous one cyclically in the randomly sampled labelled batch. With the same centred second-tap features, compute detached scores $S_{ij}=\cos(x_i^a,x_j^b)/0.06$ and

$$
M_{ij}=\operatorname{softmax}_j(S)_{ij}\operatorname{softmax}_i(S)_{ij},
\qquad w_{ij}=I_i I_j M_{ij}/(1+4M_{ij}) .
$$

$I$ requires coverage at least 0.5 and within-patch standard deviation of labelled log depth at most 0.12. Applying this after matching prevents label sparsity from manufacturing a confident match. Saturation limits domination by one almost-duplicate patch.

Let $r$ be patch-mean log prediction error over the labelled pixels. Then $D_{ij}=r_i^a-r_j^b$ is the error in the log ratio of geometric mean depths. With $m=\sum w$, $\mu=\sum wD/m$, add 0.25 times the batch mean of

$$
\frac{m|\mu|+\sum w_{ij}|D_{ij}-\mu|}{\max(4,m)} .
$$

Empty matches or a singleton batch give zero. The first part penalizes a common relative scale error on the matched content. The second survives opposing errors that cancel in the mean and is invariant to any per-photo log shift. For example, predicting 2 m for two chairs at 1 m and 3 m incurs a ratio error of $\log 3$ regardless of a common calibration offset. Only the dense objective anchors a scale common to the whole batch.

**Gap in the copies.** Gradient matching compares nearby pixels within a photo. SiLog pools errors without conditioning on what looks alike; proposal normalization removes crop location and spread in depth space. Neither the bin heads nor the point-map head identifies cross-photo lookalikes and separates their shared and local ratio errors.

**Cheapest falsification.** With cached plain dev predictions, measure match mass, true log-ratio spread and the slope of predicted versus true log ratios on confident matches. Tiny mass, mostly zero ratios or a slope already near one with low error weakens the case. For a short training control, permute the second photo's feature rows before matching while keeping its depths in place and retaining coverage filters. Check comparable mass. Equal gains would favor generic pair regularization over appearance matching. Bursts of near-duplicates and matches driven by texture are the main risks.

**Prior work (unverified):** LoFTR dual-softmax matching; DINO semantic correspondence; ordinal depth supervision in Depth in the Wild; relational knowledge distillation. Here labels specify continuous metric ratios across photos.

## 3. `plane_transfer` — predict a patch again from other patches

**Hypothesis.** Indoor planes can supply many constraints per room. A tilted plane requires a position-dependent extrapolation even when all its points have the same appearance. If $n^\top X=d$ and $X=ZK^{-1}[u,v,1]^\top$, then $1/Z=n^\top K^{-1}[u,v,1]^\top/d$ is affine in pixel coordinates. This remains true after any axis-aligned crop, zoom or flip. The unknown camera is absorbed into the coefficients. On a complete planar patch the mean inverse depth equals its value at the centre.

The decoder produces dense log depth $l$ and gate logit $g$. Let $q_j=\operatorname{mean}_j e^{-l}$, $p_j$ be patch centres normalized to $[-1,1]^2$, and $k_j$ a learned 32-dimensional linear projection of $x_j$. For each query $i$ compute

$$
w_{ij}=\operatorname{softmax}_{j\ne i}\left(6\cos(k_i,k_j)-\|p_i-p_j\|^2/0.32\right).
$$

Fit an intercept and slope separately for each query:

$$
\min_{a,s}\sum_j w_{ij}(q_j-a-s^\top p_j)^2+0.0025\|s\|^2,\qquad
F_i=a+s^\top p_i,\quad m_i=\sum_j w_{ij}q_j .
$$

One batched multiplication collects eight moments. Centring leaves a regularized two-variable system solved explicitly. The exclusion removes the direct centre depth from the fit; the encoder and decoder still share context. For example, on a sloping wall with support only to the left, $m_i$ is biased toward that side. With sufficient spread the slope extrapolates back toward the centre. Ridge shrinks uncertain slopes.

Add 0.35 times the coverage-weighted mean, for $c_i\ge0.5$, of

$$
\frac{|F_i-Q_i|}{\max(0.05,Q_i+\operatorname{stopgrad}(m_i))},\qquad Q_i=\operatorname{mean}_i(1/Z).
$$

Supervising the signed fit keeps a gradient even for a negative extrapolation or a closed gate. At inference and during dense supervision use

$$
l'=l+\sigma(g-1)\operatorname{bilinear}\left[
\operatorname{clip}\left(\log\frac{q_i}{\max(F_i,0.25m_i)},-0.5,0.5\right)\right].
$$

The gate can preserve edges. Parallel walls with similar texture, partial coverage, thin objects and extrapolating from nearly collinear supports can all hurt. A uniformly mis-scaled room stays mis-scaled: the fit is linear in inverse depth and the correction depends on a ratio.

**Gap in the copies.** None solves a leave-one-patch-out regression on the current prediction or trains the support weights by scoring the missing value. Direct point prediction, gradient losses and camera conditioning do not enforce this constraint. The coefficients are solved from other predictions afresh for each query.

**Cheapest falsification.** Freeze a plain checkpoint, use centred features directly as keys, and compare $F_i$, $m_i$ and $q_i$ against dev patch targets. Stratify by slant using a local affine fit to valid dev inverse depths for analysis only. If extrapolation loses to the weighted mean even on low-residual slants, the proposed support is suspect. In the trained arm, zero the correction at evaluation to separate the value of inference-time transfer from the auxiliary training loss. A matched retrain with $F_i=m_i$ isolates the slope.

**Prior work (unverified):** moving least squares, local linear regression, guided filtering and BTS local planar guidance.

## Decision rule

Use the cheap checks on train/dev only. For the actual comparison keep the sampler, seed, 3,000 steps, batch 16, encoder and optimizer fixed. Compare raw **place-mean AbsRel** with plain and each copy, reporting U and K separately and showing the overall best rival. Inspect paired place intervals, `d1`, `size` and `absrel_oracle`; repeat close results with a second seed. A K win over U alone cannot identify the effect of the head. A shape-only win cannot establish a metric win. Repeat finalists with full labels to test whether the gain shrinks. Dev uses iPad LiDAR; keep the disjoint laser test sealed until selection is complete. The selected constants are starting hypotheses, not fitted results.
