# Can a pair teach a single image metres?

For the Mac run I would try **match_scale** first, then **affinity_pred**. The first asks whether these pairs contain enough reliable scale information to improve the supervised estimate. The second asks whether predicting relations between embeddings also improves local shape. Both train the actual depth output. Neither needs a pose, calibration or a second view at inference.

## Three ways the planned experiment can mislead

1. **An action-sensitive predictor can pass every motion check using a constant room.** Consider frontoparallel walls, lateral translation, and a distribution of depths with median 2.5 m. Let the predictor shift features by $f t_x/2.5$ and ignore the depth decoder. For locally linear features with equal slopes this minimizes expected absolute feature error among constant-depth shifts: the median of $1/Z$ is $1/2.5$. If most walls are close to that depth, copying, doubling translation and shuffling motion all lose. Even rich, full-rank features pass. With a separate predictor, $\partial L_{pair}/\partial\theta_{depth\ head}=0$. Add a fixed-plane predictor with fitted constant depth and the true rotation. Measure its gap to P1 on near and far subsets, and compare the single-image scale errors there. Use labelled dev only for diagnostics.

2. **Direction can reveal baseline; a baseline can reveal the sampling policy.** Suppose pairs come from two typical motions: 0.15 m sideways and 0.45 m forward. Then $t=b(\hat t)\hat t$ exactly, so P2 can reproduce P1 even if P1 uses every metre correctly. Conversely, for fixed frame rate and approximately constant speed $v$, $\|t\|/v$ predicts elapsed time. A predictor can use that to attenuate stale features or estimate overlap. For a standardized jointly Gaussian feature pair with correlation $\rho(\Delta t)$ the conditional L1 optimum is $\rho(\|t\|/v)y_1$, with no scene geometry. Tabulate baseline spread conditional on direction, rotation and frame gap. Within overlapping strata, permute magnitudes only, holding image pairs, directions and rotations fixed. If little spread remains, P1 vs P2 cannot isolate scale. Also retrain with all translations multiplied by 1.5: geometric targets should move by a known factor before supervised anchoring.

3. **A large translation can give almost zero usable parallax.** Put $a=RK_1^{-1}u$, $q=aZ+t$. Then

   $$\partial u'_x/\partial\log Z=f_x Z(a_x t_z-a_z t_x)/q_z^2,$$

   and similarly for $y$. For forward motion the derivative vanishes at the epipole. Even sideways, at $f=220$ px, $t_x=0.10$ m and $Z=4$ m the shift is 5.5 px, only 0.39 of a DINO patch. A 3 px correspondence error implies roughly 55% relative depth error by linearization. Increasing baseline can instead hide near surfaces: at 0.5 m depth and 0.5 m sideways motion the shift is 220 of 280 px. A true-depth warp gate can pass on textured visible pixels while almost no patch targets are useful. Before training, stratify by rotation-compensated match displacement, image coverage and accepted mass per pair. On labelled dev, check triangulation bias by depth and compare accepted versus rejected pixels. Report how many places supply most of the gradient.

## Five experiments

All depths are planar camera $Z$ in metres. Below, $u$ denotes a homogeneous patch centre, $a=RK_1^{-1}u$, and $b_j=K_2^{-1}u_j$ for target patch $j$. These are proposals, with no measured gains or timings. Prior-work pointers are from memory, **unverified** throughout; they describe related components, with no claim of publication priority.

### 1. Correct one log scale per image from sparse feature matches (`match_scale`)

Take the second encoder tap, subtract each image's token mean and unit-normalize each token. With both sides detached, compute

$$C_{ij}=x_i^\top y_j/0.05,\quad A_{ij}=\operatorname{softmax}_j(C)_{ij}\operatorname{softmax}_i(C)_{ij}.$$

For each row take $j=\arg\max_j A_{ij}$. Let $F=\operatorname{diag}(f_{2x},f_{2y})/14$, $d=F(a_{xy}-b_{j,xy}a_z)$ and $e=F(t_{xy}-b_{j,xy}t_z)$. The residual in patch units is $(dZ+e)/(a_z Z+t_z)$. Least squares on its numerator gives

$$Z^*=-d^\top e/\|d\|^2,\qquad Z_2^*=a_z Z^*+t_z.$$

Use mass $m_i=A_{ij}$ only for in-range depth, $Z_2^*>0.05$ m, residual below 0.75 patches and $\|d\|Z^*/Z_2^*>1$ patch (local sensitivity to log depth). Otherwise set mass to zero. Small denominators are floored in code.

Let $\ell_i$ be patch-mean predicted log depth, $r_i=\ell_i-\log Z_i^*$, $\bar r$ its mass-weighted mean. Freeze $w_i=m_i/[1+((r_i-\bar r)/0.35)^2]$. With $M=\sum m_i$ the per-image loss is

$$L=\min(1,M/4)\left|\sum w_i r_i/\sum w_i\right|.$$

Empty images contribute zero. All supported pixels get the same gradient sign, so individual noisy matches need not imprint staircase depth. The network can still change shape because gradients vary in magnitude. Scaling $t$ by $c>0$ scales $Z^*$ by $c$ wherever gates stay fixed. This also exposes pose-scale bias directly.

**Cheapest rejection:** no training. On a few dozen labelled dev pairs compare the estimated correction $-\sum w_i r_i/\sum w_i$ against the actual median log residual (truth minus prediction) of a plain checkpoint. Apply the correction offline, counting empty pairs as unchanged. Drop if even this paired diagnostic fails to improve image-scale error. Check for overestimated displacement from the one-patch gate.

**Prior:** LoFTR dual-softmax matching; classical two-view triangulation; MegaDepth's use of reconstructed geometry for monocular supervision.

### 2. Predict the target embedding affinity profile (`affinity_pred`)

Use the same detached $A$ and reliability $m$. The target representation is the whole row $Q_{ij}=A_{ij}/\sum_k A_{ik}$: how strongly each target feature recognizes this source token. The student gets just the source image for depth. A fixed classifier maps that depth and the pose into a distribution on the target lattice:

$$q_i=a_i\exp(\ell_i)+t,\quad D_{ij}=F(q_{i,xy}/q_{i,z}-b_{j,xy}),$$
$$P_{ij}=\operatorname{softmax}_j(-\sqrt{0.25+\|D_{ij}\|^2}/0.6),\quad
L=-\frac{\sum_{ij}m_i Q_{ij}\log P_{ij}}{\max(4,M)}.$$

The implementation smooths the denominator near 5 cm. This is relational feature prediction in the spirit of JEPA. It never samples the second feature map at predicted depth. A bad initial projection still sees the entire target distribution; linear tails limit the force of distant distractors. The fixed classifier has no learned path around depth. For a sharp interior match with parallax, centering the distribution requires $d\exp(\ell_i)+e\simeq0$, so translation fixes the unit. Repeated textures and off-screen projections can still give misleading gradients.

**Cheapest rejection:** freeze one batch of dev affinities and gates. Score valid scanner depths at factors 0.5, 1 and 2 on patch interiors, then repeat with doubled translation and unchanged targets. Expect the minimum near 1, then 2. Check the fraction of images following that pattern; flat curves or a persistent short-depth bias are reasons to stop. This diagnostic is external to `pair_loss`.

**Prior:** relational knowledge distillation (Park et al.), LoFTR, and I-JEPA for predicting detached representations. This variant uses a similarity vector as the representation.

### 3. Predict a local plane's effect on a feature constellation

Fit a plane to a small region of predicted source points $X_i=\hat Z_i K_1^{-1}u_i$ by ridge regression $\min_p\sum_i(p^\top X_i-1)^2+\epsilon\|p\|^2$. For detached high-confidence feature matches in that region predict their target layout with

$$H_p=K_2(R+t p^\top)K_1^{-1},\quad
L=\sum_{i<k}m_i m_k\,\rho\big[(\pi H_pu_i-\pi H_pu_k)-(v_i-v_k)\big],$$

where $v_i$ is the matched target location and $\rho$ is smooth L1. Use a few widely spaced pairs per region, rejecting regions with poor single-homography consensus. Relative offsets suppress a common matching bias. For a frontoparallel plane at $Z$ under forward motion the magnification is $Z/(Z+t_z)$, which identifies $Z$ for known nonzero $t_z$. Pure lateral motion on that plane gives no differential signal.

**Cheapest rejection:** in forward-motion dev pairs, measure matched separation ratios on planar walls versus predicted magnification from scanner depth. Reject if the measured ratios are no more accurate than unity.

**Prior:** plane-induced homographies in Hartley & Zisserman; plane-sweep stereo and PlaneRCNN.

### 4. Learn a physical size prior for recurring feature groups

Group contiguous, similar DINO tokens and track groups by reciprocal matches. For a roughly constant-depth, front-facing group with angular width $\alpha=(u_R-u_L)/f_x$, estimate width $S^*=\alpha\,\mathrm{median}_i Z_i^*$ from reliable interior matches. Maintain detached running log-width means $\mu_k$ and variances for clusters of pooled group descriptors, requiring support across places. On other photos, including weak-baseline pairs, train

$$L=\sum_g c_{k(g)}\,|\mathrm{median}_{i\in g}\ell_i+\log\alpha_g-\mu_{k(g)}|.$$

Set confidence $c$ to zero for truncated groups, high variance or insufficient support. Metric triangulation sets the units of the memory; apparent size transfers them to images with no usable parallax. Feature clusters may conflate differently sized objects or track texture fragments.

**Cheapest rejection:** fit the memory offline on one place subset. On disjoint dev places compare $\exp(\mu_k)/\alpha$ to a single global-width prior and plain depth. Reject if clusters add no predictive value or cover too few objects.

**Prior:** familiar-size cues in monocular perception; semantic object-size constraints in monocular SLAM (e.g. SLAM++ is related object-level mapping, though its sensor setup differs).

### 5. Predict a feature change from the local spatial derivative

Use the small motions discarded by hard patch triangulation. At each source token compute a detached central-difference Jacobian $J_i$ of the source feature field in source patch units. Let $H_\infty=K_2RK_1^{-1}$ and sample the detached target once at the rotation-only coordinate, $y_i^0=y(\pi H_\infty u_i)$. In the rotation-compensated frame predict

$$\delta_i=\big[\pi(H_\infty^{-1}K_2(a_i+t/\hat Z_i))-\pi(u_i)\big]/14,\qquad
L=\sum_i \rho\big[y_i^0-x_i+J_i\delta_i\big].$$

This first-order transport model predicts a feature increment. Only the source depth receives gradients; the target sample is independent of predicted depth. For lateral translation without rotation the signal is $-J_{i,x} f_x t_x/(14Z_i)$, with metric amplitude whenever the directional derivative is appreciable. Use only interior, textured sites and pairs with sub-patch residual motion estimated from pose and a fixed reference depth. Large motions, view-dependent features and token aliasing break the approximation.

**Cheapest rejection:** on small-motion dev pairs regress observed feature change on the first-order prediction using scanner depth. Require positive slope and smaller robust residual than zero change and a constant 2 m plane.

**Prior:** Lucas–Kanade differential optical flow, brightness constancy in learned feature space, and feature-metric alignment in PixLoc.

## Reading the two implemented runs

Both reuse the source forward for matching and dense prediction, add one gradient-free target encoder pass, and construct a $16\times300\times300$ affinity tensor (about 5.8 MB in float32 per such tensor). The second arm also materializes several score-sized tensors. No EMA copy or depth sweep. Time and peak memory on MPS need measurement. Defaults 0.25 and 0.05 are starting guesses for different loss units. Log `pair_mass` (mean sum of retained confidence per image); a near-zero value means little training signal. Monitor match quality as the online encoder drifts.

Use identical pair order and equal sweep budgets against plain, photometric and latent-warp arms. Compare per-place AbsRel, absolute median log-scale error and oracle-rescaled AbsRel. A gain over plain alone could come from extra images. A gain over `match_scale` could come from dense local gradients: test a pointwise log-depth loss on the same sparse matches before attributing it to the affinity distribution. Keep all diagnostics and selection on dev, then evaluate once on disjoint test places.
