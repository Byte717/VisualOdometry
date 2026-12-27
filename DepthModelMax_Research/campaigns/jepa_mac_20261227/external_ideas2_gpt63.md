# Can a fixed room explain the second photo?

I would try **`plane_votes` first**. It gives a direct test of whether the depth head distinguishes two scenes at the same image position, even when the second photo only tells us which side of a distance threshold is more plausible. `ray_closure` tests whether changes in range help on almost axial tracks. `feature_bags` tests whether we can dispense with point matches altogether.

These are proposals for this bench, with no measured gains or M5 timings. The three predictors are fixed geometric functions of the **actual single-photo depth output**. Their targets describe features in another view. There is no trainable pose path, extra inference input, or new head. Each arm keeps the plain supervised objective and adds `weight` times the loss below.

## Common setup

For patch centres $i,j$ let $a_i=R K_1^{-1}u_i$, $b_j=K_2^{-1}u_j$, with $X_2=a_i Z_i+t$ in metres. Use the supplied continuous pixel convention. Write $U(x)=x/\|x\|$, $\ell_i$ for the mean **log** depth in one 14 × 14 patch and $Z_i=\exp\ell_i$. Each output pixel in that patch receives $1/196$ of the patch gradient with respect to log depth, subject to the plain head's clamp.

Use DINO's second tap in both photos, subtract each photo's spatial mean and unit-normalize each token to get $x_i,y_j$. All features used for observations, all gates and the entire second forward pass have stopped gradients. The current encoder supplies the targets; they can drift over training. There is one live source forward shared with the depth decoder. No pair uses a depth label.

### A small test that separates the three signals from a room prior

Take $R=I$, equal cameras, $f=224$ px and $t=(0.1875,0,0)$ m. Two frontoparallel scenes at 1.5 and 3 m shift by $3/Z=$ **2 and 1 patches** respectively. Use the same interior source location in each scene. Suppose local features translate exactly; context elsewhere can distinguish the scenes.

* For `plane_votes`, the 2 m cut projects to +1.5 patches. The nearer and farther probes land at +2.1 and +0.9. An isolated unit correlation peak gives opposite votes, both with winning score 0.9 by linear interpolation.
* For `ray_closure`, both components of the measured baseline fix the source range uniquely on each track. Even a fixed spatial template with different values at the two target locations would need two different depths at the same source location.
* For `feature_bags`, translate an identical 2 × 2 group with uniform weights by 2 versus 1 patches. The target mean horizontal unit-ray components differ. The same source weights, pose and depth template give just one predicted mean.

These are identifiability examples on informative observations. Pure rotation has zero weight in all three. A uniform dataset, bad features or selection of just one typical depth could still make a room prior competitive. Check the **gap to a fitted per-position template**, not just sensitivity to shuffled motion.

## 1. `plane_votes` — which side of a metric plane wins?

For each $D=0.5\,2^{k/2}$ m, $k=0,\ldots,7$, project $q=a_iD+t$ to $p(D)=\pi(K_2q)/14$ in patch units. With $F=\mathrm{diag}(f_{2x},f_{2y})/14$,

$$d=F(a_{i,xy}t_z-a_{i,z}t_{xy}),\qquad
 \frac{\partial p}{\partial\log D}=\frac{D d}{q_z^2}.$$

Bilinearly read the detached field $C_i(j)=x_i^\top y_j$ at **fixed** probes $p(D)\pm0.60\,U(d)$, giving $c_+,c_-$. The observation is $s=\mathrm{sign}(c_+-c_-)$. With a symmetric, distance-decreasing response around the true projection, the nearer probe to that peak wins. For positive target depths the projection moves monotonically along $d$, so $s=+1$ means $Z>D$. This estimates a series of inequalities without choosing a winning correspondence or sampling at the student's depth.

Require both probes inside the token centres, $q_z>0.10$ m and sensitivity above half a patch. Confidence $m$ ramps up with the response gap, winning cosine and proximity to the row maximum. Weak or ambiguous probes abstain. The student predicts the vote with logit $l=(\ell_i-\log D)/0.20$ and error $e=\log(1+\exp(-s l))$.

**Cancel a spatial prior.** For each fixed $(i,D)$ sum $m$ over positive and negative votes separately across the batch, obtaining $P,N$. Give a positive example additional weight $w=mN/(P+N)$ and a negative one $w=mP/(P+N)$, zero for empty cells. For batch size $B$:

$$L=\frac{\sum m e}{\max(8B,\sum m)}+
    \frac{\sum w e}{\max(2B,\sum w)}.$$

Both camps have total weight $PN/(P+N)$. For any fixed map the balanced mean error on a contested cell is at least $\log 2$, attained at $l=0$ (before the mass floor). Its per-example derivatives there have opposite signs. A location bias cannot reduce this term; image-dependent predictions can. The first term preserves natural frequencies and trains on uncontested cells. An isolated vote only gives a bound. Repeated edges, patch-grid aliasing and biased vote frequencies can push the estimate past that bound.

**Cheapest falsification:** on a few batches of posed dev photos freeze the votes. Compare the winning sign to the sign from valid dev LiDAR patch interiors outside a ±10% band around each cut. Compute balanced accuracy on contested cells by cut and report `opposed_mass` alongside `vote_mass`. Drop the contrast claim if there is little opposing mass or balanced accuracy stays near 50%. A useful ablation keeps exactly the same probes and removes the second term.

## 2. `ray_closure` — predict the 3D displacement of a tracked feature

Use reciprocal top-cosine DINO tracks. Confidence is the geometric mean of the two directional softmax probabilities at temperature 0.07. For a track set $u=U(a_i)$, $v=U(b_j)$, $r_1=Z_i\|a_i\|$, $r_2=\mathrm{sg}(Z'_j)\|b_j\|$. Here $Z'_j$ comes from running the **same decoder** on photo 2 without gradients. Convert planar depth to range before forming

$$t=r_2v-r_1u=(r_2-r_1)m+\tfrac12(r_1+r_2)(v-u),\qquad m=(u+v)/2.$$

The two directions are orthogonal. Put $s=U(m)$, $A=t^\top s$, $T=t-As$, $\delta=(v-u)^\top U(T)$. Use two residuals:

$$e_\parallel=(r_2-r_1)\|m\|-A,\qquad
e_\perp=\log\frac{(r_1+r_2)\delta}{2\|T\|}.$$

Use $\rho_c(e)=\sqrt{e^2+c^2}-c$ and $L=\langle\rho_{0.15}(e_\perp)\rangle+0.35\langle\rho_{0.10}(e_\parallel)\rangle$, with the second residual in metres. Brackets average by confidence per photo with denominator at least 4, then average photos. Reject large off-line chords and clearly reversed motion. With $\alpha=14/\sqrt{f_{2x}f_{2y}}$, use the transverse term only for $\delta>0.85\alpha$ and $\|T\|>0.05$ m. Weight the axial term by $\min(1,|A|/0.12)$, including weak-parallax tracks.

**Shortcut and gradient.** The derivatives of the two residuals with respect to $\ell_i$ are $-r_1\|m\|$ and $r_1/(r_1+r_2)$ respectively. With $u=v$ the measured range **change** survives even though absolute range is ambiguous. A common additive range offset then survives too. On transverse tracks the sum fixes that offset. Scaling both depths by $c$ adds $\log c$ to the transverse residual at fixed pose. The detached second estimate can be wrong; ordered pairs in both directions let both endpoints learn over time. Patch quantization can overstate small angles and bias the range low.

**Cheapest falsification:** freeze reciprocal tracks on dev and substitute LiDAR depths at both ends offline. On high-$|A|$, low-parallax tracks check whether the observed range change predicts $A$ better than zero change. Separately check whether the transverse residual is centred near zero and beats a fitted template. Drop the axial component if it fails the first check. Log `along_mass` and `across_mass` separately; only the latter tests the sum constraint.

## 3. `feature_bags` — predict where a whole feature distribution goes

Make 70 queries $g$ from unit-normalized means of non-overlapping 2 × 2 source token blocks. For each query form two spatial attention maps $p_i=\mathrm{softmax}_i(g^\top x_i/0.08)$ and $q_j=\mathrm{softmax}_j(g^\top y_j/0.08)$. A query may light up many tokens. There is no token assignment. Predict a finite kernel mean embedding of the second response:

$$\phi(v)=[8v,\sin(\omega v_{xy}),\cos(\omega v_{xy})]_{\omega\in\{8,24\}},$$
$$h=\sum_i p_i\phi(U(a_i Z_i+t)),\qquad h^*=\sum_j q_j\phi(U(b_j)),\qquad
L=\left\langle\rho_{0.2}(\|h-h^*\|)\right\rangle.$$

Include $8v$ once (11 channels total). The first moment measures drift; the phases respond to changes in spread and splitting even when the centroid stays fixed. Normalizing the 3D point with a 5 cm denominator floor avoids a projection singularity. Use the same averaging rule as above. Downweight single-token source bags by $1-\sum p_i^2$ and weak peaks in either view. Require compact directional distributions, appreciable transverse translation, and approximate epipolar agreement between the observed centroids. No predicted visibility mask can turn off the loss.

**Shortcut and gradient.** For $v=U(a_i Z_i+t)$ outside the floor, $\partial v/\partial\ell_i=-(I-vv^\top)t/\|a_iZ_i+t\|$. Thus each contributing depth controls the observed angular shift, with strength set by metric transverse motion. Multiple depths can share the same moments. Even true depths can fail if cropping, occlusion or perspective changes the normalized attention mass. Strong positional features could anchor both maps to the same place, favouring infinite depth.

**Cheapest falsification:** cache the maps on dev. Restrict to bags with nearly complete valid source LiDAR support, renormalizing that same support for every candidate. Compare the true-depth moment loss against rotation alone and a fixed template. Reject if neither comparison shows a consistent advantage across visits or if `bag_mass` vanishes. Compare the full embedding to its first three channels to test whether the extra phases help.

## Run discipline

* Fit the constant and per-patch log-depth templates on available **training** labels only. For a stronger control, optimize a shared 15 × 20 map directly on cached training observations and score it on disjoint dev visits. Use the same masks for competing predictions. Dev LiDAR is for external diagnostics only; leave the laser test split closed.
* Check a pair-only backward pass on informative examples. The plain final convolution starts at zero weights: expect head gradients first, encoder gradients through depth once the head moves. Empty gates produce a graph-connected zero. Track observation mass by visit as the shared features evolve. With gates held fixed, scaling both translations and depths together preserves vote geometry, angular moments and zero track residuals away from numerical floors.
* Starting weights are 0.06, 0.15 and 0.05 respectively, chosen for different loss units. Use equal tuning budgets and pair order. Compare place-averaged `absrel`, `size` and `absrel_oracle` to plain, `match_scale`, `affinity_pred` and the warp controls, first scarce then full.
* At batch 16 a 300 × 300 float score matrix per image costs about 5.8 MB across the batch. Votes interpolate those scalars at 16 probes per ray. Closure adds one gradient-free decoder pass. Bags use two 70 × 300 attention tables per image. No extra encoder copy or feature volume over depths. Time synchronized full steps and check peak memory on MPS against the 0.43 s plain reference before committing to 3,000 steps.
