# Can the second view correct a single-photo depth error?

Run **`sweep_agree` first**. Its most useful result would be a reliable correction on a photo where a trained `plain` model is already close. Check that before paying for 3,000 steps. **`masked_transport`** is the more expensive JEPA experiment: can surrounding context predict which embedding a hidden patch will reach in another view?

Both are exploratory, scarce-label **U** arms. They inherit `DenseDepth` supervision, parameters and `predict` unchanged. Training adds `self.weight * pair_loss_raw`. Deployment uses one ordinary unmasked RGB pass, with no camera, partner, retrieval, calibration fit or added parameters. These are hypotheses; there are no new measurements here.

## Why combine these signals?

* `jepa_motion` and `jepa_which_motion` can learn the effect of motion on an average room without improving the depth head. `jepa_mask` can learn semantics without metres. Here the **only live output** in the pair objective is the actual dense depth. A fixed geometric predictor scores where each source site should land.
* `photo_warp` has real evidence in its favour: the supplied true-depth check gives 0.071 versus 0.144 for doubled translation. But it measures alignment at the right answer. At an initial 2 m, a local warp can hit the wrong surface or lose its gradient to auto-masking. `latent_warp` also needs a useful local slope. Search the full ray on the observation side, independently of the current prediction.
* `match_scale` and `ray_closure` can lose several pixels to token quantization. `affinity_pred` can give mass to unrelated parts of the frame. `plane_votes` can find a side of a cut without locating the surface. Use DINO for context, a small brightness pattern for localization, and the known epipolar line for the search. Preserve alternative depths and measure how much they disagree.
* In `jepa_render` a learned feature correction and live feature values can improve the score. The second experiment here scores a predicted transport distribution against **detached** values. Its absolute depth term still works if all distant descriptors look equally wrong.

## Shared observation: how far along the ray?

For patch centre $u_i$ in continuous pixels and partner $v$, let $a=R_{1v}K_1^{-1}u_i$, $t=t_{1v}$, $Z_k=0.25\,2^{k/12}$ m, $k=0,\ldots,72$, $d_k=\log Z_k$. These are optical-axis depths. For each hypothesis project

$$
X_k=a Z_k+t,\qquad p_k=\pi(K_v X_k),\qquad
J_k=\left\|\operatorname{diag}(f_x,f_y)(a_{xy}t_z-a_z t_{xy})\right\| Z_k/X_{k,z}^2 .
$$

$J$ is pixels per unit log depth. With $f=224$ px and a 0.1 m lateral move, $J=5.6$ at 4 m: a 3 px error is about 54% in log depth. A long forward move at the epipole gives $J=0$. Baseline alone cannot set confidence.

1. **Feature evidence $C_k$.** Take tap 2, subtract the image token mean and, for batches of at least four, the residual batch mean per position in each stream. Unit-normalize. Bilinearly interpolate the source token's cosine scores on the partner lattice at $p_k$. Batch centring reduces a shared position code; it can also subtract real recurring layout.
2. **Local evidence $A_k$.** Smooth luminance with a 5 × 5 mean. Take nine samples at offsets $\{-4,0,4\}^2$ px around $u_i$. Project **each ray** at the same source $Z_k$, so the stencil undergoes rotation and perspective. Subtract each nine-vector's mean, divide by its norm floored at 0.06, and take their dot product. This handles much of the independent gain/offset jitter. Clipping, shadows, slopes and depth edges still hurt. Require all filter footprints in frame, all target depths above 5 cm and the centre inside the target token centres.
3. **Detached target.** On valid bins compute

$$
q_k=\operatorname{softmax}_k(C_k/0.085+A_k/0.18),\quad
\mu=E_q[d],\quad s^2=E_q[(d-\mu)^2].
$$

With $[x]=\operatorname{clip}(x,0,1)$, the observation mass is

$$
m=\frac{\mathbf1_{\#\mathrm{valid}\ge5}}{1+s^2/0.22^2}
 E_q\left[
 \left[\frac{C-0.10}{0.32}\right]
 \left[\frac{A-0.35}{0.50}\right]
 \frac{J^2}{J^2+12^2}\right].
$$

The factors require both cues **at the same depth**. These scores are correlated and the width is a heuristic uncertainty estimate. A confident repeated pattern can still win. The model cannot raise a learned variance, push a prediction off screen or shrink its own search window to avoid a gradient. Online features can drift between steps. The sweep covers 0.25–16 m inside the 0.1–20 m scoring range; inspect pile-up at both ends and at visibility boundaries.

### Baseline curriculum and additional views

Keep the ordered pair stream. For baseline $b=\|t\|$ and step $n$ use

$$
c_v=1-0.65(1-[2n/3000])[(b-0.25)/0.45].
$$

Early on, prefer overlap while $J$ discounts tiny parallax. A 0.7 m edge starts at 35% and reaches full weight at step 1,500. Every edge can contribute at calibration. For each source site compute the mass-weighted variance $V_i$ of $\mu_{iv}$ across partners, zero with one partner. Within each photo set

$$
w_{iv}=\frac{m_{iv}c_v}{\max(4,\sum_{j,v'}m_{jv'})(1+V_i/0.12^2)},\quad
w_i=\sum_v w_{iv},\qquad Q_i=\frac{\sum_v w_{iv}q_{iv}}{w_i}.
$$

Use zero for empty rows. The denominator precedes the curriculum and disagreement penalties so they survive normalization. Two equally strong views differing by 0.24 in log depth halve that site's weight. A missing view with zero mass has no veto. A mixture limits the authority of correlated adjacent frames; it can preserve a wrong peak.

**What actually runs:** `PairSampler` supplies independent ordered pairs, separate colour jitter and no frame IDs. Each default example uses one partner. Both arms also accept `image3, K3, R13, t13` in the same dictionary, where $X_3=R_{13}X_1+t_{13}$ for the **exact same anchor**. No batch adjacency assumption, memory bank or sampler change. The third image costs one more gradient-free encoder pass and sweep.

**Separate multi-frame experiment:** before a new queue, join two admissible training edges by exact source row within one video, sharing its augmentation. Prefer one 0.1–0.3 m edge and one 0.3–1.0 m edge with different transverse directions. Measure eligible visits first. Compare fusion with independent losses on those same two edges using the same anchor forward, and with the better single-baseline policy fixed on train. Equalize partner exposures and report unique anchors and time. Never infer a third pose from similar images. Falsify fusion offline if disagreement fails to predict larger depth errors or suppression hurts the correction check below. Compare the curriculum with constant $c=1$ and its time reversal; reversal preserves the scheduled average for a fixed baseline. If wide edges are already as reliable early and supply most far-depth information, delaying them is risky.

## 1. `sweep_agree`: predict absolute depth and scene differences

Let $\ell_i$ be the mean of the predicted **log** depths over a 14 × 14 patch, $\rho(x)=\sqrt{x^2+0.08^2}-0.08$. Both arms use

$$
L_0=B^{-1}\sum_{b,i} w_{bi}\,E_{Q_{bi}}\rho(\ell_{bi}-d).
$$

Its log-depth derivative before weighting is $E_Q[(\ell-d)/\sqrt{(\ell-d)^2+0.08^2}]$. A far miss still gets a bounded correction. Each pixel receives a 196th share before the head clamp. For two separated modes this favours the more probable side more strongly than regression to their mean.

Now compare **different source images at exactly the same patch index**. Put $r_{bi}=\ell_{bi}-E_{Q_{bi}}d$ and add

$$
L_{\rm gap}=\frac{1}{2B}\sum_{i,b,c}
\frac{w_{bi}w_{ci}}{\sum_j w_{ji}}\rho(r_{bi}-r_{ci}).
$$

This is continuous ratio supervision from unlabelled views. The comparison uses the full batch, with no need to observe opposite votes at one preselected cut. A fixed map $\ell_{bi}=h_i$ cancels exactly, as does any common position bias. At 1.5 and 3 m a perfect teacher asks for a gap of $\log 2$; every fixed room gives zero gap and receives opposite per-image forces. Only $L_0$ fixes common scale. Singleton sites give no contrast. Frame identity, recurring furniture and correlations between visit and baseline can still predict the gap. A systematic error in the mean of a bimodal teacher can hurt this term.

**Cheapest falsification:** cache a few dozen batches of permitted **scarce training** anchors with measured depth, ordinary jitter and a frozen `plain` checkpoint. Keep labels outside the arms. Use valid patch interiors with at least 75% coverage and log-depth standard deviation below 0.10. For each loss separately compute $g=\partial L/\partial\ell$ on cached predictions. For patch log truth $y$, the derivative of patch AbsRel in direction $-g$ is

$$
-\operatorname{sign}(\ell-y)\exp(\ell-y)\,g .
$$

Average including zero support, then by visit. Require a negative derivative for the combined loss and for the proposed gap contribution on most visits. Check near/far separately. Shuffle teacher rows **across images at the same position**, moving confidence with them. If shuffling works equally well, or the measured gap sign is at chance for true gaps above 0.2, drop the scene-difference claim. This tests output directions; shared parameter updates can behave differently. Repeat on synthetic ±20% perturbations of truth if the checkpoint has memorized these anchors.

## 2. `masked_transport`: predict the embedding reached by a hidden patch

Build the observations from full images without gradients. Run the live source encoder with 2 × 2 holes in a 4 × 4 repeating tile, cycling all 16 offsets by step and batch row. Roughly a quarter of patches are hidden. The supervised branch stays unmasked. The student sees context and predicts $\ell$; the fixed readout assigns probability on the valid depth bins:

$$
P_{ivk}\propto \exp[-(d_k-\ell_i)^2/(2\cdot0.15^2)] .
$$

Let $Y_{ivk}$ be the bilinear mixture of **third-tap** target tokens at $p_k$, centred and normalized before interpolation. Predict their mean under $P$ and compare with the observed mean under $q_v$. Add to $L_0$

$$
L_{\rm emb}=\frac{0.10}{B}\sum_{b,i,v}w_{biv}(0.5+2\,\mathbf1_{\rm hidden})
\left\|\sum_k(P_{bivk}-q_{bivk})Y_{bivk}\right\|^2 .
$$

This is a JEPA-style prediction with a fixed geometric readout. Target features define the scoring metric on transported locations. They never enter the source depth network. If $H=E_P Y$, then $\partial H/\partial\ell=\operatorname{Cov}_P(Y,d)/0.15^2$. The feature term emphasizes changes in **what the ray sees**. A repeated descriptor, saturated endpoint or broad feature plateau can erase that gradient. $L_0$ gives a long-range signal there. The third tap shares the backbone with the matching tap, so success on this loss alone is weak evidence. Masking can remove the very size cue needed for depth or encourage an average hidden room.

**Cheapest falsification:** on the same cached anchors, evaluate $L_{\rm emb}$ alone with fixed gates at true depth, 0.8×, 1.25× and a per-position template fitted on other scarce train visits. Require lower loss at truth on most visits and a corrective derivative on both perturbations. Check hidden sites separately. Compare the gradient direction with $L_0$; if it is redundant or reliably worse, skip this extra pass. The training controls are masked $L_0$ alone and unmasked $L_0+L_{\rm emb}$, matching observations and calibration. Score every arm unmasked.

## Checks before committing the queue

* **Metres:** for interior peaks, multiplying $t$ by two moves the same evidence by exactly 12 bins toward larger depths since $p(2Z,2t)=p(Z,t)$. Freeze common support and the curriculum for this diagnostic. Check it on cached scores. Pure rotation, flat stencils and no overlap should give a finite graph-connected zero. On informative examples check pair-only head gradients first; the zero-initialized final convolution blocks earlier layers through depth until it moves.
* **Reliability:** log raw `pair`, `anchor`, weighted internal `aux`, pre-schedule `pair_mass`, post-normalization `effective_mass` and weighted `log_width`. Check error by width, baseline, $J$, visit and valid-bin count. Compare each cue alone and uniform confidence on common support. Reject the confidence story if narrow, high-mass targets are no more accurate than broad ones. Track concentration of mass across visits and target drift. A narrow bad match repeated in both views survives every agreement test.
* **Controls:** include `plain`, `photo_warp`, `latent_warp`, `plane_votes`, `match_scale` and unmasked $L_0$ alone. For a matched direction-only control replace $t$ by its unit direction times a single training median length **before every operation**, including masks, weighting and schedule. Check baseline predictability from rotation and direction and permute lengths within overlapping motion strata. Compare absolute scale error and oracle-rescaled AbsRel as diagnostics. No claim of learning metres follows merely from sensitivity to pose.
* **Budget:** one live source pass, one detached partner pass, plus a detached full source for masking. At batch 16 a float32 300 × 300 matrix per example totals 5.76 MB; a 73 × 9 sweep over 300 sites totals 12.6 MB per scalar field. Several coexist. Only scalar maps use forward `grid_sample` with zero padding. Transport scatters four interpolation weights per bin before multiplying by token values. Measure synchronized full-step time, peak MPS memory and gradient norms at both schedule endpoints before a full run.
* **Selection:** freeze this as a separate exploratory queue per `PREREG.md`. Fix code, manifest, sampler, controls and seed. Use G3 once per arm on training batches (pair gradient 0.25× label gradient); the constructor's 0.1 is a placeholder. No weight sweep or later recalibration. Run 3,000 steps, batch 16. Rank by raw dev visit-mean AbsRel, keeping full-label and K tables separate. Require ≥0.005 gain over `plain`; repeat only the best qualifying challenger, `plain` and controls on seeds 1, 2, 3. Require mean gain ≥0.005 and positive on at least two. Retain failures. No selection on interim scores, NYU or iBims. Read laser test once for locked checkpoints; require positive lower bounds of paired 95% visit intervals in order against `plain`, photometric warping, then direction-only.
