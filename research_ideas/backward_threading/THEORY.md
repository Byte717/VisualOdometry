# Theory notes: threading a later layer back into an earlier one

Written 2026-12-24 by the lead before any T-series run. **No internet was used in this chat.** References
to prior work are from memory and marked *(mem)*; the separate literature chat checks them and writes
`LITERATURE.md`. Measured facts go in the `RESULT_T*.md` files, not here.

## 0. Symbols
- Hidden layers 1..L, output layer `out`. h_0 = x, h_k = phi_k(h_{k-1}). Plain MLP: phi_k(h) = relu(W_k h + b_k).
  Residual MLP: phi_k(h) = h + relu(W_k h + b_k) for k >= 2.
- Thread (i, j), i < j: the block B = phi_j o ... o phi_i maps the input of layer i to the output of layer j.
  u = h_{i-1}. Pass 1: z_1 = B(u). Pass t >= 2: z_t = B(c(u, z_{t-1})), with the feedback rule c:
  `rep` c = z; `add` c = u + alpha z; `lin` c = u + F z; `mlp` c = u + G2 relu(G1 z + c1) + c2.
  After T passes the rest of the net runs on z_T. T = 1 is the plain net. Code: `code/tcommon.py`.
- Cost: MACs per example (multiply-accumulates of the linear maps). Parameters: everything stored.

## 1. What a loop does to a trained net with no further training
The layers after j were trained on the distribution of z_1 = B(u). A loop hands them z_2 = B(c(u, z_1))
instead. Nothing in training made z_2 look like z_1, so the decision changes unless one of these holds:
- B o c(u, .) has z_1 as a fixed point (z_2 = z_1), e.g. B idempotent or the feedback is ignored;
- every layer is close to the identity (residual nets with small branches), so z_2 - z_1 is small;
- the later layers only use features of z that the loop leaves alone.
A plain ReLU MLP satisfies none of these by design, so **zero-shot loops should hurt, more with more
passes**; a residual net should be hurt less.

Worked example (1-D, the damage is easy to count). Inputs u uniform on [0, 1], label y = 1[u > 0.5].
Trained block B(u) = relu(2u), trained read-out: predict 1 when z > 1 (threshold u > 0.5): accuracy 1.
- `rep`, T = 2: z_2 = B(z_1) = 4u, so the read-out fires for u > 0.25. Points in (0.25, 0.5] flip:
  accuracy 0.75. T = 3: z = 8u, threshold 0.125, accuracy 0.625.
- `add` (alpha = 1), T = 2: z_2 = B(u + 2u) = 6u, threshold 1/6, accuracy 1 - (0.5 - 1/6) = 0.667.
- Residual version, B(u) = u + relu(0.1 u) = 1.1 u with read-out threshold 0.55: `rep` T = 2 gives
  1.21 u, threshold 0.4545: accuracy 1 - (0.5 - 0.4545) = 0.955. Near-identity blocks are hurt little.
The size of the damage tracks how far the block is from a fixed point: |z_2 - z_1| / |z_1| (here 1.0 for
the plain block, 0.1 for the residual one). The T-series records this ratio for every pair.

Related known fact from this project: E2 (`../partition_gradient/RESULT_E2.md`, section 6) proved that
feeding a net's own *scalar output* back for an odd number of passes cannot change a decision while the
ReLU pattern is fixed or the feedback is monotone. Threading a *hidden layer* back is not covered by that
argument: z is a vector and the block can be any piecewise-linear map, so decisions can change.

## 2. Starting fine-tuning from the trained function
With `add` (alpha = 0), `lin` (F = 0) or `mlp` (G2 = 0, c2 = 0), pass t >= 2 feeds layer i with u
again, so z_t = z_1 for all t: the looped net computes exactly the trained function at any T. Gradient
still reaches the path: dL/dF = sum over passes of (dL/dc_t) z_{t-1}^T, nonzero in general. So
fine-tuning starts at the trained net, and any change is something gradient descent chose. `rep` has no
such start: it changes the function at once (section 1), so fine-tuning `rep` must first repair damage.

Controls follow from this:
- **Same steps, no loop** (`ft-noloop`): extra training alone can help a net. A loop must beat this.
- **Same new parameters, no loop** (`ft-adapter`: h_j <- h_j + P(h_j), P shaped like the path, zero
  init): new parameters alone can help. For i >= 2 the parameter count is equal; the adapter costs
  fewer MACs.
- **Same MACs, no weight tying** (`ft-deeper`): insert (T - 1)(j - i + 1 + p) identity layers after
  layer j (p = 0, 1, 2 path layers for rep/add, lin, mlp). Identity is exact for ReLU nets because
  relu(I h + 0) = h when h >= 0 (Net2Net-style deepening, *(mem: Chen, Goodfellow & Shlens 2016)*). Same
  inference MACs as the loop for i >= 2, more parameters.
- **Untrained loop** (`ft-loop-random`): the path gets a random (He-uniform) init and stays frozen while
  the rest is fine-tuned. If this does as well as the trained path, the gain is not from learning the loop.

## 3. What a loop can add: depth without parameters
A block of d layers used T times is a depth d T computation with the parameters of depth d. MACs grow
with T; parameters do not. Two consequences:
- **Expressivity.** The number of linear regions a ReLU net can carve grows exponentially with depth and
  only polynomially with width *(mem: Montufar, Pascanu, Cho & Bengio 2014)*. A looped block can therefore
  represent functions a plain net with the same parameters cannot. Whether SGD finds them is separate.
- **Trainability.** Backprop through T passes multiplies T block Jacobians. With |dB/dz| > 1 the gradient
  can explode; with < 1 it vanishes. Input injection (`add`, `lin`, `mlp`, which re-add u every pass)
  keeps the input in reach of every pass; this is the device used by deep equilibrium models and "deep
  thinking" recurrent nets *(mem: Bai, Kolter & Koltun 2019; Schwarzschild et al. 2021; Bansal et al. 2022)*.

So the fair questions are: at **equal parameters**, does the loop's extra compute buy accuracy (vs a
plain net of the same size)? At **equal MACs**, does weight tying cost accuracy (vs a deeper untied
net, which has more parameters)? And is the gain larger on a task that needs iteration?

## 4. A task that needs iteration: pointer chasing
Input: a random function pi on n nodes (one-hot rows, n^2 numbers) and a start node s (one-hot). Label:
pi^K(s). One hop maps the current one-hot node c to pi(c): next_b = OR_a (c_a AND pi_ab). With ReLU,
AND of two bits is relu(c_a + pi_ab - 1) and OR is a sum, so **one hop needs about two layers with n^2
hidden units** (n = 6: 36 units, fits in width 64). A plain 5-layer MLP of width 64 can therefore do about
two hops exactly; K = 4 hops need either more depth or a large width (tabulating pairs of hops needs
about n^3 units per layer). A looped 2-layer block that re-reads pi every pass (input injection: u must
still carry pi) can do one hop per pass, so T = K passes suffice at any K. `rep` without injection must
carry the 36 bits of pi in z from pass to pass as well.
**Prediction**: at equal parameters, loops with injection beat plain nets at K >= 3; at K = 2 there is
nothing to gain. This is a positive control built to favour loops; a failure here would be informative.

## 5. Cost table (5 hidden layers of width 64, 20 inputs, 1 output)
- Plain: MACs 20*64 + 4*64^2 + 64 = 17,728; parameters 17,728 + 321 biases = 18,049.
- Thread (2, 5), T = 3, `mlp` path: block = layers 2..5 = 4 * 4096 = 16,384 MACs per extra pass, path
  2 * 4096 = 8,192 per extra pass. MACs = 17,728 + 2 * (16,384 + 8,192) = 66,880 (3.8 x plain);
  parameters 18,049 + 8,320 = 26,369 (1.46 x).
- `rep`, same thread: MACs 17,728 + 2 * 16,384 = 50,496 (2.8 x); parameters unchanged.
- FLOP-matched untied control for `rep` (2, 5), T = 3: 5 + 2 * 4 = 13 hidden layers: MACs 50,496,
  parameters 18,049 + 8 * 4,160 = 51,329.
Training cost per step is about 3 x MACs x batch.

## 6. Prior work this resembles (from memory, to be checked by `LITERATURE.md`)
- Weight-tied depth / looping: Universal Transformer (Dehghani et al. 2019), ALBERT's cross-layer
  sharing (Lan et al. 2020), looped transformers (Giannou et al. 2023; Yang et al. 2024), recurrent-depth
  language models with test-time compute (Geiping et al. 2025), "deep thinking" nets that extrapolate to
  harder mazes and prefix sums with more iterations (Schwarzschild et al. 2021; Bansal et al. 2022), deep
  equilibrium models (Bai et al. 2019), adaptive computation time and PonderNet (Graves 2016; Banino et
  al. 2021) *(mem)*.
- Feedback / top-down connections: Feedback Networks (Zamir et al. 2017), recurrent residual nets as
  shallow recurrent nets (Liao & Poggio 2016), CORnet-S (Kubilius et al. 2019), recurrent convolutional
  nets (Liang & Hu 2015), predictive coding nets *(mem)*.
- Turning a trained net into a looped one: relaxed recursive transformers that share layers of a
  pretrained model and add per-loop LoRA (Bae et al. 2024); repeating layers of trained LLMs ("layer
  duplication") *(mem)*.
The owner's two-part version (thread j -> i in an already trained net; optionally new layers on the
backward path) is closest to the "convert a trained net into a looped one" line plus feedback adapters.
