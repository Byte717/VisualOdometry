# VisualOdometry

## Depth models in this repository

| Model | Where | What it is |
|---|---|---|
| Small chunk model | [`depthModel/`](depthModel/), trained by [`train/train.py`](train/train.py) | 128×128, distance-conditioned patch transformer with optional RGB refiner (this document) |
| DepthModelMax | [`depthModelMax/`](depthModelMax/README.md) | 206M-parameter scaled-up copy of the chunk model; kept unchanged as a baseline |
| **DepthModelMax V2** | [`depthModelMax/v2/`](depthModelMax/v2/README.md) | Pretrained DINOv2 (Large/Giant) teacher whose primary head learns distance-conditioned ratio queries S(q, x) from one shared backbone pass and recovers metric depth by a differentiable ratio-curve fit, then an RGB-guided refiner. Direct, bins, and mixture heads remain as ablations. DDP/FSDP2 time-budgeted training, remote `tmux` scripts in [`scripts/`](scripts/) |

Quick start for V2 on the GPU workstation (details in the [V2 README](depthModelMax/v2/README.md)):

```bash
./scripts/max setup
./scripts/max data
./scripts/max train --run query_teacher
./scripts/max status
```

The existing small refined model scores AbsRel 0.363, RMSE 1.027 m, and
δ1 0.453 on the full 654-image NYU official test (raw metric depth, Eigen
crop, native resolution; `reports/v2-baseline-small-refined/`). That is the
reference point for V2.

NYU data note: the Ultralytics archive is 441 MB (not 1.5 GB). Both trainers'
caches (`train/data_nyu/`, `depthModelMax/data/nyu_depth_v2/`) can be checked
and repaired with
`python -m depthModelMax.v2.data.prepare --datasets nyu --repair-legacy`.

## Small chunk model

This document describes the smaller, chunk-based depth model in
[`depthModel/`](depthModel/) and the way [`train/train.py`](train/train.py)
trains and evaluates it. The separate, larger `depthModelMax` has its own
[README](depthModelMax/README.md).

## What the model predicts

The model receives an RGB image and a distance query $d$. It returns an
image-sized map $M(I,d)$: each pixel says how closely that pixel's depth
matches the queried distance. Larger values indicate a closer match.

For example, given an image and $d=2$ meters, the result is one map for the
2-meter query. The model can be queried again at other distances; a depth map
is recovered from the resulting collection of maps, as explained below.

Although the code uses names such as `probabilityMaps`, these values are
**compatibility scores**. They are sigmoid outputs trained toward the ratio
function below; they are not guaranteed to be calibrated probabilities or to
sum to one across distances.

The main path is:

```text
normalized RGB image ──> patches ──> image tokens ──┐
                             position codes ────────┼──> global attention
queried distance ──> distance encoder ──────────────┘
    ──> decode each token into a patch ──> stitch patches into logits
    ──> optional RGB-guided refiner ──> sigmoid ──> one compatibility map
```

### Configurations

The values below come from [`ModelConstants.py`](depthModel/ModelConstants.py).
The refiner is a separate configuration: it uses the 16-pixel-patch model so
that it can start from that model's saved checkpoint.

| Setting | Default model | Refiner model |
|---|---:|---:|
| Patch width and height | 8 pixels | 16 pixels |
| Token dimensions | 192 | 192 |
| Attention heads | 6 | 6 |
| Attention layers | 6 | 6 |
| Attention MLP ratio | 4 | 4 |
| Image-guided refiner | Off | On; 16 hidden channels, 3 × 3 kernels |

The trainer currently resizes its images and depth labels to 128 × 128 pixels.
At that size the default model has 256 patches and the refiner model has 64.
`MaxImageDims` is stored by the model, but the current `forward()` does not
use it to resize an image or enforce a maximum.

## 1. Normalize the image and make patches

The trainer converts RGB values from 0–255 to floating-point values and
normalizes each channel. Model callers must provide the same normalized RGB
format; `DepthModel.forward()` does not normalize the image itself.

```python
# train/train.py: prep()
images = (torch.from_numpy(rgb).to(DEV).permute(0, 3, 1, 2).float() / 255 - 0.45) / 0.25
```

In math, for an RGB channel value $I$:

$$
I_{\text{normalized}} = \frac{I/255 - 0.45}{0.25}.
$$

The image is padded on the bottom and right when necessary, then split into
non-overlapping square patches. If an image has height $H$, width $W$, and
patch size $P$, the number of patches is

$$
N = \left\lceil\frac{H}{P}\right\rceil
    \left\lceil\frac{W}{P}\right\rceil.
$$

For example, a 128 × 128 image with $P=16$ gives $8 \times 8=64$ patches.
The following excerpt is from [`chunking.py`](depthModel/components/chunking.py):

```python
padHeight = (chunkSize - height % chunkSize) % chunkSize
padWidth = (chunkSize - width % chunkSize) % chunkSize
image = F.pad(image, (0, padWidth, 0, padHeight))

chunks = image.unfold(2, chunkSize, chunkSize)
chunks = chunks.unfold(3, chunkSize, chunkSize)
chunks = chunks.permute(0, 2, 3, 1, 4, 5)
chunks = chunks.reshape(batchSize, numRows * numCols, channels, chunkSize, chunkSize)
```

For a batch of $B$ images, the result has shape `(B, N, 3, P, P)`.
The implementation pads with zeros in the normalized image space.

## 2. Encode each patch as a token

A **token** here is a list of 192 learned features describing one patch.
The patch encoder first applies a convolution and max-pooling layer, then
flattens the result and passes it through three linear layers with ReLU
activations. The same encoder is used for every patch.

The spatial size after the convolution and pooling is

$$
s = \left\lfloor\frac{P-2}{3}\right\rfloor.
$$

For $P=16$, $s=4$, so the flattened vector has $64 \times 4 \times 4=1024$
values. For $P=8$, $s=2$, giving $64 \times 2 \times 2=256$ values.
From [`ChunkEncoder.py`](depthModel/components/ChunkEncoder.py):

```python
side = (chunkDim - 2) // 3
self.encoder = nn.Sequential(
    nn.Conv2d(in_channels=3, out_channels=64, kernel_size=5, stride=1, padding=1),
    nn.MaxPool2d((3, 3)),
    nn.Flatten(),
    nn.Linear(64 * side * side, 1024),
    nn.ReLU(),
    nn.Linear(1024, 512),
    nn.ReLU(),
    nn.Linear(512, self.tokenDim),
    nn.ReLU(),
)
```

The patches are flattened into the batch dimension while passing through the
encoder, then rearranged into `(B, N, 192)`:

```python
# depthModel/model.py: DepthModel.forward()
chunks = chunkImage(images, self.chunkDim)
tokens = self.chunkEncoder(chunks.flatten(0, 1)).reshape(batch, -1, self.tokenDim)
```

## 3. Add position and distance information

### Position

Attention needs to know where each patch belongs in the image. The model
creates a fixed position code from the patch's grid row $y$ and column $x$.
It uses several sine and cosine waves at different frequencies. With token
dimension $D=192$, there are $D/4=48$ frequencies:

$$
f_k = \frac{1}{10000^{k/(D/4)}}, \qquad k=0,\ldots,D/4-1.
$$

For each patch, the model joins the lists
$\sin(yf_k)$, $\cos(yf_k)$, $\sin(xf_k)$, and $\cos(xf_k)$ to make its
192-value position code. From [`model.py`](depthModel/model.py):

```python
rows = (height + self.chunkDim - 1) // self.chunkDim
cols = (width + self.chunkDim - 1) // self.chunkDim
freq = 1.0 / 10000 ** (torch.arange(self.tokenDim // 4, device=images.device) / (self.tokenDim // 4))
y = (torch.arange(rows, device=images.device)[:, None, None] * freq).expand(rows, cols, -1)
x = (torch.arange(cols, device=images.device)[None, :, None] * freq).expand(rows, cols, -1)
positions = torch.cat((y.sin(), y.cos(), x.sin(), x.cos()), dim=-1).reshape(rows * cols, self.tokenDim)
```

### Distance

The scalar query distance $d$ is turned into a 192-value vector by a small
learned network. It is the **same distance vector for every patch** in that
image for this query. From [`DistanceEncoder.py`](depthModel/components/DistanceEncoder.py):

```python
self.encoder = nn.Sequential(
    nn.Linear(1, tokenDim),
    nn.ReLU(),
    nn.Linear(tokenDim, tokenDim),
    nn.ReLU(),
)
```

For patch $i$, its attention input is the element-by-element sum

$$
z_i = \text{image token}_i + \text{position code}_i + \text{distance vector}(d).
$$

```python
# depthModel/model.py: DepthModel.forward()
tokens = tokens + positions.to(tokens.dtype) + self.distanceEncoder(distances[:, None])[:, None]
```

The trainer samples queries in the configured 0.5–10 meter interval. The
network itself is not restricted to that interval, but values outside the
training range are not covered by this training setup.

## 4. Mix patch information with global attention

The six attention blocks let a patch use information from every other patch.
The model uses **global self-attention**: there is no explicit extra weighting
for nearby patches. The fixed position codes supply location information.

For one attention head, each input token produces a **query** vector $q_i$,
a **key** vector $k_i$, and a **value** vector $v_i$. These are learned
projections of the token. (This attention query vector is different from the
physical distance query $d$.)

To update patch $i$, first compare its query with each patch's key. A dot
product is the sum of the element-by-element products of the two vectors:

$$
s_{ij} = \frac{q_i \cdot k_j}{\sqrt{D_h}}.
$$

Each of the six heads has $D_h=192/6=32$ features. Next, softmax turns the
scores into weights: it takes the exponential of each score and divides by
the sum of those exponentials. The weights across all patches add to one.

$$
a_{ij}=\frac{e^{s_{ij}}}{\sum_k e^{s_{ik}}},
\qquad
\text{attention output}_i = \sum_j a_{ij}v_j.
$$

In other words, the output for patch $i$ is a weighted combination of value
vectors from all patches. Multiple heads learn different comparisons; their
outputs are combined by `MultiheadAttention`.

Each block also has layer normalization, a feed-forward network, and
**residual connections**: the incoming token is added back so the block can
make a change without discarding the original information. From
[`AttentionStack.py`](depthModel/components/AttentionStack.py):

```python
h = self.norm1(x)
x = x + self.attention(h, h, h, need_weights=False)[0]
return x + self.mlp(self.norm2(x))
```

The block's feed-forward network expands 192 features to $192 \times 4=768$
features, applies GELU, then projects back to 192:

```python
self.mlp = nn.Sequential(
    nn.Linear(dim, dim * mlpRatio),
    nn.GELU(),
    nn.Linear(dim * mlpRatio, dim),
)
```

## 5. Decode and stitch the patches

After the final attention block, each token is decoded separately into
$P \times P$ **logits**. A logit is an unrestricted number; it has not yet
been converted to a value between zero and one.

```python
# depthModel/components/ChunkDecoder.py
self.decoder = nn.Sequential(
    nn.Linear(tokenDim, tokenDim),
    nn.ReLU(),
    nn.Linear(tokenDim, chunkDim * chunkDim),
)
```

The decoded patches are rearranged into an image and any padding is cropped.
The snippet below is from [`stitching.py`](depthModel/components/stitching.py):

```python
image = chunks.view(chunkRows, chunkCols, chunkDim, chunkDim)
image = image.permute(0, 2, 1, 3)
image = image.reshape(chunkRows * chunkDim, chunkCols * chunkDim)
return image[:height, :width]
```

Because each patch is decoded separately, neighboring patch borders can
produce visible seams even though their tokens exchanged information through
attention.

## 6. Optional image-guided refiner and sigmoid

When the model is constructed with `refine_decoder=True`, the stitched logit
map and the normalized RGB image are concatenated. This creates four input
channels: one for the coarse logits and three for RGB. A small convolutional
network examines neighboring pixels, including pixels on opposite sides of a
patch boundary, and predicts a correction.

If $L$ is a stitched logit and $R(L,I)$ is the learned correction, the refined
logit is

$$
L_{\text{refined}} = L + R(L,I).
$$

This is a learned residual correction, not a fixed blur. Its final layer is
initialized to zero, so a newly initialized refiner makes no correction. When
the matching saved 16-pixel checkpoint is loaded, it therefore starts with
the same output as that checkpoint before fine-tuning.

```python
# depthModel/components/ChunkDecoder.py: ImageGuidedRefiner
inputs = torch.cat((logits[:, None], image), dim=1)
return logits + self.correction(self.features(inputs))[:, 0]
```

```python
# depthModel/model.py: DepthModel.forward()
logits = torch.stack([stitchChunks(patch, (height, width), self.chunkDim) for patch in patches])
result = torch.sigmoid(self.refineLogits(logits, images))
```

Without the refiner, `refineLogits()` returns the original stitched logits.
In either configuration, sigmoid converts each final logit $L$ into a score:

$$
\sigma(L) = \frac{1}{1+e^{-L}}.
$$

For one image and one scalar distance, `forward()` returns `(H, W)`. For a
batch, it returns `(B, H, W)` when given one shared scalar distance or one
distance per image. `cachedTokens` can store encoded tokens, but `forward()`
does not automatically reuse them on a later call.

## 7. Training target and loss

The trainer samples distances from a mixture of corner points, random valid
pixels, occupied depth ranges, and additional distances spanning the configured
interval. Some categories can contain fewer samples when the image has too few
valid pixels or no depths in a particular range. Validation queries are fixed
per image so validation losses can be compared across epochs.

For a valid reference depth $z$ at a pixel and a query distance $d$, the target
is the **ratio**

$$
T(z,d)=\min\left(\frac{z}{d},\frac{d}{z}\right).
$$

Both numbers are positive. When $z=d$, the target is 1. If $z=2$ m and
$d=4$ m, the two ratios are $0.5$ and $2$, so the target is $0.5$. This is
not a Gaussian target.

```python
# train/train.py: queryPairs()
return [
    (np.where(valid, np.minimum(values / distance, distance / values), -1.0), distance)
    for distance in distances
]
```

The value `-1` marks invalid pixels and is excluded from the loss. The model
is trained using mean squared error over valid query pixels. With the default
`POS_W = 0`, each valid pixel has equal weight:

$$
\text{loss}=\frac{1}{K}\sum_{\text{valid pixels}}\left(M(I,d)-T(z,d)\right)^2,
$$

where $K$ is the number of valid query pixels in the batch. The code also
supports optional target-dependent weighting when `POS_W` is nonzero:

```python
# train/train.py: lossChunks()
valid = target >= 0
weights = 1 + POS_W * target
loss = torch.where(valid, weights * (pred - target).square(), 0).sum()
(loss / total_pixels).backward()
```

Queries are processed in small groups to reduce memory usage; their gradients
accumulate before the optimizer takes one step. The refiner experiment starts
from the saved 16-pixel checkpoint and uses the learning rate in
`Constants.RefinerConstants`.

## 8. Recover depth from several query maps

To get one depth value per pixel, the evaluator queries several distances
$d_1,\ldots,d_Q$ and tests candidate depths $c$ on a 0.05-meter grid. For each
candidate, it computes the same ratio curve that the model was trained to
predict:

$$
T(c,d_q)=\min\left(\frac{c}{d_q},\frac{d_q}{c}\right).
$$

It selects the candidate whose curve is closest to that pixel's predicted
scores, using squared error:

$$
\hat z = \operatorname*{argmin}_{c}\sum_q
\left(M(I,d_q)-T(c,d_q)\right)^2.
$$

The implementation in [`endpoints.py`](depthModel/endpoints.py) calculates an
equivalent `argmax`. Expanding the square gives $M^2-2MT+T^2$; the sum of
$M^2$ is the same for every candidate, so it can be omitted when choosing the
best one:

```python
ideal = torch.minimum(
    candidates[None] / distances[:, None],
    distances[:, None] / candidates[None],
)
probabilities = probability_maps.permute(0, 2, 3, 1).reshape(-1, distance_count)
best = (2 * probabilities @ ideal - (ideal ** 2).sum(0)).argmax(1)
return candidates[best].view(batch, height, width)
```

The default evaluation uses 16 evenly spaced distance queries from 0.5 to
10 meters. The candidate grid controls the recovered depth resolution; the
queries and the candidate grid are different things.
