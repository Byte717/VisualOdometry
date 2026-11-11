# Depth Model Max

> The pretrained-backbone successor, **DepthModelMax V2**, is in
> [`v2/`](v2/README.md). This original Max model is unchanged and kept as a
> baseline.

This is an independent, larger copy of `depthModel` for the new computer. The
model changes are marked with inline comments in `ModelConstants.py` and
`model.py`. It retains the original corner-query ratio targets and the same
`probabilitiesToDepth` fitting function.

## Run

Copyable SSH commands are also collected in `examples.sh`.

For measured indoor depth, download and prepare NYU Depth V2 from the project
root (a 441 MB download, plus space for extracted files and the processed
arrays):

```text
python depthModelMax/train.py download --dataset nyu
```

Then train and evaluate the held-out test split:

```text
python depthModelMax/train.py train --dataset nyu
python depthModelMax/train.py test --dataset nyu
```

Training also downloads/prepares the data if needed. The source is Ultralytics'
[NYU PNG conversion](https://docs.ultralytics.com/datasets/depth/nyu-depth-v2/).
It supplies 795 training images and 654 test images, with metric depth stored
in millimeters. We hold out 10% of the 795 training images for validation and
checkpoint selection, and never use the 654 test images during training. The
validation subset is image-random, so it is not guaranteed scene-disjoint. NYU
is a small indoor dataset; it is not sufficient by itself for frontier-level
generalization. Ultralytics lists this dataset as CC BY-NC-SA 3.0; review its
terms and cite the original NYU authors before using or sharing it.

The test command reports raw-scale, pixel-weighted errors after resizing to
128 x 128 and masking values outside 0.5–10 m. It does not implement the
official benchmark protocol and its figures are not directly comparable to
published aligned, full-resolution benchmark results.

For the original teacher-label workflow, place images under `train/Images/`:

```text
python depthModelMax/train.py
```

The default teacher workflow uses the same YOLO teacher, 128 x 128 image-processing steps, and
`train/data/` arrays as `train/train.py`. If the arrays are absent it creates
them using the original labeling process. It saves a separate model checkpoint
at `depthModelMax/depthModelMax.pt` and a live report in `depthModelMax/reports/`.
Configure paths at the top of `train.py`
if the images or teacher weights are elsewhere. Install a CUDA-enabled PyTorch
build, OpenCV, NumPy, tqdm, and a compatible Ultralytics release; the existing
labeling code requires Ultralytics 8.4.104 or newer.

To label your images with a larger teacher instead, use:

```text
python depthModelMax/train.py --teacher-model yolo26x-depth.pt
python depthModelMax/train.py eval --teacher-model yolo26x-depth.pt
```

This teacher produces pseudo-labels rather than sensor ground truth and may
need additional download time and GPU memory. Its generated labels and
checkpoint are isolated by model argument, so they do not overwrite or reuse
the default teacher's cache. Using the same argument later reuses that cache;
choose a different path/name if replacing the contents of the weights file.
The trainer prints the teacher checkpoint path. To initialize a subsequent NYU
run from it:

```text
python depthModelMax/train.py train --dataset nyu --init-from PATH_TO_TEACHER_CHECKPOINT
```

This loads model weights and starts a fresh optimizer; it does not resume
optimizer state or mix both datasets in one run.

To evaluate an existing Max checkpoint with the same labeled data and split:

```text
python depthModelMax/train.py eval
```

The weights are specific to the Max architecture and cannot be loaded into the
original smaller model. Run the Max model's ordinary forward method with RGB
images normalized as `(rgb / 255 - 0.45) / 0.25`. A single image and scalar
query returns an H x W map; batches with distances shaped (B, Q) return
(B, Q, H, W).

## GPUs and memory

When at least two CUDA devices are visible, `torch.nn.DataParallel` splits each
image batch across them and gathers gradients. The default `BATCH = 2` is the
total number of images, so with two GPUs each normally receives one image.
The last batch may use fewer GPUs. Queries are evaluated in groups of
`QUERY_CHUNK = 4`, with gradients accumulated before one optimizer step. This
retains the original mean loss across real queries while keeping peak memory
lower. Each chunk re-encodes the image, which trades speed for lower memory.
Bfloat16 is enabled on CUDA devices that report support.

Two 3090s have separate memory; they do not form one 48 GB allocation. If a
model is replicated for data parallelism, its weights must fit on each card.
The default 1024-wide, 16-layer model has 206,009,856 parameters. Its FP32
weights, gradients, and two Adam moment tensors alone total about 3.07 GiB on
the primary GPU; activations, temporary tensors, CUDA allocations, gathered
outputs, and optimizer overhead add to this. This is not a measured peak or a
guarantee that the model fits. More parameters also do not guarantee greater
accuracy; compare models on held-out data.

If a batch runs out of memory, reduce `QUERY_CHUNK` first. Batch size 1 can run on
only one GPU at a time. The training script also supports one GPU or CPU, but
the default model can be slow on CPU. Check that both GPUs are active and test
a short run on the new machine before committing to the full training run.

The teacher workflow uses the same deterministic image-level split as the
original trainer. If images include neighboring video frames, split by recording
or scene for a more trustworthy accuracy estimate. Evaluation against teacher
targets measures agreement with that teacher.

## Architecture and math

This section describes the implementation in [`model.py`](model.py), its
components, and [`train.py`](train.py). It describes the Max model; the
smaller model's optional image-guided refiner and newer query sampler are not
part of this implementation.

### What the model predicts

Given an RGB image $I$ and a distance $d$, the model returns an image-sized
map $M(I,d)$. Each pixel's value is intended to indicate how closely that
pixel's depth matches the distance query. A higher value indicates a closer
match. For example, a query of $2$ meters produces one compatibility map for
that distance.

Despite names such as `probabilityMaps`, these scores are **not guaranteed to
be calibrated probabilities** or to add to one across distances. They are
sigmoid outputs trained toward the ratio target described below. The evaluator
queries multiple distances and fits the resulting curves to recover depth.

```text
normalized RGB image ──> 16 × 16 patches ──> 1024-feature image tokens
                                      + 2-D position codes
queried distances ──> distance encoder ──> add one distance vector per query
    ──> 16 global attention blocks ──> decode tokens as 16 × 16 patches
    ──> stitch into a logit map ──> sigmoid ──> one score map per query
```

The default constants are defined in [`ModelConstants.py`](ModelConstants.py):

| Setting | Value |
|---|---:|
| Image size used by the trainer | 128 × 128 |
| Patch size | 16 × 16 |
| Token dimensions | 1,024 |
| Attention layers | 16 |
| Attention heads per layer | 16 |
| Features per attention head | 64 |
| Attention MLP expansion ratio | 4 |
| Model parameters | 206,009,856 |

`MaxImageDims` is recorded by the model but is not used in `forward()` to
resize an image or enforce a size limit.

### 1. Normalize the input and split it into patches

The trainer first converts RGB channel values from 0–255 to floating point
and applies this normalization:

$$
I_{\text{normalized}} = \frac{I/255 - 0.45}{0.25}.
$$

```python
# train.py: prep()
images = (torch.from_numpy(rgb).to(DEV).permute(0, 3, 1, 2).float() / 255 - 0.45) / 0.25
```

`DepthModel.forward()` expects this normalized RGB input; it does not perform
that normalization itself.

For image height $H$, width $W$, and patch size $P=16$, the number of patches
is

$$
N = \left\lceil\frac{H}{P}\right\rceil
    \left\lceil\frac{W}{P}\right\rceil.
$$

For a 128 × 128 image, that is $8 \times 8=64$ patches. If the image size is
not divisible by 16, the implementation pads the bottom and right with zeros
in normalized-image space before splitting it. For $B$ images the resulting
shape is `(B, N, 3, 16, 16)`.

```python
# components/chunking.py: chunkImage() excerpt
padHeight = (chunkSize - height % chunkSize) % chunkSize
padWidth = (chunkSize - width % chunkSize) % chunkSize
image = F.pad(image, (0, padWidth, 0, padHeight))

chunks = image.unfold(2, chunkSize, chunkSize)
chunks = chunks.unfold(3, chunkSize, chunkSize)
chunks = chunks.permute(0, 2, 3, 1, 4, 5)
chunks = chunks.reshape(batchSize, numRows * numCols, channels, chunkSize, chunkSize)
```

### 2. Encode patches as tokens

A token is a list of learned features describing one image patch. Each
16 × 16 RGB patch goes through the **same** convolution, pooling, and linear
layers to produce a token with 1,024 values.

The 5 × 5 convolution with padding 1 reduces each side from 16 to 14 pixels.
Max pooling with a 3 × 3 window reduces that to $\lfloor14/3\rfloor=4$.
There are 64 channels, so the flattened result contains
$64 \times 4 \times 4=1024$ values:

```python
# components/ChunkEncoder.py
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

The model temporarily combines the image and patch dimensions for the encoder,
then reshapes the result into `(B, N, 1024)`:

```python
# model.py: DepthModel.encodeImages()
chunks = chunkImage(images, self.chunkDim)
tokens = self.chunkEncoder(chunks.flatten(0, 1)).reshape(batch, -1, self.tokenDim)
```

### 3. Encode patch position

The model adds a fixed position code to each image token. This tells attention
which grid row and column a patch came from. The code uses sine and cosine
waves with different frequencies.

For token dimension $D=1024$, there are $D/4=256$ frequencies. The $k$th
frequency is

$$
f_k = \frac{1}{10000^{k/(D/4)}}, \qquad k=0,\ldots,D/4-1.
$$

For a patch at grid row $y$ and column $x$, the model joins four lists:
$\sin(yf_k)$, $\cos(yf_k)$, $\sin(xf_k)$, and $\cos(xf_k)$. Together they
form one 1,024-value position vector.

```python
# model.py: positionalEncoding() excerpt
frequencies = 1.0 / (10000 ** (torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4)))
rows = torch.arange(height, device=device, dtype=torch.float32)[:, None, None] * frequencies
cols = torch.arange(width, device=device, dtype=torch.float32)[None, :, None] * frequencies
rows = rows.expand(height, width, -1)
cols = cols.expand(height, width, -1)
return torch.cat((rows.sin(), rows.cos(), cols.sin(), cols.cos()), dim=-1).reshape(height * width, dim)
```

`encodeImages()` adds these position codes to the patch tokens. The position
codes do not explicitly force the model to favor nearby patches.

### 4. Encode one or more distance queries

A distance query is a scalar $d$, such as $2$ meters. A small learned network
maps it to a 1,024-value distance vector:

```python
# components/DistanceEncoder.py
self.encoder = nn.Sequential(
    nn.Linear(1, tokenDim),
    nn.ReLU(),
    nn.Linear(tokenDim, tokenDim),
    nn.ReLU(),
)
```

For patch $i$ and query $d$, the attention input is the element-by-element sum

$$
z_i(d)=\text{image token}_i + \text{position code}_i + \text{distance vector}(d).
$$

```python
# model.py: DepthModel.queryEncoded() excerpt
conditioned = tokens[:, None] + self.distanceEncoder(distances.unsqueeze(-1))[:, :, None]
sequence = conditioned.reshape(batch * query_count, rows * cols, self.tokenDim).transpose(0, 1)
```

For $B$ images, $Q$ distance queries per image, and $N$ patches, `tokens` has
shape `(B, N, 1024)`, the supplied distance tensor has shape `(B, Q)`, and
`sequence` has shape `(N, B * Q, 1024)`. Each query has its own conditioned
set of tokens; the image encoding can be reused across the queries inside one
`forward()` call.

### 5. Combine patches with global attention

The conditioned tokens pass through 16 global self-attention blocks. “Global”
means each patch can attend to all image patches, rather than only its
immediate neighbors. The model has no explicit distance-based preference for
closer patches.

For one attention head, each token produces a **query** vector $q_i$, a
**key** vector $k_i$, and a **value** vector $v_i$. These are learned
projections of the token. This attention query $q_i$ is a vector; it is
separate from the scalar depth query $d$.

To compare patch $i$ with patch $j$, take the dot product of $q_i$ and $k_j$
and divide by the square root of the head dimension:

$$
s_{ij} = \frac{q_i \cdot k_j}{\sqrt{D_h}},
\qquad D_h = \frac{1024}{16} = 64.
$$

The dot product multiplies corresponding values and adds the results. Next,
softmax turns the scores for patch $i$ into weights that add to one:

$$
a_{ij} = \frac{e^{s_{ij}}}{\sum_k e^{s_{ik}}},
\qquad \text{attention output}_i = \sum_j a_{ij}v_j.
$$

So patch $i$ receives a weighted combination of the other patches' value
vectors. The 16 heads learn different comparisons and their results are
combined by `MultiheadAttention`.

Each block normalizes its inputs and uses **residual connections**: the input
is added back to the attention result and again to the feed-forward result.
That lets a block adjust information rather than replacing it entirely:

```python
# components/AttentionStack.py: AttentionBlock.forward()
h = self.norm1(x)
x = x + self.attention(h, h, h, need_weights=False)[0]
return x + self.mlp(self.norm2(x))
```

The feed-forward portion expands the 1,024 features to
$1024 \times 4=4096$, applies GELU, and maps them back to 1,024:

```python
# components/AttentionStack.py: AttentionBlock.__init__()
self.mlp = nn.Sequential(
    nn.Linear(dim, dim * mlpRatio),
    nn.GELU(),
    nn.Linear(dim * mlpRatio, dim),
)
```

### 6. Decode and stitch patch predictions

The patch decoder receives each attended token and produces $16 \times 16$
logits. A logit can be any real number; it has not yet been converted to a
score between zero and one.

```python
# components/ChunkDecoder.py
self.decoder = nn.Sequential(
    nn.Linear(tokenDim, tokenDim),
    nn.ReLU(),
    nn.Linear(tokenDim, chunkDim * chunkDim),
)
```

The Max model reshapes and rearranges all predicted patches back into maps,
crops any image padding, then applies sigmoid:

$$
\sigma(L) = \frac{1}{1+e^{-L}}.
$$

```python
# model.py: DepthModel.queryEncoded() excerpt
patches = self.chunkDecoder(attended.transpose(0, 1))
maps = patches.reshape(batch * query_count, rows, cols, self.chunkDim, self.chunkDim)
maps = maps.permute(0, 1, 3, 2, 4).reshape(batch, query_count, rows * self.chunkDim, cols * self.chunkDim)
return torch.sigmoid(maps[:, :, :height, :width])
```

Each patch is decoded from its token independently. Attention mixes the tokens
before this step, but there is no image-guided post-stitch refiner in the Max
model. Patch boundaries can therefore still be visible.

A scalar distance returns `(H, W)` for one image, or `(B, H, W)` for a batch.
A `(B, Q)` distance tensor returns `(B, Q, H, W)` for a batch. For a single
unbatched image with distances shaped `(1, Q)`, the result is `(Q, H, W)`.
`cachedTokens` can store the encoded image tokens, but ordinary later calls to
`forward()` do not automatically reuse them.

### 7. Training targets and loss

The Max trainer currently chooses its depth queries from detected image
corners, up to 50 per image. For measured-depth data it restricts those
corners to valid depths within 0.5–10 meters, and masks invalid pixels in the
target map. This differs from the smaller trainer's more diverse sampler.

For a valid pixel with reference depth $z$ and a queried distance $d$, the
target is

$$
T(z,d) = \min\left(\frac{z}{d},\frac{d}{z}\right).
$$

When the two distances are equal, the target is 1. If $z=2$ meters and
$d=4$ meters, the ratios are $0.5$ and $2$, so the target is $0.5$. This is
a ratio curve, not a Gaussian.

```python
# train.py: prep(), measured-depth path excerpt
valid = np.isfinite(values) & (values >= DMIN) & (values <= DMAX)
gray = cv2.cvtColor(imageBgr, cv2.COLOR_BGR2GRAY)
corners = cv2.goodFeaturesToTrack(gray, 50, 0.01, 16, mask=valid.astype(np.uint8))
# For each detected corner, distance is the reference depth at that corner:
target = np.minimum(safe_depth / distance, distance / safe_depth)
pairs.append((np.where(valid, target, -1.0), distance))
```

For the teacher-label path, `getDists()` clips the teacher depths to the
configured range and constructs the same ratio targets. The trainer pads
different images' query lists to a common size; padded queries and target
pixels marked `-1` are excluded from the loss.

With the default `POS_W = 0`, the loss is the mean squared error over the
$K$ valid pixels across all queries in the image batch:

$$
\text{loss}=\frac{1}{K}\sum_{\text{valid pixels}}
\left(M(I,d)-T(z,d)\right)^2.
$$

The implementation also has an optional target-dependent weight if `POS_W`
is nonzero:

```python
# train.py: lossChunks() excerpt
mask = valid[:, start:end, None, None] & (target >= 0)
weighted_error = (1 + POS_W * target) * (prediction - target).square()
chunk_sum = torch.where(mask, weighted_error, 0).sum()
if backward:
    (chunk_sum / total_pixels).backward()
```

The trainer processes queries in groups of `QUERY_CHUNK = 4` and accumulates
gradients before the optimizer step. It re-encodes the image for each group,
which lowers peak memory use at the cost of extra computation.

### 8. Recover depth from multiple query maps

The evaluator asks for maps at query distances $d_1,\ldots,d_Q$, then tries
candidate depths $c$ on a 0.05-meter grid. For each candidate, it constructs
the ratio curve that the model was trained to produce:

$$
T(c,d_q) = \min\left(\frac{c}{d_q},\frac{d_q}{c}\right).
$$

For each pixel it chooses the candidate with the smallest squared difference
between that curve and the predicted scores:

$$
\hat z = \operatorname*{argmin}_{c}\sum_q
\left(M(I,d_q)-T(c,d_q)\right)^2.
$$

[`endpoints.py`](endpoints.py) implements the same choice as an `argmax`.
When the square is expanded, the sum of the $M^2$ terms is the same for
every candidate, so it does not affect which candidate wins:

```python
# endpoints.py: probabilitiesToDepth() excerpt
ideal = torch.minimum(
    candidates[None] / distances[:, None],
    distances[:, None] / candidates[None],
)
probabilities = probability_maps.permute(0, 2, 3, 1).reshape(-1, distance_count)
best = (2 * probabilities @ ideal - (ideal ** 2).sum(0)).argmax(1)
return candidates[best].view(batch, height, width)
```

The Max evaluator currently uses **32 evenly spaced distance queries** from
0.5 to 10 meters. The 0.05-meter candidate grid determines the possible
output depths; it is separate from the set of query distances.

### 9. How the two GPUs are used

For two CUDA devices, the trainer wraps the model in `DataParallel`. The
image batch is split across GPUs, and their gradients contribute to the same
optimizer update. The default batch size of two is the total across GPUs,
not two images per GPU.

```python
# train.py: train() excerpt
if gpu_count >= 2:
    parallel_model = torch.nn.DataParallel(model)
else:
    parallel_model = model
opt = torch.optim.Adam(model.parameters(), lr=LR)
```

Each GPU keeps its own model replica. It does not treat the two 24 GB cards as
one 48 GB memory pool. On a CUDA device that reports bfloat16 support, the
model enters bfloat16 autocast inside `forward()` so each DataParallel worker
thread uses it:

```python
# model.py: DepthModel.forward() excerpt
use_bf16 = self.use_amp and images.is_cuda and torch.cuda.is_bf16_supported()
with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
    tokens = self.encodeImages(images)
    if cacheEncoded:
        self.cachedTokens = tokens
    result = self.queryEncoded(tokens, distances, images.shape[-2:])
```

The trainer saves the unwrapped model's `state_dict`, so inference can load the
checkpoint without the `DataParallel` wrapper.
