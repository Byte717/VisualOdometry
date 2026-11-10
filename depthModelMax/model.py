"""Chunk-based depth model with the same query path for training and inference."""

import math

import torch
import torch.nn as nn

if __package__:
    from .components.ChunkEncoder import ChunkEncoder
    from .components.ChunkDecoder import ChunkDecoder
    from .components.DistanceEncoder import DistanceEncoder
    from .components.AttentionStack import AttentionStack
    from .components.chunking import chunkImage
    from .ModelConstants import Constants
else:
    from components.ChunkEncoder import ChunkEncoder
    from components.ChunkDecoder import ChunkDecoder
    from components.DistanceEncoder import DistanceEncoder
    from components.AttentionStack import AttentionStack
    from components.chunking import chunkImage
    from ModelConstants import Constants


def positionalEncoding(height: int, width: int, dim: int, device: torch.device) -> torch.Tensor:
    """The 2-D sine/cosine positions previously created inside train/train.py."""
    if dim % 4:
        raise ValueError('TokenDims must be divisible by 4')
    frequencies = 1.0 / (10000 ** (torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4)))
    rows = torch.arange(height, device=device, dtype=torch.float32)[:, None, None] * frequencies
    cols = torch.arange(width, device=device, dtype=torch.float32)[None, :, None] * frequencies
    rows = rows.expand(height, width, -1)
    cols = cols.expand(height, width, -1)
    return torch.cat((rows.sin(), rows.cos(), cols.sin(), cols.cos()), dim=-1).reshape(height * width, dim)


class DepthModel(nn.Module):
    def __init__(self, use_amp: bool = True) -> None:
        super().__init__()
        self.maxImageDims = Constants.MaxImageDims
        self.chunkDim = Constants.EncodingConstants.ImageChunkSize
        self.tokenDim = Constants.EncodingConstants.TokenDims
        if self.tokenDim % 4 or self.tokenDim % Constants.AttentionConstants.NumHeads:
            raise ValueError('TokenDims must be divisible by 4 and NumHeads')
        self.chunkEncoder = ChunkEncoder(self.chunkDim, self.tokenDim)
        self.chunkDecoder = ChunkDecoder(self.chunkDim, self.tokenDim)
        self.distanceEncoder = DistanceEncoder(self.tokenDim)
        self.attentionLayers = AttentionStack(self.tokenDim, Constants.AttentionConstants.NumHeads, Constants.AttentionConstants.NumLayers, Constants.AttentionConstants.MlpRatio)
        self.use_amp = use_amp  # Set AMP inside forward: DataParallel replicas run in separate threads.
        self.cachedTokens = None

    def encodeImages(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError('images must have shape (B, 3, H, W)')
        batch, _, height, width = images.shape
        chunks = chunkImage(images, self.chunkDim)
        tokens = self.chunkEncoder(chunks.flatten(0, 1)).reshape(batch, -1, self.tokenDim)  # Flatten patches before the 2-D CNN.
        rows, cols = math.ceil(height / self.chunkDim), math.ceil(width / self.chunkDim)
        positions = positionalEncoding(rows, cols, self.tokenDim, images.device).to(tokens.dtype)  # Match the original trainer's position codes in inference too.
        return tokens + positions.unsqueeze(0)

    def queryEncoded(self, tokens: torch.Tensor, distances: torch.Tensor, imageDims: tuple[int, int]) -> torch.Tensor:
        """Query distances shaped (B,Q), returning (B,Q,H,W)."""
        height, width = imageDims
        batch, query_count = distances.shape
        rows, cols = math.ceil(height / self.chunkDim), math.ceil(width / self.chunkDim)
        if tokens.shape != (batch, rows * cols, self.tokenDim):
            raise ValueError('encoded tokens do not match image or query batch')
        conditioned = tokens[:, None] + self.distanceEncoder(distances.unsqueeze(-1))[:, :, None]  # Reuse encoded image tokens across queries.
        sequence = conditioned.reshape(batch * query_count, rows * cols, self.tokenDim).transpose(0, 1)
        attended, _ = self.attentionLayers(sequence, sequence, sequence, need_weights=False)
        patches = self.chunkDecoder(attended.transpose(0, 1))
        maps = patches.reshape(batch * query_count, rows, cols, self.chunkDim, self.chunkDim)
        maps = maps.permute(0, 1, 3, 2, 4).reshape(batch, query_count, rows * self.chunkDim, cols * self.chunkDim)  # Stitch all queries at once, including padded edges.
        return torch.sigmoid(maps[:, :, :height, :width])

    def forward(self, image: torch.Tensor, distance: torch.Tensor | float, cacheEncoded: bool = True) -> torch.Tensor:
        """Scalar: (H,W) for one image or (B,H,W); (B,Q): (B,Q,H,W)."""
        single = image.ndim == 3
        images = image.unsqueeze(0) if single else image
        if images.ndim != 4:
            raise ValueError('image must have shape (3,H,W) or (B,3,H,W)')
        distances = torch.as_tensor(distance, device=images.device, dtype=torch.float32)
        scalar = distances.ndim == 0
        if scalar:
            distances = distances.reshape(1, 1).expand(images.shape[0], 1)
        elif distances.ndim == 1 and distances.shape[0] == images.shape[0]:
            distances = distances[:, None]
        elif distances.ndim != 2 or distances.shape[0] != images.shape[0]:
            raise ValueError('distance must be scalar, (B,), or (B,Q)')
        one_per_image = scalar or torch.as_tensor(distance).ndim == 1
        use_bf16 = self.use_amp and images.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):  # Inner autocast also applies in each GPU replica.
            tokens = self.encodeImages(images)
            if cacheEncoded:
                self.cachedTokens = tokens
            result = self.queryEncoded(tokens, distances, images.shape[-2:])
        if one_per_image:
            result = result[:, 0]
        return result[0] if single else result


def main(argc: int, *argv: str) -> int:
    model = DepthModel()
    print(f'Total parameters: {sum(p.numel() for p in model.parameters()):,}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
