import torch
import torch.nn as nn
from components.ChunkEncoder import ChunkEncoder
from components.ChunkDecoder import ChunkDecoder
from components.DistanceEncoder import DistanceEncoder
from components.AttentionStack import AttentionStack
from components.chunking import chunkImage
from components.stitching import stitchChunks

from ModelConstants import Constants



class DepthModel(nn.Module):
    def __init__(self):
        super(DepthModel, self).__init__()
        self.maxImageDims = Constants.MaxImageDims
        self.chunkDim = Constants.EncodingConstants.ImageChunkSize
        self.tokenDim = Constants.EncodingConstants.TokenDims
        self.chunkEncoder = ChunkEncoder(self.chunkDim, self.tokenDim)
        self.chunkDecoder = ChunkDecoder(self.chunkDim, self.tokenDim)
        self.distanceEncoder = DistanceEncoder(self.tokenDim)
        self.attentionLayers = AttentionStack(self.tokenDim, Constants.AttentionConstants.NumHeads, Constants.AttentionConstants.NumLayers, Constants.AttentionConstants.MlpRatio)

        self.cachedTokens = None

    def forward(self, image, distance:float, cacheEncoded=True):
        '''Accept one CHW image or an NCHW batch, with one distance per image.'''
        single = image.ndim == 3
        images = image.unsqueeze(0) if single else image
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError('image must have shape (3,H,W) or (B,3,H,W)')
        batch, _, height, width = images.shape
        chunks = chunkImage(images, self.chunkDim)
        tokens = self.chunkEncoder(chunks.flatten(0, 1)).reshape(batch, -1, self.tokenDim)
        if cacheEncoded:
            self.cachedTokens = tokens

        # Match train/train.py: the original forward omitted position codes.
        rows = (height + self.chunkDim - 1) // self.chunkDim
        cols = (width + self.chunkDim - 1) // self.chunkDim
        freq = 1.0 / 10000 ** (torch.arange(self.tokenDim // 4, device=images.device) / (self.tokenDim // 4))
        y = (torch.arange(rows, device=images.device)[:, None, None] * freq).expand(rows, cols, -1)
        x = (torch.arange(cols, device=images.device)[None, :, None] * freq).expand(rows, cols, -1)
        positions = torch.cat((y.sin(), y.cos(), x.sin(), x.cos()), dim=-1).reshape(rows * cols, self.tokenDim)
        distances = torch.as_tensor(distance, dtype=images.dtype, device=images.device).reshape(-1)
        if distances.numel() == 1:
            distances = distances.expand(batch)
        if distances.numel() != batch:
            raise ValueError('distance must be scalar or contain one value per image')
        tokens = tokens + positions.to(tokens.dtype) + self.distanceEncoder(distances[:, None])[:, None]
        sequence = tokens.transpose(0, 1)
        attended, _ = self.attentionLayers(sequence, sequence, sequence, need_weights=False)
        patches = self.chunkDecoder(attended.transpose(0, 1)).reshape(batch, -1, self.chunkDim, self.chunkDim)
        result = torch.sigmoid(torch.stack([stitchChunks(patch, (height, width), self.chunkDim) for patch in patches]))
        return result[0] if single else result

if __name__ == "__main__":
    # Test the ChunkEncoder
    tokenDim = 256
    encoder = DepthModel()

    print("Chunk Encoder:",
      sum(p.numel() for p in encoder.chunkEncoder.parameters()))

    print("Chunk Decoder:",
        sum(p.numel() for p in encoder.chunkDecoder.parameters()))

    print("Distance Encoder:",
        sum(p.numel() for p in encoder.distanceEncoder.parameters()))

    print("Attention:",
        sum(p.numel() for p in encoder.attentionLayers.parameters()))

    print("Total:",
        sum(p.numel() for p in encoder.parameters()))