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
        '''
        imageChunks: (batch, numChunks, channels=3, height, width)
        distances: (batch, numChunks, 1)
        '''
        channels, height, width = image.shape
        imageChunks = chunkImage(image, self.chunkDim)
        imageTokens = self.chunkEncoder(imageChunks)
        distanceToken = self.distanceEncoder(image.new_tensor([distance]))

        preAttentionImageTokens = imageTokens + distanceToken

        if cacheEncoded:
            self.cachedTokens = imageTokens

        attentionOutput, _ = self.attentionLayers(preAttentionImageTokens, preAttentionImageTokens, preAttentionImageTokens)
        # shape of attentionOutput: (numChunks, tokenDim)

        depthChunks = self.chunkDecoder(attentionOutput)
        reconstructed = stitchChunks(depthChunks, (height, width), self.chunkDim)
        return torch.sigmoid(reconstructed)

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