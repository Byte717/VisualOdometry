import torch
import torch.nn as nn
from typing import Union

from ModelConstants import Constants
from components.Encoders import ImgEncoder, DistEncoder


class Model(nn.Module):
    def __init__(
        self,
        imageEncoder: Union[ImgEncoder, None] = None,
        distanceEncoder: Union[DistEncoder, None] = None,
    ) -> None:
        super().__init__()

        self.tokenDim = Constants.ImageEncodingConstants.TokenDims
        self.chunkSize = Constants.ImageEncodingConstants.ChunkSize
        self.numHeads = Constants.NumHeads

        self.numLinearLayers = Constants.NumLinearLayers
        self.linearLayerNeurons = Constants.LinearLayerNeurons
        self.chunkLatentDim = Constants.ChunkLatentDim

        self.imageEncoder = (
            imageEncoder
            if imageEncoder is not None
            else ImgEncoder(
                chunkSize=self.chunkSize,
                tokenDim=self.tokenDim,
            )
        )

        self.distanceEncoder = (
            distanceEncoder
            if distanceEncoder is not None
            else DistEncoder(tokenDim=self.tokenDim)
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=self.tokenDim,
            num_heads=self.numHeads,
            batch_first=True,
        )

        linearLayers = []

        # Attention produces two tokens:
        # [B, 2, tokenDim] -> flattened to [B, 2 * tokenDim]
        inputDim = 2 * self.tokenDim

        for layerIndex in range(self.numLinearLayers):
            layerInputDim = (
                inputDim
                if layerIndex == 0
                else self.linearLayerNeurons
            )

            linearLayers.extend(
                [
                    nn.Linear(
                        layerInputDim,
                        self.linearLayerNeurons,
                    ),
                    nn.GELU(),
                ]
            )

        self.linearLayers = nn.Sequential(*linearLayers)
        
        self.chunkExpansion = nn.Linear(
            self.linearLayerNeurons,
            self.chunkLatentDim,
        )
        

    def forward(
        self,
        image: torch.Tensor,
        distance: torch.Tensor,
    ) -> torch.Tensor:
        imageToken = self.imageEncoder(image)           # [B, tokenDim]
        distanceToken = self.distanceEncoder(distance)  # [B, tokenDim]

        tokens = torch.cat(
            (
                imageToken.unsqueeze(1),
                distanceToken.unsqueeze(1),
            ),
            dim=1,
        )                                              # [B, 2, tokenDim]

        attendedTokens, attentionWeights = self.attention(
            query=tokens,
            key=tokens,
            value=tokens,
        )                                              # [B, 2, tokenDim]

        attendedTokens = attendedTokens.flatten(
            start_dim=1,
        )                                              # [B, 2 * tokenDim]

        hidden = self.linearLayers(attendedTokens)      # [B, linearLayerNeurons]

        expanded = self.chunkExpansion(hidden)          # [B, chunkLatentDim]
        batchSize, _, height, width = image.shape
        requiredValues = height * width

        if expanded.shape[1] < requiredValues:
            raise ValueError(
                f"ChunkLatentDim must be at least {requiredValues} "
                f"for an image of size {height}x{width}, "
                f"but it is currently {expanded.shape[1]}."
            )

        output = expanded[:, :requiredValues]
        output = output.reshape(batchSize, height, width)

        return torch.sigmoid(output)