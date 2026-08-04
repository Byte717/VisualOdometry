import torch
import torch.nn as nn
import torch.nn.functional as F


class ImgEncoder(nn.Module):
    def __init__(
        self,
        chunkSize: int = 64,
        imageChannels: int = 3,
        tokenDim: int = 2**14,
    ):
        super().__init__()

        self.chunkSize = chunkSize
        self.tokenDim = tokenDim

        self.encoder = nn.Sequential(
            # [C, 64, 64] -> [32, 32, 32]
            nn.Conv2d(imageChannels, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),

            # [32, 32, 32] -> [64, 16, 16]
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),

            # [64, 16, 16] -> [128, 8, 8]
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),

            # [128, 8, 8] -> [256, 4, 4]
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.GELU(),

            nn.Flatten(),

            # 256 * 4 * 4 = 4096
            nn.Linear(256 * 4 * 4, tokenDim),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        image:
            Tensor with shape [B, C, H, W].

        Returns
        -------
        Tensor with shape:
            [B, number_of_chunks * tokenDim]

        Every 64x64 chunk produces one vector of length tokenDim.
        All chunk vectors are concatenated for each image.
        """
        if image.ndim != 4:
            raise ValueError(
                f"Expected image shape [B, C, H, W], got {tuple(image.shape)}"
            )

        B, C, H, W = image.shape
        S = self.chunkSize

        # Amount needed to make H and W divisible by chunkSize.
        padH = (-H) % S
        padW = (-W) % S

        # Padding order: left, right, top, bottom.
        image = F.pad(
            image,
            pad=(0, padW, 0, padH),
            mode="constant",
            value=0,
        )

        paddedH, paddedW = H + padH, W + padW
        chunksH, chunksW = paddedH // S, paddedW // S
        numberOfChunks = chunksH * chunksW

        # [B, C, paddedH, paddedW]
        # -> [B, C, chunksH, chunksW, S, S]
        chunks = image.unfold(2, S, S).unfold(3, S, S)

        # Rearrange chunks so each one acts as a separate CNN input:
        # [B, chunksH, chunksW, C, S, S]
        # -> [B * numberOfChunks, C, S, S]
        chunks = chunks.permute(0, 2, 3, 1, 4, 5).contiguous()
        chunks = chunks.view(B * numberOfChunks, C, S, S)

        # [B * numberOfChunks, tokenDim]
        encodedChunks = self.encoder(chunks)

        # Preserve the chunk dimension temporarily:
        # [B, numberOfChunks, tokenDim]
        encodedChunks = encodedChunks.view(B, numberOfChunks, self.tokenDim)

        # Concatenate every chunk vector:
        # [B, numberOfChunks * tokenDim]
        return encodedChunks.flatten(start_dim=1)