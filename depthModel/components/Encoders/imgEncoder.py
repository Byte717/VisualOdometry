import torch
import torch.nn as nn


class imgEncoder(nn.Module):
    def __init__(self, imageDims: tuple,encodedChannels:int=64) -> None:
        super().__init__()
        # imageDims should be (C, H, W)
        C, H, W = imageDims
        self.imageDims = imageDims
        self.encodedChannels = encodedChannels
        self.encoder = nn.Sequential(
            nn.Conv2d(C, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, encodedChannels, kernel_size=3, padding=1),
            nn.SiLU(),
        )

    def forward(self, F: torch.Tensor) -> torch.Tensor:
        """
        F: [B, C, H, W]

        returns:
        E: [B, encodedChannels, H, W]
        """
        E = self.encoder(F)
        return E
