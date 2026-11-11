import torch
import torch.nn as nn

class ChunkDecoder(nn.Module):
    def __init__(self,chunkDim:int, tokenDim:int):
        super().__init__()

        self.chunkDim = chunkDim

        self.decoder = nn.Sequential(
            nn.Linear(tokenDim, tokenDim),
            nn.ReLU(),

            nn.Linear(tokenDim, chunkDim * chunkDim)
        )

    def forward(self, x):
        '''
        input:  (numChunks, tokenDim)
        output: (numChunks, chunkDim, chunkDim)
        '''
        x = self.decoder(x)

        return x.view(-1, self.chunkDim, self.chunkDim)


class ImageGuidedRefiner(nn.Module):
    """Refine stitched logits using nearby logits and the normalized RGB image."""

    def __init__(self, hidden_dim: int = 16, kernel_size: int = 3):
        super().__init__()
        if hidden_dim < 1 or kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError('Refiner channels must be positive and kernel size must be positive and odd')
        padding = kernel_size // 2
        self.features = nn.Sequential(
            nn.Conv2d(4, hidden_dim, kernel_size=kernel_size, padding=padding),  # See image colors and the coarse map together.
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding),  # Mix information across patch boundaries.
            nn.GELU(),
        )
        self.correction = nn.Conv2d(hidden_dim, 1, kernel_size=kernel_size, padding=padding)
        nn.init.zeros_(self.correction.weight)  # Start with the exact pretrained patch decoder output.
        nn.init.zeros_(self.correction.bias)

    def forward(self, logits: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 3 or image.ndim != 4 or image.shape[1] != 3:
            raise ValueError('Expected logits (B,H,W) and images (B,3,H,W)')
        if logits.shape[0] != image.shape[0] or logits.shape[1:] != image.shape[2:]:
            raise ValueError('Image and logits batch and spatial dimensions must match')
        inputs = torch.cat((logits[:, None], image), dim=1)
        return logits + self.correction(self.features(inputs))[:, 0]  # Learn a residual, not a fixed blur.
