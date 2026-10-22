import torch
import torch.nn as nn


class ChunkEncoder(nn.Module):
    def __init__(self, chunkDim:int, tokenDim:int):
        super(ChunkEncoder, self).__init__()
        self.chunkDim = chunkDim 
        self.tokenDim = tokenDim
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=5, stride=1, padding=1),
            # (batch, 64, 62, 62)

            nn.MaxPool2d((3, 3)),
            # (batch, 64, 20, 20)

            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            # (batch, 128, 20, 20)

            nn.MaxPool2d((2, 2)),
            # (batch, 128, 10, 10)

            nn.Flatten(),
            # (batch, 12800)
            nn.Linear(12800, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, self.tokenDim),
            nn.ReLU()
        )

    def forward(self, x):
        '''
        input shape : (batch, channels=3, height, width)
        output shape : (batch, tokenDim)
        '''
        return self.encoder(x)


if __name__ == "__main__":
    # Test the ChunkEncoder
    chunkDim = 64
    tokenDim = 256
    encoder = ChunkEncoder(chunkDim, tokenDim)

    print("Number of parameters:", sum(p.numel() for p in encoder.parameters()))
