import torch
import torch.nn as nn


class ChunkEncoder(nn.Module):
    def __init__(self, chunkDim:int, tokenDim:int):
        super(ChunkEncoder, self).__init__()
        self.chunkDim = chunkDim 
        self.tokenDim = tokenDim
        side = ((chunkDim - 2) // 3) // 2  # spatial size after conv(5, pad 1) -> pool 3 -> conv -> pool 2
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=5, stride=1, padding=1),
            # (batch, 64, chunkDim-2, chunkDim-2)             64px: 62x62 | 16px: 14x14
            nn.MaxPool2d((3, 3)),
            # (batch, 64, (chunkDim-2)//3, (chunkDim-2)//3)   64px: 20x20 | 16px: 4x4
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            # (batch, 128, same as above)                     64px: 20x20 | 16px: 4x4
            nn.MaxPool2d((2, 2)),
            # (batch, 128, side, side)                        64px: 10x10 | 16px: 2x2
            nn.Flatten(),
            # (batch, 128 * side * side)                      64px: 12800 | 16px: 512
            nn.Linear(128 * side * side, 1024),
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
