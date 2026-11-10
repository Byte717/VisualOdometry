import torch
import torch.nn as nn


class DistanceEncoder(nn.Module):
    def __init__(self, tokenDim:int):
        super(DistanceEncoder, self).__init__()
        self.tokenDim = tokenDim
        self.encoder = nn.Sequential(
            nn.Linear(1, tokenDim),
            nn.ReLU(),
            nn.Linear(tokenDim, tokenDim),
            nn.ReLU()
        )

    def forward(self, x):
        '''
        input shape : (batch, 1)
        output shape : (batch, tokenDim)
        '''
        return self.encoder(x)

if __name__ == "__main__":
    # Test the ChunkEncoder
    tokenDim = 256
    encoder = DistanceEncoder(tokenDim)

    print("Number of parameters:", sum(p.numel() for p in encoder.parameters()))