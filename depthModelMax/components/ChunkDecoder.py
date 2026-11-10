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