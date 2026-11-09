import torch.nn as nn


class AttentionBlock(nn.Module):
    def __init__(self, dim:int, heads:int, mlpRatio:int):
        super(AttentionBlock, self).__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlpRatio),
            nn.GELU(),
            nn.Linear(dim * mlpRatio, dim)
        )

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attention(h, h, h, need_weights=False)[0]  # residual: the chunk / position / distance info in x survives the mixing
        return x + self.mlp(self.norm2(x))


class AttentionStack(nn.Module):
    '''
    drop-in for the single nn.MultiheadAttention it replaces: same call, attentionLayers(q, k, v, need_weights=False)[0], so DepthModel.forward and train.py's modelMaps both work unchanged
    it is self-attention, so only the first argument (the tokens) is used
    input shape : (numChunks, tokenDim) or (numChunks, batch, tokenDim)
    output shape : same as the input
    '''
    def __init__(self, dim:int, heads:int, layers:int, mlpRatio:int):
        super(AttentionStack, self).__init__()
        self.blocks = nn.ModuleList([AttentionBlock(dim, heads, mlpRatio) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, query, key=None, value=None, need_weights=False):
        x = query
        for block in self.blocks:
            x = block(x)
        return self.norm(x), None


if __name__ == "__main__":
    stack = AttentionStack(96, 4, 2, 2)
    print("Number of parameters:", sum(p.numel() for p in stack.parameters()))
