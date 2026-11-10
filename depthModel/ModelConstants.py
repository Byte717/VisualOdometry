from typing import Tuple

class Constants:
    MaxImageDims:Tuple[int,int]=(1024,1024)
    class EncodingConstants:
        ImageChunkSize:int=16
        TokenDims:int=128  # A modest increase in capacity that remains practical on CPU.
    
    class AttentionConstants:
        NumHeads:int=4
        NumLayers:int=3  # One additional attention layer without the Max model's cost.
        MlpRatio:int=2
