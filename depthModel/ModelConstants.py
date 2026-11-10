from typing import Tuple

class Constants:
    MaxImageDims:Tuple[int,int]=(1024,1024)
    class EncodingConstants:
        ImageChunkSize:int=16
        TokenDims:int=96
    
    class AttentionConstants:
        NumHeads:int=4
        NumLayers:int=2
        MlpRatio:int=2
