from typing import Tuple

class Constants:
    MaxImageDims:Tuple[int,int]=(1024,1024)
    class EncodingConstants:
        ImageChunkSize:int=64
        TokenDims:int=256
    
    class AttentionConstants:
        NumHeads:int=8
