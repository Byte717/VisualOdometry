from typing import Tuple

class Constants:
    MaxImageDims:Tuple[int,int]=(1024,1024)
    class EncodingConstants:
        ImageChunkSize:int=8  # Finer patches let attention work with smaller image regions.
        TokenDims:int=192  # Wider patch tokens give the model more representational capacity.
    
    class AttentionConstants:
        NumHeads:int=6  # Six attention heads divide 192 token features evenly.
        NumLayers:int=6  # More attention layers can model richer scene context.
        MlpRatio:int=4  # Wider feed-forward layers add capacity within each block.

    class RefinerConstants:
        # These settings match the saved 16-pixel model used to initialize the refiner.
        ImageChunkSize:int=16
        TokenDims:int=192
        NumHeads:int=6
        NumLayers:int=6
        MlpRatio:int=4
        HiddenChannels:int=16  # Size of the image-guided refinement network.
        KernelSize:int=3      # Odd spatial kernel lets the refiner cross patch boundaries.
        LearningRate:float=3e-5  # Lower rate for fine-tuning the saved model.
