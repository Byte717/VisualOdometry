from typing import Tuple


class Constants:
    MaxImageDims: Tuple[int, int] = (1024, 1024)

    class EncodingConstants:
        ImageChunkSize: int = 16  # Retain small patches to preserve spatial detail.
        TokenDims: int = 1024  # Larger patch representations use more of each 3090's memory.

    class AttentionConstants:
        NumHeads: int = 16  # Sixteen 64-dimensional heads divide the 1024 features.
        NumLayers: int = 16  # Deeper global reasoning greatly increases model capacity.
        MlpRatio: int = 4  # A wider feed-forward network increases model capacity.
