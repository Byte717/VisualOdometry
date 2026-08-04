

class Constants:
    class ImageEncodingConstants:
        ChunkSize=64
        TokenDims:int=int(2**14)

    NumHeads=16
    NumLinearLayers: int = 4
    LinearLayerNeurons: int = 2048

    ChunkLatentDim:int = (2**15)