import torch
import torch.nn.functional as F


def chunkImage(image:torch.Tensor, chunkSize:int=64) -> torch.Tensor:
    '''
    image:
        (batch, channels, height, width)

    returns:
        (batch, numChunks, channels, chunkSize, chunkSize)
    '''

    batchSize, channels, height, width = image.shape

    padHeight = (chunkSize - height % chunkSize) % chunkSize
    padWidth  = (chunkSize - width  % chunkSize) % chunkSize

    image = F.pad(
        image,
        (0, padWidth, 0, padHeight)
    )

    _, _, paddedHeight, paddedWidth = image.shape

    chunks = image.unfold(2, chunkSize, chunkSize)
    chunks = chunks.unfold(3, chunkSize, chunkSize)

    chunks = chunks.permute(0, 2, 3, 1, 4, 5)

    numRows = paddedHeight // chunkSize
    numCols = paddedWidth // chunkSize

    chunks = chunks.reshape(
        batchSize,
        numRows * numCols,
        channels,
        chunkSize,
        chunkSize
    )

    return chunks