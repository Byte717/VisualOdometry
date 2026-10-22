import torch
import torch.nn.functional as F

def stitchChunks(chunks, imageDims, chunkDim):
    '''
    chunks: (numChunks, chunkDim, chunkDim)
    imageDims: (height, width)

    returns: (height, width)
    '''
    height, width = imageDims

    chunkRows = (height + chunkDim - 1) // chunkDim
    chunkCols = (width  + chunkDim - 1) // chunkDim

    image = chunks.view(
        chunkRows,
        chunkCols,
        chunkDim,
        chunkDim
    )

    image = image.permute(0, 2, 1, 3)

    image = image.reshape(
        chunkRows * chunkDim,
        chunkCols * chunkDim
    )

    return image[:height, :width]