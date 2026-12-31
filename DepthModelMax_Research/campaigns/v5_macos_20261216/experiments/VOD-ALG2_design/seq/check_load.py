from seq_common import *
def main(argc, *argv):
    mode = argv[1]
    if mode == 'old':
        bb, _ = load_backbone()
    elif mode == 'full':
        bb = full_backbone()
    else:
        bm = meta_backbone(); bb = None
    r = frames('fid')[0]
    with torch.no_grad():
        if mode in ('old', 'full'):
            h, _ = image_tokens(bb, r)
            for blk in bb.blocks:
                h = blk(h)
        else:
            tok = embed_only(bm); h, _ = image_tokens(tok, r); del tok
            for k in range(24):
                h = block_k(bm, k)(h)
    log(f'{mode}: sum {float(h.double().sum()):.10e} sq {float((h.double()**2).sum()):.10e}')
    return 0
if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
