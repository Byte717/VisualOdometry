from seq_t import *
def main(argc, *argv):
    bm = meta_backbone()
    for a, b in PAIRS:
        t0 = time.time()
        if os.path.exists(f'{OUT}/align_{a}_{b}.pt'):
            continue
        ba, bb_ = block_k(bm, a), block_k(bm, b)
        al = alignment(ba, bb_, a, b)
        del ba, bb_
        log(f'alignment {a}-{b}: {time.time() - t0:.1f}s, rss {rss_now() / 1e9:.2f} GB')
    return 0
if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
