import sys
sys.path.insert(0, '.')
import numpy as np, itertools
import lib

def main(argc, *argv):
    pub = lib.load_published()
    for d in ['HAMMER']:
        places, P = pub[d]
        a, b = lib.lines(P)
        n = len(a)
        W, mult = lib.compositions(n)
        st = lib.stats(a, b, W)
        res, N, nn = lib.exact_percentiles(st['cp'], mult)
        # brute force over all n^n ordered draws
        idx = np.array(list(itertools.product(range(n), repeat=n)))
        C = np.zeros((len(idx), n))
        np.add.at(C, (np.repeat(np.arange(len(idx)), n), idx.ravel()), 1)
        st2 = lib.stats(a, b, C / n)
        v = st2['cp'][~np.isnan(st2['cp'])]
        for q in (2.5, 97.5):
            for meth in ['linear', 'lower', 'higher', 'nearest', 'midpoint']:
                bf = np.percentile(v, q, method=meth)
                print(d, q, meth, res[q][meth], bf, abs(res[q][meth] - bf) < 1e-12)
        print('N', N, 'nan', nn, 'bf nan', np.isnan(st2['cp']).sum(), 'total', len(idx))
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
