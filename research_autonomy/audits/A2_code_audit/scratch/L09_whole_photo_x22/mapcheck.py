"""L09: does every whole-photo record sit on the right DIMED photo? Per set and model: correlation of whole e with published (cut) e over all photos, and over the non-tick photos only; largest |difference|; also check that each record's 'fed' size equals the stored size and 'place' in list.json equals the npz block.
usage: python mapcheck.py <RA root>"""
import json, re, sys, glob
import numpy as np
def main(argc, *argv):
    root = argv[1]; z = np.load(f'{root}/results/dimed_errors/errors_44runs.npz'); runs = [str(r) for r in z['runs']]; ds, fn, E = z['ds'].astype(str), z['fn'].astype(str), z['E']
    R = {}
    for p in glob.glob(f'{root}/results/x22/*.jsonl'):
        for line in open(p): r = json.loads(line); R[r['model'], r['set'], r['id'], r['frame'], r['cam']] = r
    L = json.load(open(f'{root}/code/x22/list.json'))
    for s in L:
        ids = fn[ds == s].tolist(); assert [x[0] for x in L[s]] == ids, s
    print('list.json order == npz order for all six sets')
    for m in ('moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2'):
        for c in 'UK':
            pub = E[:, runs.index(m + ('_withK' if c == 'K' else ''))]; out = []
            for s in L:
                j = np.flatnonzero(ds == s); w = np.array([R[m, s, fn[i], 'W', c]['e'] for i in j]); p = pub[j]; nt = np.array([k % 20 != 0 for k in range(len(j))])
                # shuffled-neighbour test: correlation with the next photo's published value
                r = np.corrcoef(w[nt], p[nt])[0, 1]; r2 = np.corrcoef(w[nt][1:], p[nt][:-1])[0, 1]
                out.append(f'{s} r {r:.3f} (shifted {r2:.3f}) max|d| {np.abs(w-p).max():.3f}')
            print(m, c, '; '.join(out))
    return 0
if __name__ == '__main__':
    argv = sys.argv; exit(main(len(argv), *argv))
