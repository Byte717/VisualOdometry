"""Second review of X24: G3 on X22's real records (pass/fail only), gate-sample checks against X22's L list (identity fields only),
NaN check of the published errors on the gate rows (count only), extra judge plants. No X22 error value is printed.
usage: python check_fixes.py <X24 dir> <results dir>"""
import gzip, json, os, sys
from collections import Counter
import numpy as np


def main(argc, *argv):
    x24, res = argv[1], argv[2]
    sys.path.insert(0, os.path.join(x24, 'code'))
    import compare
    J = json.load(open(os.path.join(x24, 'sample.json')))
    photos, gates = J['photos'], J['gate']
    recs = os.path.join(res, 'x22', 'records.jsonl.gz')
    npz = os.path.join(res, 'dimed_errors', 'errors_44runs.npz')
    # 1. X22's L list (identity fields only)
    L = set(); Lplace = {}; Lmaps = Counter(); hdr = Counter()
    with gzip.open(recs, 'rt') as f:
        for line in f:
            r = json.loads(line)
            hdr['has set/id/model/cam'] += all(k in r for k in ('set', 'id', 'model', 'cam'))
            hdr['lines'] += 1
            if r.get('frame') == 'L':
                L.add((r['set'], r['id'])); Lplace[(r['set'], r['id'])] = str(r['place'])
                if r['model'] in compare.MODELS and r['cam'] in compare.CAMS and r.get('e') is not None:
                    Lmaps[(r['set'], r['id'])] += 1
    print('X22 records', dict(hdr), 'L photos', len(L), dict(Counter(s for s, _ in L)))
    g = [(p['set'], p['id']) for p in gates]
    print('gate photos in X22 L list:', sum(x in L for x in g), '/ 40')
    print('gate photos with all 10 X22 L maps (5 models x U,K, e not null):', sum(Lmaps[x] == 10 for x in g), '/ 40')
    print('gate place equals X22 place:', sum(Lplace.get((p['set'], p['id'])) == p['place'] for p in gates), '/ 40')
    for s in ('HAMMER', 'KITTI'):
        allp = sorted({Lplace[x] for x in L if x[0] == s})
        gp = Counter(p['place'] for p in gates if p['set'] == s)
        print(f'  {s}: X22 L places {len(allp)}; gate places {len(gp)}, per place {sorted(set(gp.values()))}; '
              f'gate places == every second sorted place: {sorted(gp) == allp[::2]}' if s == 'KITTI' else
              f'  {s}: X22 L places {len(allp)}; gate places {len(gp)}, per place {sorted(set(gp.values()))}; all places: {sorted(gp) == allp}')
    print('  other sets:', dict(Counter(p['set'] for p in gates if p['set'] not in ('HAMMER', 'KITTI'))))
    main_keys = {(p['set'], p['id']) for p in photos}
    print('gate also in main:', sum(x in main_keys for x in g))
    # 2. published errors at gate rows: NaN count only
    z = np.load(npz, allow_pickle=True)
    ds, fn = np.asarray(z['ds']).astype(str), np.asarray(z['fn']).astype(str)
    runs = [str(x) for x in z['runs']]
    row = {(a, b): i for i, (a, b) in enumerate(zip(ds, fn))}
    cols = [runs.index(m + s) for m in compare.MODELS for s in ('', '_withK')]
    gi = [row[x] for x in g]
    print('published errors at gate rows, 10 runs: NaN count', int(np.isnan(z['E'][np.ix_(gi, cols)]).sum()))
    # 3. G3 on the real records
    x22 = compare.load_x22(recs, photos, gates)
    print('X22 records loaded: W', sum(k[2] == 'W' for k in x22), 'L', sum(k[2] == 'L' for k in x22))
    ok, r = compare.g3(x22, photos)
    print('G3 on real X22 records:', 'PASS' if ok else 'FAIL', r)
    # 4. extra plants on the real records (marks only)
    W = {k: v for k, v in x22.items() if k[2] == 'W'}

    def plant(where, val):
        m = {k: dict(v) for k, v in W.items()}
        for k in m:
            if where(k):
                m[k]['e'] = float(m[k]['e']) + val
        return compare.judge(m, W, photos)[1]
    print('extra: +.005 DDAD unidepth_v2 K only (pooled cells would call this REPRODUCED):',
          plant(lambda k: k[0] == 'DDAD' and k[3] == 'unidepth_v2' and k[4] == 'K', .005)['OTHER'])
    print('extra: +.005 ETH3D moge2 U only:', plant(lambda k: k[0] == 'ETH3D' and k[3] == 'moge2' and k[4] == 'U', .005)['OTHER'])
    one_kitti_drive = sorted({p['place'] for p in photos if p['set'] == 'KITTI'})[0]
    ids = {(p['set'], p['id']) for p in photos if p['set'] == 'KITTI' and p['place'] == one_kitti_drive}
    print('extra: +.05 on one KITTI drive (2 photos), every model:', plant(lambda k: (k[0], k[1]) in ids, .05)['KITTI'])
    one = next(iter(sorted(ids)))
    print('extra: +.05 on one KITTI photo, every model:', plant(lambda k: (k[0], k[1]) == one, .05)['KITTI'])
    m = {k: dict(v) for k, v in W.items()}
    kk = next(k for k in m if k[0] == 'HAMMER' and k[3] == 'unik3d')
    m[kk]['fed'] = list(m[kk]['fed'])[::-1]
    print('extra: one HAMMER fed size transposed:', compare.judge(m, W, photos)[1]['HAMMER'])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
