def main(argc: int, *argv: str) -> int:
    import numpy as np
    d = np.load(argv[1], allow_pickle=False)
    E, runs, ds, fn, pl = d['E'], list(d['runs']), d['ds'], d['fn'], d['pl']
    def place(s, f, p):
        if s == 'NYUv2':
            return str(int(f) // 8)
        if s == 'DDAD':
            return str(int(f.split('/')[1]) // 80)
        return p
    S = {'KITTI': .046, 'DDAD': .034, 'ETH3D': .041, 'NYUv2': .053, 'DIODE': .047, 'HAMMER': .15, 'iBims-1': .13}
    out = ['place-level SD of per-place mean error (set mean removed); S = truth scatter that alone gives c_place (X14 SPEC table)']
    for s in ['KITTI', 'DDAD', 'NYUv2', 'ETH3D', 'DIODE', 'HAMMER', 'iBims-1']:
        m = np.where(ds == s)[0]
        P = np.array([place(s, fn[i], pl[i]) for i in m])
        ups = sorted(set(P))
        res = []
        for j, r in enumerate(runs):
            e = E[m, j]
            pm = np.array([e[P == u].mean() for u in ups])
            res.append((pm.std(ddof=1), r))
        res.sort()
        out.append(f'== {s}: places {len(ups)}, S={S[s]}; smallest 5: ' + ', '.join(f'{r} {v:.3f}' for v, r in res[:5]))
    txt = '\n'.join(out)
    open(argv[2], 'w').write(txt + '\n')
    print(txt)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
