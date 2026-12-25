def main(argc: int, *argv: str) -> int:
    import numpy as np
    d = np.load(argv[1], allow_pickle=False)
    E, runs, ds, fn = d['E'], list(d['runs']), d['ds'], d['fn']
    U = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'depthpro2', 'moge3']
    idx = [runs.index(r) for r in U]
    out = []
    # truth-free part: pairwise differences between two lines (MoGe-2 minus UniK3D), and the common part (mean of 7)
    for s in ['NYUv2', 'DDAD', 'KITTI']:
        m = ds == s
        f = fn[m]
        if s == 'NYUv2':
            pos = np.array([int(x) for x in f])
            grp = np.zeros(len(f), int)
        elif s == 'DDAD':
            pos = np.array([int(x.split('/')[1]) for x in f])
            grp = np.zeros(len(f), int)
        else:
            pos = np.array([int(x.split('/')[-1]) for x in f])
            drives = sorted(set(x.split('/')[0] for x in f))
            grp = np.array([drives.index(x.split('/')[0]) for x in f])
        Em = E[m][:, idx]
        common = Em.mean(1)
        common = common - common.mean()
        diff = Em[:, U.index('moge2')] - Em[:, U.index('unik3d')]
        diff = diff - diff.mean()
        o = np.lexsort((pos, grp))
        pos, grp, common, diff = pos[o], grp[o], common[o], diff[o]
        out.append(f'== {s}: n={m.sum()}, index range {pos.min()}..{pos.max()}')
        for name, v in [('common(mean of 7 runs, truth-dependent)', common), ('MoGe2-UniK3D difference (truth-free)', diff)]:
            var = v.var()
            line = []
            for lo, hi in [(1, 2), (2, 5), (5, 9), (9, 17), (17, 33), (33, 65), (65, 129), (129, 400), (400, 4000)]:
                prods = []
                for i in range(len(v)):
                    j = np.arange(i + 1, len(v))
                    g = pos[j] - pos[i]
                    sel = (g >= lo) & (g < hi) & (grp[j] == grp[i])
                    if sel.any():
                        prods.extend((v[i] * v[j[sel]]).tolist())
                if prods:
                    line.append(f'[{lo},{hi}):{np.mean(prods)/var:+.2f}(n={len(prods)})')
            out.append('  ' + name + ': ' + ' '.join(line))
    txt = '\n'.join(out)
    open(argv[2], 'w').write(txt + '\n')
    print(txt)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
