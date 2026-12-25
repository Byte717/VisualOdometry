def main(argc: int, *argv: str) -> int:
    import numpy as np, itertools
    d = np.load(argv[1], allow_pickle=False)
    E, runs, ds, pl = d['E'], list(d['runs']), d['ds'], d['pl']
    M = ['moge2', 'moge3', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'depthpro2', 'depth_pro']
    sets = ['KITTI', 'DDAD', 'NYUv2', 'ETH3D', 'DIODE', 'HAMMER', 'iBims-1']
    def setstat(r, s):
        m = np.where(ds == s)[0]; P = pl[m]; e = E[m, runs.index(r)]
        ups = sorted(set(P))
        pe = np.array([e[P == u].mean() for u in ups]); pa = np.array([np.abs(e[P == u]).mean() for u in ups])
        return pe.mean(), pa.mean()
    st = {(r, s): setstat(r, s) for r in M for s in sets}
    out = ['per pair: SD over 7 sets of signed gap (truth-free) | SD over sets of |e| gap | |e| winner flips (sets where B wins / 7) | SD over sets of the pair midpoint (holds any set truth offset)']
    rows = []
    for a, b in itertools.combinations(M, 2):
        sg = np.array([st[(a, s)][0] - st[(b, s)][0] for s in sets])
        ag = np.array([st[(a, s)][1] - st[(b, s)][1] for s in sets])
        mid = np.array([(st[(a, s)][0] + st[(b, s)][0]) / 2 for s in sets])
        rows.append((a, b, sg.std(ddof=1), ag.std(ddof=1), int((ag > 0).sum()), mid.std(ddof=1)))
    for a, b, x, y, w, z in rows:
        out.append(f'{a:24s} {b:24s} signed-gap sd {x:.3f} | abs-gap sd {y:.3f} | B better on {w}/7 | midpoint sd {z:.3f}')
    out.append('medians: signed-gap sd %.3f, abs-gap sd %.3f, midpoint sd %.3f' % tuple(np.median([r[i] for r in rows]) for i in (2, 3, 5)))
    txt = '\n'.join(out)
    open(argv[2], 'w').write(txt + '\n')
    print('\n'.join(out[-6:]))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
