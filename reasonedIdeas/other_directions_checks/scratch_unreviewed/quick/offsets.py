def main(argc: int, *argv: str) -> int:
    import numpy as np
    d = np.load(argv[1], allow_pickle=False)
    E, runs, ds, pl = d['E'], list(d['runs']), d['ds'], d['pl']
    out = ['set-level signed mean error (places weighted equally) of every known-camera run (withK) and every unknown-camera run']
    for s in ['KITTI', 'DDAD', 'NYUv2', 'ETH3D', 'DIODE', 'HAMMER', 'iBims-1']:
        m = np.where(ds == s)[0]
        P = pl[m]
        ups = sorted(set(P))
        for tag, sel in [('withK', [r for r in runs if r.endswith('withK')]), ('noK', [r for r in runs if not r.endswith('withK')])]:
            vals = []
            for r in sel:
                e = E[m, runs.index(r)]
                vals.append(np.mean([e[P == u].mean() for u in ups]))
            vals = np.array(vals)
            out.append(f'{s:8s} {tag:5s} n_runs={len(vals):2d} mean {vals.mean():+.3f} sd {vals.std(ddof=1):.3f} min {vals.min():+.3f} max {vals.max():+.3f} share>0 {np.mean(vals>0):.2f}')
    txt = '\n'.join(out)
    open(argv[2], 'w').write(txt + '\n')
    print(txt)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
