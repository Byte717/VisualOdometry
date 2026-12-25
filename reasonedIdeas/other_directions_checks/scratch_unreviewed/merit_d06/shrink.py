def main(argc: int, *argv: str) -> int:
    import numpy as np
    d = np.load(argv[1], allow_pickle=False)
    E, runs, ds, fn, pl = d['E'], list(d['runs']), d['ds'], d['fn'], d['pl']
    def place(s, f, p):
        if s == 'NYUv2':
            return str(int(f) // 8)
        if s == 'DDAD':
            return str(int(f.split('/')[1]) // 80)
        return str(p)
    P = np.array([place(ds[i], fn[i], pl[i]) for i in range(len(ds))])
    sets = ['KITTI', 'DDAD', 'NYUv2', 'iBims-1', 'ETH3D', 'DIODE', 'HAMMER']
    rng = np.random.default_rng(1)
    def pmean(a, places):
        u = sorted(set(places)); return np.mean([np.mean(a[places == x]) for x in u])
    for m in argv[2].split(','):
        j = runs.index(m); e = E[:, j]
        out = []; gains = {1: [], 3: [], 5: [], 10: []}
        for s in sets:
            idx = np.where(ds == s)[0]; es = e[idx]; Ps = P[idx]; ups = np.array(sorted(set(Ps)))
            oth = [t for t in sets if t != s]
            mus = np.array([np.median(e[ds == t]) for t in oth])
            mu0 = np.median(e[ds != s])
            tau2 = np.var(mus - mu0)  # spread of set offsets, other sets only
            sig2 = np.mean([np.var(e[ds == t]) for t in oth])  # within-set photo variance, other sets only
            row = f'{s:8s}'
            for n in (1, 3, 5, 10):
                if n >= len(ups):
                    row += f' n={n}   nan '; continue
                w = n * tau2 / (n * tau2 + sig2)
                g = []
                for _ in range(1000):
                    cal = rng.choice(ups, n, replace=False)
                    picks = [rng.choice(np.where(Ps == c)[0]) for c in cal]
                    c = mu0 + w * (np.mean(es[picks]) - mu0)
                    keep = ~np.isin(Ps, cal)
                    g.append(pmean(np.abs(es[keep] - c), Ps[keep]) / pmean(np.abs(es[keep]), Ps[keep]))
                gg = 100 * (1 - np.mean(g)); gains[n].append(gg)
                row += f' n={n} {gg:+5.1f}%'
            out.append(row + f'  (w at n=5 {5*tau2/(5*tau2+sig2):.2f})')
        print('==', m, 'shrunk toward the other-sets constant')
        print('\n'.join(out))
        print('  mean over sets with value: ' + ' '.join(f'n={n} {np.mean(v):+.1f}% ({len(v)} sets)' for n, v in gains.items()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
