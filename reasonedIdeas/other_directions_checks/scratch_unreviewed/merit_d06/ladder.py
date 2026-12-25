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
    rng = np.random.default_rng(0)
    ND = 1000
    def pmean(a, places):
        u = sorted(set(places))
        return np.mean([np.mean(a[places == x]) for x in u])
    for m in argv[2].split(','):
        j = runs.index(m); e = E[:, j]
        print('==', m)
        tot = {}
        for s in sets:
            idx = np.where(ds == s)[0]; es = e[idx]; Ps = P[idx]
            ups = np.array(sorted(set(Ps)))
            base = pmean(np.abs(es), Ps)
            other = np.where(ds != s)[0]
            c_else = np.median(e[other])
            r1 = pmean(np.abs(es - c_else), Ps)
            res = {}
            for n in (1, 3, 5, 10):
                if n >= len(ups):
                    res[n] = np.nan; continue
                g = []
                for _ in range(ND):
                    cal = rng.choice(ups, n, replace=False)
                    picks = [rng.choice(np.where(Ps == c)[0]) for c in cal]
                    c = np.median(es[picks])
                    keep = ~np.isin(Ps, cal)
                    g.append(pmean(np.abs(es[keep] - c), Ps[keep]) / pmean(np.abs(es[keep]), Ps[keep]))
                res[n] = 1 - np.mean(g)
            # rung 5: one labelled photo from same place, leave-one-out (places with >=2 photos)
            g5 = []; gb = []
            for u in ups:
                ii = np.where(Ps == u)[0]
                if len(ii) < 2: continue
                vals = []
                for k in ii:
                    others = ii[ii != k]
                    vals.append(np.mean(np.abs(es[k] - es[others])))
                g5.append(np.mean(vals)); gb.append(np.mean(np.abs(es[ii])))
            r5 = 1 - np.mean(g5) / np.mean(gb) if g5 else np.nan
            orc_set = 1 - pmean(np.abs(es - np.median(es)), Ps) / base
            tot[s] = (base, r1, res, r5, orc_set)
            print(f'{s:8s} places {len(ups):4d} base {base:.3f} | const-elsewhere {100*(1-r1/base):+5.1f}% | n=1 {100*res[1]:+5.1f}% n=3 {100*res[3]:+5.1f}% n=5 {100*res[5]:+5.1f}% n=10 {100*res[10]:+5.1f}% | oracle set-const {100*orc_set:+5.1f}% | same-place LOO 1 photo {100*r5:+5.1f}% (places>=2 photos {len(g5)})')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
