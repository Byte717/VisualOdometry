import json
import numpy as np
import gapcalc as g
from tests import REAL


def main(argc: int, *argv: str) -> int:
    out = json.load(open('out.json'))
    z = np.load(REAL)
    runs, ds = list(z['runs']), z['ds']
    T = np.linspace(-g.LN2, g.LN2, 13863 // 2 * 2 + 1)     # step 0.0001
    mid = len(T) // 2
    worst = dict(D=0, vis=0, lwf=0, left=0, x=0)
    for n, sets in (('seven', g.SEVEN), ('three', g.THREE)):
        for name in [g.pname(p) for p in g.PAIRS]:
            a, b = name.split(' - ')
            o = out[n][name]
            curves = []
            for h in sets:                                  # plain loops, no use of gapcalc's functions
                ea, eb = (z['E'][ds == h, runs.index(m)] for m in (a, b))
                if o['survives']:
                    curves.append(np.array([np.mean(abs(ea - t)) - np.mean(abs(eb - t)) for t in T]))
                else:
                    curves.append(np.full(len(T), np.mean(abs(ea)) - np.mean(abs(eb))))
            C = np.array(curves)
            D = C[:, mid].mean()
            worst['D'] = max(worst['D'], abs(D - o['D']))
            if not o['survives']:
                continue
            s = np.sign(D)
            for q, h in enumerate(sets):
                f = s * (D + (C[q] - C[q, mid]) / len(sets))
                hit = abs(T[f <= 0])
                v = o['0.04']['least_wrong_factor'][h]
                if v is None:
                    assert not len(hit), (n, name, h)
                else:
                    worst['lwf'] = max(worst['lwf'], abs(hit.min() - np.log1p(v / 100)))
            for dd in (.04, .08):
                kn = {'KITTI': .01, 'NYUv2': .035, 'DIODE': dd}
                left = abs(D) + sum((s * C[q][abs(T) <= np.log1p(kn[h]) + 1e-12]).min() - s * C[q, mid] for q, h in enumerate(sets) if h in kn) / len(sets)
                worst['left'] = max(worst['left'], abs(left - o[str(dd)]['D_left_known_together']))
                assert (left <= 0) == o[str(dd)]['known_together'] == o[str(dd)]['flips']
            un = [q for q, h in enumerate(sets) if h not in kn]
            half = T[mid:]
            m = abs(D) + sum(np.minimum.accumulate(np.minimum(s * C[q][mid:], s * C[q][mid::-1])) - s * C[q, mid] for q in un) / len(sets)
            hit = half[m <= 0]
            x = o['0.04']['unknown_x']
            if x is None:
                assert not len(hit)
            else:
                worst['x'] = max(worst['x'], abs(hit[0] - np.log1p(x / 100)))
    print('largest differences against the plain route (log units; grid step 0.0001):', {k: float(v) for k, v in worst.items()})

    data, _ = g.load(REAL)
    sums = {h: g.place_sums(*data[h]) for h in g.SEVEN}
    for n, sets in (('seven', g.SEVEN), ('three', g.THREE)):
        H, S, S28, vis, H28 = [], [], [], [], []
        for seed in range(100, 112):
            W = {h: g.draw_counts(len(sums[h][0]), [seed, q]) for q, h in enumerate(g.SEVEN)}
            r = g.ranges(sums, sets, W)
            H.append(r['H']); S.append(r['survives']); S28.append(r['survives28']); vis.append(r['visible']); H28.append(r['H28'])
        H, S, S28, vis, H28 = map(np.array, (H, S, S28, vis, H28))
        Hm = np.array([out[n][g.pname(p)]['H'] for p in g.PAIRS])
        print(n, 'largest change of H over 12 other draws:', round(float(100 * np.abs(H / Hm - 1).max()), 2), '% of H;  <5%:', sorted(set((vis < 5).sum(1).tolist())), ' <10%:', sorted(set((vis < 10).sum(1).tolist())),
              ' survive:', S.sum(1).tolist(), ' survive28:', S28.sum(1).tolist())
        for q, p in enumerate(g.PAIRS):
            D = abs(r['D'][q])
            m, m28 = D / H[:, q].mean(), D / H28[:, q].mean()
            if abs(m - 1) < .10 or abs(m28 - 1) < .10:
                print('   near a limit:', g.pname(p), 'D/H', round(float(m), 3), f'survives {S[:, q].sum()}/12', 'D/H28', round(float(m28), 3), f'survives28 {S28[:, q].sum()}/12')
    # the json has what was asked for
    for n in ('seven', 'three'):
        assert len(out[n]) == 28
        for o in out[n].values():
            assert {'D', 'H', 'visible', 'gap', 'survives', 'survives28'} <= set(o)
            assert o['survives'] == ('0.04' in o) == ('0.08' in o)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
