import json
import numpy as np
import gapcalc as g
from tests import REAL


def main(argc: int, *argv: str) -> int:
    data, left = g.load(REAL)
    print('left out:', len(left))
    for x in left:
        print('  ', x)
    seed = 41
    out, ver, R, sums, alone = g.whole(data, seed)
    print('places after leaving out:', {h: len(sums[h][0]) for h in g.SEVEN}, 'photos:', {h: int(sums[h][0].sum()) for h in g.SEVEN})
    out['_meta'] = dict(units='D, H, H28 in log units; visible, gap, least_wrong_factor, unknown_x in percent', seed=seed, generator='numpy Philox',
                        input_sha256=g.SHA, models=g.MODELS, Q={n: dict(zip(g.MODELS, R[n]['Q'].tolist())) for n in R},
                        A=dict(zip(g.SEVEN, [dict(zip(g.MODELS, a)) for a in R['seven']['A'].tolist()])), left_out=left, verdict=ver, alone=alone)
    json.dump(out, open('out.json', 'w'), indent=1)
    for n in ('seven', 'three'):
        r = R[n]
        print('\n==', n, 'Q', {m: round(float(q), 6) for m, q in zip(g.MODELS, r['Q'])})
        print('visible <5%:', int((r['visible'] < 5).sum()), ' <10%:', int((r['visible'] < 10).sum()), ' survive:', int(r['survives'].sum()), ' survive 28:', int(r['survives28'].sum()),
              ' visible min/median/max', np.round([r['visible'].min(), np.median(r['visible']), r['visible'].max()], 3))
        for q, p in enumerate(g.PAIRS):
            o = out[n][g.pname(p)]
            print(f"{g.pname(p):42s} D {o['D']:+.8f} H {o['H']:.6f} vis {o['visible']:6.2f} gap {o['gap']:6.2f} df {o['df']:5.1f} {'S' if o['survives'] else '-'}{'28' if o['survives28'] else ''}")
        for k, o in out[n].items():
            if o['survives']:
                for dd in ('0.04', '0.08'):
                    c = o[dd]
                    print('  ', k, dd, {h: None if v is None else round(v, 3) for h, v in c['least_wrong_factor'].items()}, 'together', c['known_together'], round(c['D_left_known_together'], 6),
                          'x', c['unknown_x'] and round(c['unknown_x'], 3), 'single', c['single_flips'], 'FLIPS' if c['flips'] else 'stays')
    print()
    for dd in ver:
        print(dd, json.dumps(ver[dd], indent=1))
    for h, a in alone.items():
        v = [o['visible'] for o in a.values()]
        print('alone', h, 'visible min/median/max', np.round([min(v), np.median(v), max(v)], 2), 'survive', sum(o['survives'] for o in a.values()), 'survive28', sum(o['survives28'] for o in a.values()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
