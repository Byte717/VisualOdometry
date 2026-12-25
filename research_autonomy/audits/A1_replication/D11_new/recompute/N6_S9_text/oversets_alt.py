"""Over-sets values under two readings: (P) arithmetic mean of the seven per-set % gains, t interval;
(L) mean of ln(A_s/B_s), t interval, reported as 100(1 - exp(.)) (X29b R4, read after the first comparison)."""
import json, math, sys
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N6_S9_text')
import numpy as np
from s9lib import SETS, Data, Engine, klass, t_interval, T975_6
from run_all import build_rows, OUT


def main(argc, *argv):
    d = Data(); en = Engine(d); R = build_rows(d.runs18); D0 = d.draws('data', 0, 1)
    out = {}
    for r in sorted(R):
        row = R[r]; o = {}
        for n, c in row['comps'].items():
            if c[0] != 'gain':
                continue
            sa = en.S(c[1], D0, SETS)[0]; sb = en.S(c[2], D0, SETS)[0]
            gset = 100 * (1 - sa / sb)
            m, lo, hi = t_interval(gset)
            dl = np.log(sa / sb); dm = dl.mean(); h = T975_6 * dl.std(ddof=1) / math.sqrt(7)
            Lm, Llo, Lhi = 100 * (1 - math.exp(dm)), 100 * (1 - math.exp(dm + h)), 100 * (1 - math.exp(dm - h))
            o[n] = {'P': [m, lo, hi, klass(lo, hi)], 'L': [Lm, Llo, Lhi, klass(Llo, Lhi)],
                    'per_set_gain': dict(zip(SETS, gset.round(3).tolist()))}
        out[r] = o
    json.dump(out, open(OUT + 'oversets.json', 'w'), indent=1)
    for r, o in out.items():
        for n, v in o.items():
            if len(o) > 5 and n not in ('depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2'):
                continue
            print(r, n, 'P', [round(x, 1) if isinstance(x, float) else x for x in v['P']], 'L', [round(x, 1) if isinstance(x, float) else x for x in v['L']])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
