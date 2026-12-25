"""What reading (b) and (c) like (a) does, on the third adviser's stored cells (his 24 places) and my 5 cm cells. python a3.py foot|road"""
import os, sys, warnings; warnings.simplefilter('ignore')
sys.path.insert(0, '/private/tmp/claude-501/s/926784174036/scratchpad/need_end')
from chain import *
def scatter(o, bands):           # as in chain.py, but with one sign for both readings, so that the average over places can be subtracted
    v = OLD(o, bands); near = [b for b in bands if b[1] <= TT.ROOF] or [TT.LENT]
    for n, i, B in (('b', 1, bands), ('c', 2, near), ('c', 3, near)):
        if n in o and np.isfinite(v[i]): y = -ana.shift(o[n][0][TT.inside(o[n][1], B)]); v[i] = y if abs(y) > abs(v[i]) else v[i]
    return v
import chain; chain.scatter = scatter
HERE = '/private/tmp/claude-501/s/926784174036/scratchpad/ruler_proposal/'; THERE = '/private/tmp/claude-501/s/926784174036/scratchpad/need_end/'
def load(where, n):
    ks, m, b = ana.KIND[where]; O = []
    for k in ks:
        for s in range(m):
            for d in (HERE+'cells5', THERE+'cells'):
                f = f'{d}/{k}_{s}_{n}.npz'
                if os.path.exists(f): O.append({**np.load(f), 'kind': k}); break
    return O
def both(L, kind):
    """R0: today. R1: bands cut as today, then tau with (b), (c) read like (a), the larger value counts. R2: read like (a) everywhere (third adviser)."""
    R0 = told(L, kind, 'fit'); R2 = told(L, kind, 'fit+'); P, W, T = ruler(L, kind, 'fit+'); keep = [b for b in zip(TT.BANDS[kind], TT.BANDS[kind][1:]) if f'{b[0]:g}-{b[1]:g}' not in R0['bands_cut']]; t1 = p1 = None
    if keep:
        w = {s: x for (_, s), x in W.items()}; rest = TT.look(TT.enough(P, keep), w, keep, kind)[0]; up = TT.lift(rest, TT.scored(T, kind, 'bound', keep)); t1 = None if up['tau_total'] is None else max(up['tau_total'], R0['tau_total'] or 0); p1 = up['tau_place']
    TT.photo = OLD; return R0, (t1, p1, keep), R2
if __name__ == '__main__':
    where, kind = ('foot', 'wanderland') if sys.argv[1] == 'foot' else ('road', 'trucks'); f = lambda v: 'none ' if v is None else f'{v:.3f}'
    for n in sys.argv[2].split(',') if len(sys.argv) > 2 else ['right', 'small', 'down 5', 'up 5', 'ahead 5', 'slanted 6', 'down 10', 'ahead 10', 'side 10', 'mixed 10', 'ahead 25', 'ahead 50', 'side 25', 'side 50', 'down 25']:
        L = load(where, n)
        if len(L) < 10: continue
        R0, (t1, p1, B), R2 = both(L, kind); x = np.array([ana.shift(o['true'][TT.inside(o['d'], B)]) for o in L]) if B else np.array([np.nan]); x = x[np.isfinite(x)]; z = lambda R: [w[:28] for w in R['no_run'] if 'above' not in w]
        print(f"{where} {n:10s} n {len(L)} | cut {len(R0['bands_cut'])} | true mean {x.mean() if len(x) else np.nan:+.3f} spread {x.std() if len(x) else np.nan:.3f} | tau_total today {f(R0['tau_total'])}, read like (a) at the end {f(t1)}, everywhere {f(R2['tau_total'])} | stops today {'yes' if R0['no_run'] else 'no '} at the end {'yes' if R0['no_run'] or t1 is None or t1 > .025 else 'no '} everywhere {'yes' if R2['no_run'] else 'no '} | {z(R0)}", flush=True)
