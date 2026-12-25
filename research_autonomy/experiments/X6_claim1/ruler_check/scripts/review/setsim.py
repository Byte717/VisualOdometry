"""Chance that a set stops, my worlds. Real numbers of scenes per place (from the proposer's a4.py). Every place has one kind of surroundings; each of its scenes is one of my scenes of that kind, with all its photos together. Light: 70% day, 15% blur, 15% night."""
import sys; sys.dont_write_bytecode = True
import numpy as np, ana, json
RUL = dict(trucks=[71, 9, 8, 7, 5, 2, 2, 2, 2]+[1]*17, foot=[4, 3, 3, 3, 3, 3]+[2]*6+[1]*19); SCO = dict(trucks=[1]*75, foot=[3]*4+[2]*54+[1]*46); KIN = dict(foot=('market', 'indoor', 'park', 'square'), trucks=('city', 'rural', 'depot')); MOST = {'trucks': (1, 3), 'foot': (1, 5)}
O = ana.load(lambda k, s, l, w: w == 0); LI = ('day', 'blur', 'night')
def bank(st, cond, rule, kinds):
    """kind, light -> scenes x photos of codes"""
    return {(k, l): np.array([[p[0][rule] for p in v[cond]] for q, v in O.items() if q[0] == k and q[2] == l and cond in v]) for k in kinds for l in LI}
def stop(st, good, bad=None, n=0, rule='prop', limit=.10, scored=0, kinds=None, draws=2000, seed=1, camera=False, half=False):
    """camera: the bad condition in photo 0 of every scene. half: the bad condition in half of the scenes. -> stop, by share, by places, by 'nowhere', mean share"""
    g = np.random.default_rng(seed); kinds = kinds or KIN[st]; plan = (SCO if scored else RUL)[st]; A, B = bank(st, good, rule, kinds), bank(st, bad or good, rule, kinds); N = len(plan); R = np.zeros((draws, 4))
    for d in range(draws):
        wrong = set(g.permutation(N)[:n]); S, E, F_ = [], 0, 0
        for p, m in enumerate(plan):
            k = kinds[g.integers(len(kinds))]; X = []
            for _ in range(m):
                q = (k, LI[g.choice(3, p=(.7, .15, .15))]); Z = B if p in wrong or (half and g.random() < .5) else A; i = g.integers(len(Z[q])); x = Z[q][i].copy()
                if camera: x[0] = B[q][min(i, len(B[q])-1)][0]
                X.append(x)
            ask = [x[x > 0] for x in X if (x > 0).any()]; al = np.concatenate(X); S.append(np.mean([(x != 3).mean() for x in ask]) if ask else 1.); E += not (al == 3).any(); F_ += bool((al > 0).any() and not (al > 1).any())
        R[d] = np.mean(S), np.mean(S) > limit+1e-9, E > MOST[st][scored], F_ > 0
    a, b, c = R[:, 1] > 0, R[:, 2] > 0, R[:, 3] > 0; return (b.mean() if scored else (a | b | c).mean()), a.mean(), b.mean(), c.mean(), R[:, 0].mean()
if __name__ == '__main__':
    say = lambda x: f"STOP {x[0]:.2f} (share {x[1]:.2f}, places {x[2]:.2f}, nowhere {x[3]:.2f}; mean share of no {x[4]:.2f})"; D = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    for st in sys.argv[1].split(','):
        c = lambda *a, **k: stop(st, *a, draws=D, **k); known = [('known fault, every scene: 4.4 cm low', 'low', None, {}), ('late photos only, half of the scenes by 28 cm', 'right', 'late28', dict(half=True)), ('both known faults, half of the scenes late', 'low', 'low+late28', dict(half=True)), ('late by 14 cm in half', 'right', 'late14', dict(half=True))] if st == 'trucks' else [('known fault, every scene: 6.6 cm slanted', 'filed', None, {})]
        print(f"\n{st}: my scenes", {k: sum(q[0] == k for q in O) for k in KIN[st]})
        for name, a, b, k in [('all exactly right', 'right', None, {}), ('all 2 cm and .1 degrees off, random', '2cm', None, {}), ('all 4 cm and .2 degrees off, random', '4cm', None, {})]+known+[('1 place 25 cm down', 'right', 'down25', dict(n=1)), ('2 places 25 cm down', 'right', 'down25', dict(n=2)), ('2 places 25 cm ahead', 'right', 'ahead25', dict(n=2)), ('1 place, another laser', 'right', 'other', dict(n=1)), ('one camera of the scene 25 cm down', 'right', 'down25', dict(camera=True)), ('every place 10 cm down', 'down10', None, {}), ('every place 15 cm down', 'down15', None, {}), ('every place 10 cm ahead', 'ahead10', None, {}), ('every place 15 cm ahead', 'ahead15', None, {})]:
            x = c(a, b, **k); y = c(a, b, limit=.15, **k); z = c(a, b, scored=1, **k); print(f"  {name:46s} {say(x)} | limit 15%: {y[0]:.2f} | scored photos {z[0]:.2f}", flush=True)
        for k in KIN[st]: x, y = c('right', kinds=(k,)), c('2cm', kinds=(k,)); print(f"  only {k:8s} right {say(x)} | 2 cm off {y[0]:.2f}")
