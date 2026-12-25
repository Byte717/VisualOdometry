"""python t2.py foot|road <first> <last> <out>: the gate on the third adviser's scenes, the cases that today's rules let through, a passer-by, a wet road"""
from trail import *
import gate, json
w, a, b, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; T0 = time.time()
CM = {'right': (0, 0, 0), 'ahead 10': (0, 0, 10), 'side 10': (10, 0, 0), 'down 10': (0, 10, 0), 'ahead 25': (0, 0, 25), 'ahead 50': (0, 0, 50), 'side 25': (25, 0, 0), 'side 50': (50, 0, 0), 'down 25': (0, 25, 0), 'down 50': (0, 50, 0), 'down 5': (0, 5, 0), 'up 5': (0, -5, 0), 'ahead 5': (0, 0, 5), 'side 5': (5, 0, 0), 'slanted 6': (3.5, 3.5, 3.5)}
for s in range(a, b):
    for k in (('room', 'street', 'square') if w == 'foot' else ('road',)):
        done = {(q['kind'], q['seed']) for q in map(json.loads, open(out))} if os.path.exists(out) else set()
        if (k, s) in done: continue
        if time.time()-T0 > 38: sys.exit()
        S = scene(k, s); r, B, pl, P0, _, img = S; g = np.random.default_rng([3, s]); e = np.random.default_rng([4, s]); X = {n: P0+np.array(c, np.float32)/100 for n, c in CM.items()}; v = e.normal(size=3); X['small'] = Ro.from_euler('xyz', e.normal(0, .12, 3), degrees=True).apply(P0)+e.normal(0, .025, 3); X['turn 1'] = Ro.from_rotvec(np.radians(v/np.linalg.norm(v))).apply(P0); u = e.normal(size=3); X['mixed 10'] = P0+(.1*u/np.linalg.norm(u)).astype(np.float32)
        if w == 'foot':
            for n, E in (('crosses 3 m', person(-2, 2, 3, 3.3, g)), ('crosses 6 m', person(-3.8, 3.8, 6, 6.3, g))): X[n] = np.r_[P0, E[E[:, 2] < pl[3][1]]]
        else:
            for n, q in (('wet 10 m', 10), ('wet 20 m', 20)): X[n] = wet(r, B, pl, q, 1, g)
        o = {}
        for n, P in X.items(): P = P[P[:, 2] > .05]; y, m = gate.scores(P, r, img); o[n] = [m, gate.answer(y)]
        open(out, 'a').write(json.dumps(dict(kind=k, seed=s, o=o))+'\n'); print(k, s, round(time.time()-T0), flush=True)
