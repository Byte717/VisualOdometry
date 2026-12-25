"""python t1.py <world> <first> <last> <conds> <out> : gate on other people's and own worlds, made-up. seconds limit 50"""
from gate import *
import json, time, os, worlds, own_judge as j
from worlds import *
kind, a, b, conds, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(','), sys.argv[5]; T0 = time.time()
AX = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, -1, 0], [0, 0, -1], [-1, 0, 0]], float); walk0 = worlds.walk
def poor(G, busy):
    h = G.uniform(1.4, 1.7); L, R, E = -G.uniform(6, 12), G.uniform(6, 12), G.uniform(18, 28); S = [('plane', 1, h), ('plane', 0, L), ('plane', 0, R), ('plane', 2, E)]+things(G, h, L, R, E, G.integers(4, 7)); return S, things(G, h, L, R, E, 2), things(G, h, L, R, E, 1)
def crowd(G, busy):        # own: twice the things, bushes, and many things that only one of the two saw
    h = G.uniform(1.4, 1.7); L, R, E = -G.uniform(2.5, 8), G.uniform(2.5, 8), G.uniform(9, 26); S = [('plane', 1, h), ('plane', 0, L), ('plane', 0, R), ('plane', 2, E)]+things(G, h, L, R, E, G.integers(40, 65))+[bush(G, h, L, R, E) for _ in range(G.integers(3, 7))]; return S, things(G, h, L, R, E, 10), things(G, h, L, R, E, 5)
def judge(seed):
    G = np.random.default_rng(300+seed); r = j.row(760, 570); B = []
    for _ in range(12):
        z = G.uniform(1.8, 11); x = G.uniform(-.6, .6)*z; w, h, l = G.uniform(.2, .9), G.uniform(.4, 2.6), G.uniform(.2, .8); B.append((x-w/2, 1.5-h, z, x+w/2, 1.5, z+l))
    fl, Q, lim = 1.5, [(0, -12.), (0, 12.), (2, 24.)], (-12, 12, -4, 1.5, .5, 24); T, img = j.paint(r, B, fl, Q, seed); P = j.skin(B, fl, Q, lim, 30, G); return r, img, P[P[:, 2] > .05].astype(float)
def make(s, px=760):
    if kind == 'judge': return judge(s)
    if kind == 'truck': return worlds.truck(s)[:3]
    if kind == 'jam': return jam(s)
    worlds.walk = dict(busy=walk0, poor=poor, crowd=crowd)[kind]; return worlds.foot(s, px, True)[:3]
def jam(s):                # own: trucks with three times the things and many that only one of the two saw
    class G2:              # hands on to the generator, but answers the question "how many things" with a larger number
        def __init__(q, g): q.g = g
        def integers(q, a, b): return q.g.integers(75, 110)
        def __getattr__(q, n): return getattr(q.g, n)
    old = np.random.default_rng; np.random.default_rng = lambda x=None: G2(old(x)) if x == 1000+s else old(x)
    try: r, img, P = worlds.truck(s)[:3]
    finally: np.random.default_rng = old
    g = old(9000+s); K = np.array(r['K']); H, W = img.shape[:2]            # patches on the photo that no laser saw; 6% of the laser's points belong to things that have moved by 1 to 3 m
    for _ in range(12): x, y = int(g.uniform(0, W)), int(g.uniform(.25*H, .95*H)); w, h = int(g.uniform(8, 90)), int(g.uniform(8, 120)); img[y:y+h, x:x+w] = int(g.uniform(20, 235))
    for _ in range(12):
        z = np.exp(g.uniform(np.log(6), np.log(40))); c = np.array([g.uniform(-.6, .6)*z, g.uniform(-.2, .35)*z, z]); k = (abs(P-c) < np.array([.6, 1.5, 1.5])).all(1); P[k] += np.array([g.choice([-1, 1])*g.uniform(1, 3), 0, 0])
    return r, img, P
for s in range(a, b):
    done = {(q['seed'], q['cond']) for q in map(json.loads, open(out))} if os.path.exists(out) else set(); todo = [c for c in conds if (s, c) not in done]
    if not todo: continue
    if time.time()-T0 > 40: break
    r, img, P0 = make(s); g = np.random.default_rng(70000+s)
    for c in conds:
        q, d = np.zeros(3), np.zeros(3); e = g.normal(0, .025, 3), g.normal(0, .12, 3); f = c.lstrip('+'); P = P0
        if c.startswith('+') or c == 'small': d, q = e                       # a small error of its own: 4 cm and .2 degrees
        if c == 'mid': d, q = e[0]*1.6, e[1]*2
        if f == 'other': P = make(s+500)[2]
        elif f[0] == 't' and f[1:].isdigit(): w = g.normal(size=3); q = q+w/np.linalg.norm(w)*float(f[1:])
        elif f[0] in 'sda' and f[1:].isdigit(): k = 'sda'.index(f[0]); d = d+I3[k]*g.choice([-1, 1])*float(f[1:])/100
        elif f.isdigit(): d = d+AX[s % 6]*float(f)/100
        if c not in todo: continue
        P = Ro.from_euler('xyz', q, degrees=True).apply(P)+d; P = P[P[:, 2] > .05]; t0 = time.process_time(); o, n = scores(P, r, img); y = answer(o); open(out, 'a').write(json.dumps(dict(world=kind, seed=s, cond=c, n=n, y=y, y_old=answer(o, True), near=float(o[:33].max()), far=float(o[995:].max()), mean=float(o[995:].mean()), cpu=round(time.process_time()-t0, 2)))+'\n')
    print(kind, s, round(time.time()-T0), flush=True)
