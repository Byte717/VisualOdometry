"""python t4.py foot|road <first> <last>: cells with the fit of (b) for small misplacements, on the third adviser's scenes (geo.py), stored like his"""
from geo import *
w, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); T0 = time.time(); os.makedirs('cells5', exist_ok=True)
CM = {'down 5': (0, 5, 0), 'up 5': (0, -5, 0), 'ahead 5': (0, 0, 5), 'slanted 6': (3.5, 3.5, 3.5)}
for s in range(a, b):
    for k in (('room', 'street', 'square') if w == 'foot' else ('road',)):
        J = [n for n in [*CM, 'small'] if not os.path.exists(f'cells5/{k}_{s}_{n}.npz')]
        if not J: continue
        if time.time()-T0 > 35: sys.exit()
        S = scene(k, s); e = np.random.default_rng([4, s]); q = e.normal(0, .12, 3); d = e.normal(0, 2.5, 3)
        for n in J: o = one(S, CM.get(n, tuple(d)), tuple(q) if n == 'small' else (0, 0, 0)); np.savez_compressed(f'cells5/{k}_{s}_{n}.npz', **o)
        print(k, s, round(time.time()-T0), flush=True)
