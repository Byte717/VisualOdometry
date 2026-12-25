"""Trucks, height fault everywhere, literal words: allowed share by the height put in and by the rest. And foot with a wider uncertainty."""
import numpy as np
from g1 import bounds, L
g = np.random.default_rng(12); N = 1500
def rest(n, split, R): s = np.sqrt(np.array(split))*R; return [s[0]*np.abs(g.normal(1, .5, n))/np.sqrt(1.25)]+[x*g.standard_normal(n) for x in s[1:]]
for h in (3.6, 4.4, 5.1, 5.3):
    o = []
    for R in (.012, .015):
        c = np.zeros(3)
        for _ in range(N):
            r = rest(26, (.49, .33, .18), R); d = g.normal(.0155, .004, 26)*h/4.4; a = bounds(np.column_stack([*r, d]))[0] <= L; b = bounds(np.column_stack([r[0], r[1]+d, r[2]]))[0] <= L; c += [a, b, a and b]
        o.append('/'.join(f'{x:.2f}' for x in c/N))
    print(f'height {h} cm, size {.0155*h/4.4:.4f}: literal/makers/both at rest .012: {o[0]}, at .015: {o[1]}')
for u in (.007, .010, .015):
    print('foot, uncertainty', u, {R: round(np.mean([bounds(np.column_stack([*rest(31, (.64, .36), R), g.normal(0, u, 31)]))[0] <= L for _ in range(N)]), 2) for R in (.012, .015, .018, .021)})
for u in (.005, .008): print('trucks, uncertainty', u, {R: round(np.mean([bounds(np.column_stack([*rest(26, (.49, .33, .18), R), g.normal(0, u, 26)]))[0] <= L for _ in range(N)]), 2) for R in (.012, .015)})
