"""Readers and the chance that all marks pass together if the repair is right. Counts from gate.md; my own draws."""
import numpy as np
from scipy.stats import norm
g = np.random.default_rng(8); N = 40000
def count(p, scenes, per, rho=.9):
    z = np.sqrt(rho)*g.standard_normal((N, scenes, 1))+np.sqrt(1-rho)*g.standard_normal((N, scenes, per)); return (z < norm.ppf(p)).sum((1, 2))
for p in (.1, .2, .33): print(f'false wrong {p}: foot at most 10 of 24: {(count(p, 8, 3) <= 10).mean():.2f}; trucks at most 4 of 12: {(count(p, 6, 2) <= 4).mean():.2f}')
for p in (.7, .9): print(f'fault left, called wrong {p}: foot passes {(count(p, 8, 3) <= 10).mean():.3f}, trucks {(count(p, 6, 2) <= 4).mean():.3f}')
# one bad scanner of 8, 7 right, false wrong .1/.2
for p in (.1, .2):
    x = count(p, 7, 3)+count(.9, 1, 3); print(f'one scanner still wrong among eight, false wrong {p}: passes {(x <= 10).mean():.2f}')
f = .99*.99*.97; print('foot marks if right and shift varies 3 mm:', round(f, 2), '; at 5 mm:', round(.52*.99*.97, 2)); t = .93*.95*.99*.99; print('truck marks 1 to 7 if right:', round(t, 2))
for a, b, n in ((1, 1, 'likely false-wrong .1'), (.96, .88, '.2'), (.77, .62, '.33')): print(n, 'all marks but tau, both sets, 3 mm:', round(f*t*a*b, 2), ' 5 mm:', round(.5*t*a*b, 2))
