"""T03 candidate 1: 'misfit that matters' (Table S4, N477-N486) is sized from the spread of SINGLE-photo pushes (size.py table(): up_down),
while Table 4's S is sqrt(cov of PLACE means) (paper_numbers_3.py alone()). Within a place the misfit is fixed, so photo-to-photo variation
of the push inside a place is divided by n_p in the place mean.  Var(place-mean push) = ud^2 - w * same^2 * (1 - mean(1/n_p)),
w = unknown share of the fixed-direction photo-to-photo variance ('same'^2) that lies inside places (0 = all between places = code).
Prints: original need (units.json logic), need at w = 1 (bound), and the smallest w that changes the printed value. Stored files only."""
import gzip, json, numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
S = json.load(open(RA+'experiments/X14_old_truth/size.json')); U = {u['set']: u for u in json.load(open(RA+'experiments/X14_old_truth/units.json'))}
Z = json.load(gzip.open(RA+'experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))['sets']
PX = np.array([1, 2, 4, 8, 16, 32, 64, 96.]); PRINTED = {'NYUv2': '55', 'KITTI': '5.9', 'DDAD': '5.5', 'RELLIS-3D': '8.5', 'ETH3D': '36', 'FIORD': '50'}


def cross(px, y, want):                      # size.py cross(), unchanged
    for k in range(len(px)):
        if y[k] >= want:
            return float(px[k]) if k == 0 else float(np.exp(np.interp(want, [y[k-1], y[k]], np.log([px[k-1], px[k]]))))


def fmt(x):                                  # as printed: one decimal under 10, whole pixels above
    return 'over 96' if x is None else (f'{x:.1f}' if x < 10 else f'{x:.0f}')


print('set | photos/place (Table 4) mean(1/n_p) | need, original (units.json) | printed | need at w=1 (bound) | smallest w that changes the printed value')
for t in S:
    s = t['set']
    if s not in PRINTED: continue
    _, c = np.unique(np.array(Z[s]['place']), return_counts=True); a = float(np.mean(1/c))
    ud, sm = np.array(t['turn push']['up_down']), np.array(t['turn push']['same'])
    need0 = cross(PX, ud, t['matters']); assert U[s]['needed']['turn'] == round(need0, 1) and fmt(need0) == PRINTED[s], s
    place = lambda w: np.sqrt(np.maximum(ud**2 - w*sm**2*(1-a), 0))
    nb = cross(PX, place(1.), t['matters']); W = np.linspace(0, 1, 10001); wc = next((w for w in W if fmt(cross(PX, place(w), t['matters'])) != PRINTED[s]), None)
    print(f"{s} | {a:.3f} | {need0:.2f} | {PRINTED[s]} | {fmt(nb)} ({nb:.2f}) | {'none up to 1' if wc is None else f'{wc:.3f}'}")
# RELLIS-3D share .31 (N500): count.py-style share at the bound curve is computed in scratch/T03_x14_size_units/place_bound.py (.289 with n_p ignored); with n_p = 10 the curve lies closer to the code's.

# RELLIS-3D share .31 (N500, count.py formula as replicated in scratch/T03_x14_size_units/place_bound.py), with the place-level up-down curve
import csv
X = RA+'experiments/X14_old_truth/'; K = json.load(open(X+'result/key.json'))
A = [{r['number'].strip().zfill(3): r for p in range(1, 6) for r in csv.DictReader(open(f'{X}answers/{q}{p}.csv'))} for q in 'ab']
t = next(x for x in S if x['set'] == 'RELLIS-3D'); W_ = 1024; a = 1/10
ANG = {'right': 0, 'down-right': 45, 'down': 90, 'down-left': 135, 'left': 180, 'up-left': 225, 'up': 270, 'up-right': 315}
cf = lambda d: np.sqrt(.5+np.sin(np.pi/4)/(np.pi/2)*np.cos(np.deg2rad(2*d)))
ud, sm, lr = (np.array(t['turn push'][k]) for k in ('up_down', 'same', 'left_right'))
def share(w):
    U_ = np.sqrt(np.maximum(ud**2-w*sm**2*(1-a), 0)); f = lambda x, y: (np.interp(np.log(x), np.log(PX), y)/t['matters'])**2 if x > 0 else 0; Y = []
    for k in [k for k in K if k['set'] == 'RELLIS-3D' and k['role'] == 'real']:
        p, q = A[0][k['r1']], A[1][k['r2']]
        if p['verdict'].strip() == q['verdict'].strip() == 'wrong':
            Y.append(np.mean([f(x_*cf(ANG[x['side'].strip()]-90), U_)+f(x_*cf(ANG[x['side'].strip()]), lr) for x in (p, q) for x_ in [float(x['size'].strip().rstrip('% '))/100*W_/9]]))
    return np.mean(Y), np.mean(sorted(Y)[:-1])
s0 = share(0.); s1 = share(1.); wc = next((w for w in np.linspace(0, 1, 2001) if f'{share(w)[1]:.2f}' != f'{s0[1]:.2f}'), None)
print(f'RELLIS-3D share (all; without the 19 px photo): original {s0[0]:.2f}; {s0[1]:.3f} -> printed .31 | at w=1 {s1[0]:.2f}; {s1[1]:.3f} | smallest w that changes .31: {wc} | border .25 still passed at w=1: {s1[1] >= .25}')
