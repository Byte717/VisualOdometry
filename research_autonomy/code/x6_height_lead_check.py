"""Lead's check of the reviewer's find that the truck laser lies too low in the photo (after_misfit/review_numbers.md, part 2). Same hand-read pairs, mounting and poses as x6_fault_lead_check.py, own fit: one time per scene plus one number common to all photos, a lower lens or a tilt. A check, not a repair. No depth model, no new scene."""
import csv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

import x6_fault_lead_check as F


def main(argc: int, *argv: str) -> int:
    T = [r for r in csv.DictReader(open(F.D+'trucks_eyes_pairs.csv')) if r['use'] == '1']; f = lambda r, *k: np.array([float(r[x]) for x in k]); yaw = lambda q: 2*np.arctan2(q[3], q[2])

    def miss(r, dt, low, tilt):
        a, b, s = F.EGO[r['photo'][0]]; w = ((yaw(b)-yaw(a)+np.pi) % (2*np.pi)-np.pi)/s; h = yaw(a)+w*s/2; d = np.subtract(b[:2], a[:2])/s; v = np.array([d @ [np.cos(h), np.sin(h)], d @ [-np.sin(h), np.cos(h)], 0]); q, t = F.MOUNT[r['photo'][-1]]
        p = R.from_euler('z', -w*dt).apply(f(r, 'truck_x', 'truck_y', 'truck_z')-v*dt); c = R.from_euler('x', tilt).apply(R.from_quat(np.roll(q, -1)).inv().apply(p-t+[0, 0, low])); return float((np.array([640*c[0]/c[2]+408, 640*c[1]/c[2]+306])-f(r, 'photo_u', 'photo_v')) @ f(r, 'dir_u', 'dir_v'))
    updown = [abs(float(r['dir_v'])) > .7 for r in T]; print('pairs', len(T), 'of them read up and down', sum(updown), '| per photo', {p: sum(u and r['photo'] == p for u, r in zip(updown, T)) for p in sorted({r['photo'] for r in T})})
    sc = np.array(['ABC'.index(r['photo'][0]) for r in T]); err = np.array([float(r['error_px']) for r in T]); U = np.array(updown)

    def fit(use, mode, loss='soft_l1'):
        g = lambda x: np.array([miss(r, x[sc[i]]/100, x[3]/10*(mode == 'low'), np.radians(x[3])*(mode == 'tilt'))/err[i] for i, r in enumerate(T) if use[i]]); return least_squares(g, np.zeros(4), loss=loss, f_scale=2.)
    px = lambda x, mode, w: F.rms([miss(r, x[sc[i]]/100, x[3]/10*(mode == 'low'), np.radians(x[3])*(mode == 'tilt')) for i, r in enumerate(T) if w[i]]); every = np.ones(len(T), bool)
    for mode, unit, k in (('none', '', 0), ('low', 'cm lens lower', 10), ('tilt', 'deg', 1)):
        s = fit(every, mode); x = s.x; g = np.random.default_rng(5); ids = np.array([r['group'] for r in T]); B = []
        for _ in range(60 if k else 0):
            c = {q: n for q, n in zip(*np.unique(g.choice(np.unique(ids), len(np.unique(ids))), return_counts=True))}; w = np.sqrt([c.get(q, 0) for q in ids]); h = lambda x: np.array([wi*miss(r, x[sc[i]]/100, x[3]/10*(mode == 'low'), np.radians(x[3])*(mode == 'tilt'))/err[i] for i, (r, wi) in enumerate(zip(T, w)) if wi]); B.append(least_squares(h, x, loss='soft_l1', f_scale=2.).x[3]*k)
        print(f'{mode}: times {np.round(10*x[:3], 1).tolist()} ms, common {x[3]*k:+.2f} {unit}', f'95% by redrawing things [{np.percentile(B, 2.5):.2f}, {np.percentile(B, 97.5):.2f}]' if B else '', f'| miss all {px(x, mode, every):.2f} px, up-down pairs {px(x, mode, U):.2f}, side pairs {px(x, mode, ~U):.2f}')
    for q, n in enumerate(('0044384a', '30b0fa9f', '23160c4b')):
        for c in 'LR':
            w = every & (sc == q) & np.array([r['photo'][-1] == c for r in T]); x = fit(w, 'low').x; m = np.median([miss(r, x[q]/100, 0, 0)*np.sign(float(r['dir_v'])) for i, r in enumerate(T) if w[i] and U[i]]) if (w & U).any() else np.nan; print(f'  {n} {c}: up-down pairs {int((w & U).sum())}, lens lower by {10*x[3]:+.1f} cm; laser below (+) the photo by {m:+.1f} px in the middle')
    H = 2.10; print('road seen from', H, 'm: lens 4.4 cm lower means the filed depth of road is too far by', round(float(np.log(H/(H-.044))), 4), 'in ln'); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
