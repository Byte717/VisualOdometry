"""X28: made-up tabletops through step1b_contact (needs OpenCV and SciPy; runs on iLab). No photo or truth of any data set is read.
A table seen from above at 45 degrees, coloured boxes standing on it, face shading and contact shadows. The photo shows the true geometry; the truth is rendered
with the table raised by h0. Cases from the two reviews: close range (reach), faint objects with dark shadows, a white-balance difference, a truth shifted by 2 rows.
usage: python test_step1b.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step1b_contact as T  # noqa: E402

H, W = 416, 928; K = np.array([[661.4, 0, 464.], [0, 659.1, 208.], [0, 0, 1]])
U = np.array([0, -np.cos(np.radians(45)), -np.sin(np.radians(45))])                                     # table normal, towards the camera
E1 = np.array([1., 0, 0]); E2 = np.cross(U, E1); E2 /= np.linalg.norm(E2)
BOXES = [((-.10, .00), (.03, .03), .08, (200, 40, 40)), ((.08, .03), (.025, .04), .06, (40, 60, 200)), ((-.02, -.08), (.035, .02), .10, (40, 170, 60))]


def render(h_table, with_objects, rng, dp=.6, faint=False, shadow=.6, wb=1., scale=1.):
    P0 = np.array([0, 0, dp*np.sqrt(2)]); R = T.rays(K, H, W); p0 = P0+h_table*U; t_tab = (U @ p0)/(R @ U); t_tab = np.where(t_tab > 0, t_tab, np.inf)
    t_wall = np.full((H, W), 2.0); depth = np.minimum(t_tab, t_wall); col = np.where((t_tab < t_wall)[..., None], np.array([150., 140., 120.]), np.array([90., 90., 95.]))
    y, x = np.mgrid[:H, :W]; col = col*(1+.03*np.sin(x/7.)*np.cos(y/5.))[..., None]
    if with_objects:
        B = np.stack([E1, E2, U], 1)
        for (a, b), (s1, s2), hh, c in BOXES:
            a, b, s1, s2, hh = a*scale, b*scale, s1*scale, s2*scale, hh*scale
            c = np.array(c, float) if not faint else np.array([150., 140., 120.])*np.array([1.06, .97, .97])     # faint: barely coloured against the table
            base = P0+a*E1+b*E2; o = B.T @ (-base); d = R @ B; lo = np.array([-s1, -s2, 0.]); hi = np.array([s1, s2, hh])
            with np.errstate(divide='ignore', invalid='ignore'):
                t1, t2 = (lo-o)/d, (hi-o)/d; tn = np.nanmax(np.minimum(t1, t2), -1); tf = np.nanmin(np.maximum(t1, t2), -1)
            hit = (tn <= tf) & (tn > 0); face = np.argmax(np.minimum(t1, t2), -1); shade = np.array([.85, 1.0, 1.15])[face]
            nearer = hit & (tn < depth); depth = np.where(nearer, tn, depth); col = np.where(nearer[..., None], c*shade[..., None], col)
            Xb = R*t_tab[..., None]; q = (Xb-base) @ B; dist = np.hypot(np.maximum(np.abs(q[..., 0])-s1, 0), np.maximum(np.abs(q[..., 1])-s2, 0))
            sh = (~nearer) & (t_tab < t_wall) & (dist < .015*scale); col = np.where(sh[..., None], col*shadow, col)
    col = col*np.array([wb, 1., 1/wb]); rgb = np.clip(col+rng.normal(0, 2, col.shape), 0, 255).astype(np.uint8); return rgb, depth


def truth(h0, rng, shift_rows=0, **kw):
    """The truth with the table raised by h0: the boxes stand on the TRUE table, so h0 of each box is buried. shift_rows moves the truth down in the image (misregistration)."""
    _, dn = render(h0, False, rng, **kw); _, dbox = render(0, True, rng, **kw); _, dtab0 = render(0, False, rng, **kw)
    dw = np.where(dbox < dtab0-1e-9, np.minimum(dbox, dn), dn); dw, dn = np.where(np.isfinite(dw), dw, 0), np.where(np.isfinite(dn), dn, 0)
    if shift_rows: dw, dn = np.roll(dw, shift_rows, 0), np.roll(dn, shift_rows, 0)
    return dw, dn


def case(lab, h0, plants=(1., 4.), tol=.3, shift_rows=0, wb_n=1., **kw):
    rng = np.random.default_rng(0); rgbA, _ = render(0, True, rng, **kw); rgbN, _ = render(0, False, rng, **{k: v for k, v in kw.items() if k != 'wb'}, wb=wb_n)
    dA, dN = truth(h0, rng, shift_rows, **{k: v for k, v in kw.items() if k not in ('shadow', 'wb', 'faint')}); m = T.measure(rgbA, dA, rgbN, dN, K)
    print(f'{lab}: truth raised {100*h0:.1f} cm: objects {len(m.get("objects", []))}, measured {m.get("h_cm", float("nan")):+.2f} cm', m.get('why', ''), m.get('skipped', ''))
    if tol is not None: assert 'h_cm' in m and abs(m['h_cm']-100*h0) <= tol, m
    rec = []
    if 'h_cm' in m:
        n, dp, _, tab = T.table_plane(dN, K)
        for hc in plants:
            dw2, dn2 = T.raise_plane(dA, dN, K, n, dp, tab, hc/100); m2 = T.measure(rgbA, dw2, rgbN, dn2, K); rec.append(m2.get('h_cm', np.nan)-m['h_cm'])
        print(f'   plants {plants}: recovered ' + ', '.join(f'{v:+.2f}' for v in rec))
    return m, rec


def main(argc: int, *argv: str) -> int:
    for h0 in (0., .01, .03):
        m, rec = case('base', h0); assert all(abs(r-p) <= .3*p for r, p in zip(rec, (1., 4.)))
    m, rec = case('close range, d 0.30 m, boxes 5-8 cm tall', .013, dp=.30, scale=.8); assert all(abs(r-p) <= .3*p for r, p in zip(rec, (1., 4.)))
    case('far, d 0.90 m', .02, dp=.9)
    case('dark contact shadow x .2', 0., shadow=.2)
    m, _ = case('faint objects with dark shadows', 0., faint=True, shadow=.2, tol=None); assert 'h_cm' not in m or abs(m['h_cm']) <= .3, m
    case('white balance 4% different between the twins', 0., wb=1.04)
    case('truth shifted down by 2 rows (corrected by the top edge)', 0., shift_rows=2)
    dw0, dn0 = None, None
    rng = np.random.default_rng(0); dA, dN = truth(0., rng); n, dp, _, tab = T.table_plane(dN, K); dw0, dn0 = T.raise_plane(dA, dN, K, n, dp, tab, 0.)
    assert np.allclose(dw0[tab], dA[tab], atol=2e-3) and np.allclose(dn0[tab], dN[tab], atol=2e-3)
    # summary and controls on made-up rows
    obj = lambda h, k: dict(h=h, hl=h, hr=h, h_above_cy=h, h_below_cy=h, hue=float(k % 2), n=20, beyond=False, o_top=0., n_top=10)
    s = [dict(a=f'scene{sc}_traj{1+k % 2}_1/{(k//2)*10:06d}', h_cm=.1, dln=.002, plane_dist=.6, table_D=.003, objects=[obj(.1, i) for i in range(4)], truth_gap=.0005) for sc in (2, 3, 5, 8, 9, 10) for k in range(60)]
    out, mk, _ = T.summary(s, ['scene5', 'scene10']); print('\n'.join(out)); assert mk == 'AGREES', mk
    for r in s:
        if r['a'].startswith(('scene5', 'scene10')): r['dln'] = .06; r['objects'] = [obj(2.5, i) for i in range(4)]
    out, mk, _ = T.summary(s, ['scene5', 'scene10']); assert mk == 'RAISED', mk
    P = [dict(a=f'scene{sc}_traj1_1/000000', h=hc, got=hc+.1+.05, base=.1) for sc in (5, 10, 2) for hc in (1., 4.) for _ in range(40)]
    out, ok = T.controls(P, ['scene5', 'scene10']); print('\n'.join(out)); assert ok
    P2 = [dict(p, got=None) if p['h'] == 4. and p['a'].startswith('scene5') else p for p in P]; out, ok = T.controls(P2, ['scene5', 'scene10']); assert not ok
    print('ALL TESTS PASS'); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
