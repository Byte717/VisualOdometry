"""L645.11: share of the stored NYUv2 photo left after the loader's turn and cut (reconstruction).

Raw inputs: stored size and camera of every NYUv2 photo (cohort_v1.json, K_pixels and hw; all 40 identical)
and the loader-cut frames of X22 (results/x22/records.jsonl.gz, frame 'L': fed size and true horizontal
field of view of the cut photo, identical on all 33 NYUv2 photos that have one).
Geometry: the loader turns the camera so that its axis lies on the ray through the middle of the stored
photo (minimal rotation), then cuts a centred rectangle with square pixels. The cut is mapped back into the
stored photo (a rotation is a homography, so its corners suffice), clipped to the stored frame.
"""
import gzip
import json
import math
import os

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
OUT = os.path.dirname(os.path.abspath(__file__))


def rot_to(v):
    """Minimal rotation R with R @ v/|v| = z."""
    v = v / np.linalg.norm(v)
    zax = np.array([0.0, 0.0, 1.0])
    ax = np.cross(v, zax)
    s = np.linalg.norm(ax)
    c = float(v @ zax)
    if s < 1e-15:
        return np.eye(3)
    ax /= s
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    ang = math.atan2(s, c)
    return np.eye(3) + math.sin(ang) * Kx + (1 - math.cos(ang)) * Kx @ Kx


def clip(poly, W, H):
    def clip_edge(P, inside, inter):
        out = []
        for i in range(len(P)):
            a, b = P[i - 1], P[i]
            ia, ib = inside(a), inside(b)
            if ib:
                if not ia:
                    out.append(inter(a, b))
                out.append(b)
            elif ia:
                out.append(inter(a, b))
        return out

    def lerp_x(x0):
        return lambda a, b: a + (b - a) * ((x0 - a[0]) / (b[0] - a[0]))

    def lerp_y(y0):
        return lambda a, b: a + (b - a) * ((y0 - a[1]) / (b[1] - a[1]))

    P = [np.array(p, float) for p in poly]
    P = clip_edge(P, lambda p: p[0] >= 0, lerp_x(0.0))
    P = clip_edge(P, lambda p: p[0] <= W, lerp_x(W))
    P = clip_edge(P, lambda p: p[1] >= 0, lerp_y(0.0))
    P = clip_edge(P, lambda p: p[1] <= H, lerp_y(H))
    return P


def area(P):
    x = np.array([p[0] for p in P])
    y = np.array([p[1] for p in P])
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def main(argc: int, *argv: str) -> int:
    coh = json.load(open(f'{ROOT}/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'))
    ents = coh['domains']['nyu']['entries']
    Ks = {tuple(e['K_pixels']) for e in ents}
    hws = {tuple(e['hw']) for e in ents}
    assert len(Ks) == 1 and len(hws) == 1
    fx, fy, cx, cy = list(Ks)[0]
    H, W = list(hws)[0]
    cut = set()
    for l in gzip.open(f'{ROOT}/research_autonomy/results/x22/records.jsonl.gz', 'rt'):
        r = json.loads(l)
        if r['set'] == 'NYUv2' and r['frame'] == 'L':
            cut.add((tuple(r['fed']), round(r['fov_true'], 6)))
    assert len(cut) == 1, cut
    (Hc, Wc), fov = list(cut)[0]
    Kinv = np.linalg.inv(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    res = {}
    for conv, mid in [('centre_W/2', (W / 2, H / 2)), ('centre_(W-1)/2', ((W - 1) / 2, (H - 1) / 2))]:
        ray = Kinv @ np.array([mid[0], mid[1], 1.0])
        turn = math.degrees(math.acos(ray[2] / np.linalg.norm(ray)))
        R = rot_to(ray)
        tx = math.tan(math.radians(fov) / 2)
        ty = tx * Hc / Wc
        corners = [(-tx, -ty), (tx, -ty), (tx, ty), (-tx, ty)]
        poly = []
        for u, v in corners:
            d = R.T @ np.array([u, v, 1.0])
            p = K @ (d / d[2])
            poly.append(p[:2])
        a_unclipped = area(poly)
        a = area(clip(poly, W, H))
        # solid-angle share on a fine grid of the stored photo
        n = 4
        xs = (np.arange(W * n) + 0.5) / n
        ys = (np.arange(H * n) + 0.5) / n
        X, Y = np.meshgrid(xs, ys)
        rays = np.stack([(X - cx) / fx, (Y - cy) / fy, np.ones_like(X)], -1)
        w = 1.0 / np.linalg.norm(rays, axis=-1) ** 3  # solid angle per unit image area
        rn = rays @ R.T
        un = rn[..., 0] / rn[..., 2]
        vn = rn[..., 1] / rn[..., 2]
        inside = (np.abs(un) <= tx) & (np.abs(vn) <= ty)
        res[conv] = {'turn_deg': turn, 'share_pixels_pct': 100 * a / (W * H),
                     'cut_inside_frame_pct_of_cut': 100 * a / a_unclipped,
                     'share_solid_angle_pct': float(100 * (w * inside).sum() / w.sum())}
    res['inputs'] = {'stored_hw': [H, W], 'K': [fx, fy, cx, cy], 'cut_fed_hw': [Hc, Wc], 'cut_fov_h_deg': fov}
    json.dump(res, open(f'{OUT}/nyu_cut_share.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
