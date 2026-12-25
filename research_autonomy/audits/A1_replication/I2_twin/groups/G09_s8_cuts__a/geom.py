"""Turn and cut of the MoGe benchmark loader, recomputed from the paper's description (S8):
the ray through the middle of the stored photo becomes the optical axis (turn), then the largest
centred rectangle of the set's shape inside the turned field is kept (cut).

Inputs (raw, fetched read-only from iLab into ./ilab/):
  moge_eval_meta.tsv : normalized intrinsics of every stored photo of the seven benchmarks
  g1_K.jsonl          : loader outputs (cut photos) of ZEDD / RELLIS-3D / FIORD (K, size)
  panel_K.jsonl       : stored photos of ZEDD / RELLIS-3D / FIORD (K, size)
  mb_shapes.jsonl     : loader outputs of the seven benchmarks at our older run size (K, size)
Published file list: results/dimed_errors/errors_44runs.npz (ds, fn) selects the photos of Table 4.
"""
import json
import os
import numpy as np

BUNDLE = os.environ['TWIN_BUNDLE']
OUT = os.environ['TWIN_OUT']
NPZ = os.environ['TWIN_ROOT'] + '/research_autonomy/results/dimed_errors/errors_44runs.npz'

# set shapes (width, height) of the loader. Seven benchmarks: the cut sizes seen in the X22
# 'L' records (published feeding); DIODE: stored shape (loader changes nothing). Later sets:
# the loader outputs stored in data/g1.
SHAPE = {'NYUv2': (640, 480), 'KITTI': (750, 375), 'ETH3D': (2048, 1365), 'iBims-1': (640, 480),
         'DDAD': (1400, 700), 'DIODE': (1024, 768), 'HAMMER': (1664, 832),
         'ZEDD': (1024, 683), 'RELLIS-3D': (1024, 640), 'FIORD': (1024, 768)}


def rot_to_z(d):
    d = d / np.linalg.norm(d)
    z = np.array([0., 0., 1.])
    v = np.cross(d, z)
    s = np.linalg.norm(v)
    c = float(d @ z)
    if s < 1e-15:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def F(x, y):
    return np.arctan(x * y / np.sqrt(1 + x * x + y * y))


def solid_angle_rect(x1, x2, y1, y2):
    """solid angle of the pyramid over [x1,x2]x[y1,y2] on the plane z=1"""
    return F(x2, y2) - F(x1, y2) - F(x2, y1) + F(x1, y1)


def ray_hit(dirv, poly):
    """smallest t>0 with t*dirv on the boundary of the convex polygon poly (contains origin)"""
    best = np.inf
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        e = b - a
        M = np.array([[dirv[0], -e[0]], [dirv[1], -e[1]]])
        if abs(np.linalg.det(M)) < 1e-15:
            continue
        t, u = np.linalg.solve(M, a)
        if t > 0 and -1e-12 <= u <= 1 + 1e-12:
            best = min(best, t)
    return best


def loader_geometry(Kn, aspect):
    """Kn: intrinsics normalized by stored width/height. aspect = width/height of the set shape.
    Returns dict: turn (deg), half sizes of the cut in turned tangent units, shares."""
    Ki = np.linalg.inv(Kn)
    d = Ki @ np.array([0.5, 0.5, 1.0])
    turn = np.degrees(np.arccos(d[2] / np.linalg.norm(d)))
    R = rot_to_z(d)
    corners = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    rays = (R @ (Ki @ corners.T)).T
    quad = rays[:, :2] / rays[:, 2:3]
    s = min(ray_hit(np.array([sx * aspect, sy]), quad) for sx in (-1, 1) for sy in (-1, 1))
    hx, hy = aspect * s, s
    rect = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    # (a) area share in the turned tangent plane
    share_turned = (4 * hx * hy) / poly_area(quad)
    # (b) share of the stored photo's pixels (area of the cut traced back into the stored image)
    back = (Kn @ R.T @ np.c_[rect, np.ones(4)].T).T
    back = back[:, :2] / back[:, 2:3]
    share_pixels = poly_area(back)  # stored image is the unit square
    # (c) solid-angle share
    x1 = (0 - Kn[0, 2]) / Kn[0, 0]; x2 = (1 - Kn[0, 2]) / Kn[0, 0]
    y1 = (0 - Kn[1, 2]) / Kn[1, 1]; y2 = (1 - Kn[1, 2]) / Kn[1, 1]
    om_stored = solid_angle_rect(x1, x2, y1, y2)
    om_cut = solid_angle_rect(-hx, hx, -hy, hy)
    share_solid = om_cut / om_stored
    # (d) width share in tangent units (stored width in its own plane)
    share_width = (2 * hx) / (1 / Kn[0, 0])
    # (e) cut area in the turned tangent plane over the stored photo's area in its own tangent plane
    share_ownplane = (4 * hx * hy) * Kn[0, 0] * Kn[1, 1]
    # alternative pixel convention (pixel centres): turn if the ray through the middle is taken at
    # the stored K shifted by half a pixel; only used for the later sets (K given in pixels)
    return dict(turn=turn, hx=hx, hy=hy, share_pixels=share_pixels, share_turned=share_turned,
                share_solid=share_solid, share_width=share_width, share_ownplane=share_ownplane)


def main(argc: int, *argv: str) -> int:
    z = np.load(NPZ, allow_pickle=False)
    ds, fn = z['ds'], z['fn']
    meta = {}
    for line in open(BUNDLE + '/ilab/moge_eval_meta.tsv'):
        p, js = line.rstrip('\n').split('\t')
        parts = p.split('/')
        meta[(parts[1], '/'.join(parts[2:-1]))] = np.array(json.loads(js)['intrinsics'], float)
    rows = []
    for s, f in zip(ds, fn):
        Kn = meta[(str(s), str(f))]
        W, H = SHAPE[str(s)]
        g = loader_geometry(Kn, W / H)
        g.update(set=str(s), id=str(f))
        rows.append(g)
    # later sets: stored K in pixels, normalized by dividing by width and height
    used = {(r['family'], r['id']) for r in map(json.loads, open(BUNDLE + '/ilab/g1_K.jsonl'))}
    g1 = {(r['family'], r['id']): r for r in map(json.loads, open(BUNDLE + '/ilab/g1_K.jsonl'))}
    for r in map(json.loads, open(BUNDLE + '/ilab/panel_K.jsonl')):
        fam = r['family'] if r['family'] in SHAPE else 'FIORD'
        if (fam, r['id']) not in used:
            continue
        h, w = r['hw']
        K = np.array(r['K'], float)
        Kn = K.copy(); Kn[0] /= w; Kn[1] /= h
        W, H = SHAPE[fam]
        g = loader_geometry(Kn, W / H)
        Kc = K.copy(); Kc[0, 2] += 0.5; Kc[1, 2] += 0.5; Kc[0] /= w; Kc[1] /= h
        g['turn_pixel_centre_convention'] = loader_geometry(Kc, W / H)['turn']
        # check against the stored loader output: its tangent width W_out / f_out
        o = g1[(fam, r['id'])]
        Ko = np.array(o['K']); ho, wo = o['hw']
        g['check_width_out'] = wo / Ko[0, 0]
        g.update(set=fam, id=r['id'])
        rows.append(g)
    # check the seven benchmarks against the stored older-run loader outputs (data/mb)
    mb = {}
    for r in map(json.loads, open(BUNDLE + '/ilab/mb_shapes.jsonl')):
        Ko = np.array(r['K.npy_val']); ho, wo = r['rgb.npy'][:2]
        mb[(r['set'], r['id'])] = (wo / Ko[0, 0], ho / Ko[1, 1])
    for g in rows:
        if (g['set'], g['id']) in mb:
            g['check_width_out'], g['check_height_out'] = mb[(g['set'], g['id'])]
    with open(OUT + '/geom_per_photo.jsonl', 'w') as fo:
        for g in rows:
            fo.write(json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                 for k, v in g.items()}) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
