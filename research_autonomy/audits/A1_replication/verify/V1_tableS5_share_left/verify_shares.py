"""Adversarial verification V1_tableS5_share_left (audit A1): Table S5 'What is left, %' for iBims-1 and DDAD.

Independent of code/x16/cutouts.py and of diagnose/G09_s8_cuts/check_shares.py:
- the loader's turn and cut are rebuilt from moge/test/dataloader.py::_process_instance lines 151-181, calling the
  vendored utils3d_moge functions the loader itself calls (float32, as the loader loads meta.json);
- the share of the stored photo kept is computed EXACTLY as the area of the pre-image, in the stored photo's normalised
  uv square, of the target view [0,1]^2, using the loader's own warp matrix (line 198: intrinsics @ inv(R) @ inv(tgt_K));
- a Monte-Carlo check (uniform random stored pixels pushed forward) is added;
- solid-angle shares are exact (Van Oosterom-Strackee on the corner rays), not grid sums;
- the source's mixed-plane ratio w*h/(H*V) is recomputed from the same loader quantities to show the data reproduce 0.90/0.81.
Raw data: the meta.json intrinsics copied from iLab by the replicator (recompute/G09_s8_cuts__a/ilab/moge_eval_meta.tsv),
cross-checked against the per-set 'most common camera' that the source printed in cutouts.out.txt.
usage: python verify_shares.py      (CPU, read-only except verify_shares.json next to itself)"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RA = os.path.abspath(f'{HERE}/../../../..')
sys.path.insert(0, os.path.abspath(f'{RA}/../research_reset/third_party/utils3d_moge_pinned'))
import utils3d_moge as utils3d  # noqa: E402

TSV = f'{RA}/audits/A1_replication/recompute/G09_s8_cuts__a/ilab/moge_eval_meta.tsv'
LOCKED = ('delivery_area', 'pipes', 'terrace')
ASPECT = dict(NYUv2=640/480, KITTI=750/375, ETH3D=2048/1365, DDAD=1400/700, DIODE=1024/768, HAMMER=1664/832)
ASPECT['iBims-1'] = 640/480


def loader_geometry(intrinsics, tgt_aspect):
    """_process_instance lines 151-181, verbatim apart from variable plumbing."""
    raw_horizontal, raw_vertical = abs(1.0 / intrinsics[0, 0]), abs(1.0 / intrinsics[1, 1])
    tgt_horizontal = min(raw_horizontal, raw_vertical * tgt_aspect)
    tgt_vertical = tgt_horizontal / tgt_aspect
    cu, cv = 0.5, 0.5
    direction = utils3d.np.unproject_cv(np.array([[cu, cv]], dtype=np.float32), np.array([1.0], dtype=np.float32), intrinsics=intrinsics)[0]
    R = utils3d.np.rotation_matrix_from_vectors(direction, np.array([0, 0, 1], dtype=np.float32))
    corners = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.float32)
    corners = np.concatenate([corners, np.ones((4, 1), dtype=np.float32)], axis=1) @ (np.linalg.inv(intrinsics).T @ R.T)
    corners = corners[:, :2] / corners[:, 2:3]
    warp_horizontal, warp_vertical = abs(1.0 / intrinsics[0, 0]), abs(1.0 / intrinsics[1, 1])
    for i in range(4):
        intersection, _ = utils3d.np.ray_intersection(
            np.array([0., 0.]), np.array([[tgt_aspect, 1.0], [tgt_aspect, -1.0]]),
            corners[i - 1], corners[i] - corners[i - 1],
        )
        warp_horizontal, warp_vertical = min(warp_horizontal, 2 * np.abs(intersection[:, 0]).min()), min(warp_vertical, 2 * np.abs(intersection[:, 1]).min())
    tgt_horizontal, tgt_vertical = min(tgt_horizontal, warp_horizontal), min(tgt_vertical, warp_vertical)
    fx, fy = 1.0 / tgt_horizontal, 1.0 / tgt_vertical
    tgt_intrinsics = utils3d.np.intrinsics_from_focal_center(fx, fy, 0.5, 0.5).astype(np.float32)
    transform = intrinsics @ np.linalg.inv(R) @ np.linalg.inv(tgt_intrinsics)      # line 198: target uv -> stored uv
    turn = float(np.degrees(np.arccos(np.clip(direction[2] / np.linalg.norm(direction), -1, 1))))
    return dict(turn=turn, R=R.astype(np.float64), tgt_h=float(tgt_horizontal), tgt_v=float(tgt_vertical),
                raw_h=float(raw_horizontal), raw_v=float(raw_vertical), transform=transform.astype(np.float64), corners_turned=corners.astype(np.float64))


def shoelace(p):
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


def tri_solid(a, b, c):
    a, b, c = (x / np.linalg.norm(x) for x in (a, b, c))
    return 2 * np.arctan2(abs(np.dot(a, np.cross(b, c))), 1 + np.dot(a, b) + np.dot(b, c) + np.dot(c, a))


def quad_solid(rays):
    return tri_solid(rays[0], rays[1], rays[2]) + tri_solid(rays[0], rays[2], rays[3])


SQ = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
RNG = np.random.default_rng(20261225)
MC = RNG.random((400_000, 2))


def shares(K32, aspect):
    g = loader_geometry(K32, aspect)
    K = K32.astype(np.float64); Ki = np.linalg.inv(K)
    # (1) exact pixel share: pre-image in the stored uv square of the target view [0,1]^2 through the loader's warp
    pre = np.c_[SQ, np.ones(4)] @ g['transform'].T; pre = pre[:, :2] / pre[:, 2:]
    inside_photo = bool(np.all(pre > -1e-6) and np.all(pre < 1 + 1e-6))
    pixel = shoelace(pre)                                  # stored photo has area 1 in uv
    # (2) Monte-Carlo pixel share: stored pixels pushed forward with the loader's turn, tested against the cut
    P = np.c_[MC, np.ones(len(MC))] @ Ki.T @ g['R'].T; x, y = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
    mc = float(np.mean((np.abs(x) <= g['tgt_h'] / 2) & (np.abs(y) <= g['tgt_v'] / 2)))
    # (3) share in the turned plane: cut area / area of the turned photo, both in the turned camera's z=1 plane
    turned_plane = g['tgt_h'] * g['tgt_v'] / shoelace(g['corners_turned'])
    # (4) exact solid-angle share: rays of the cut corners (turned camera) vs rays of the photo corners (stored camera)
    cut_rays = [g['R'].T @ np.array([sx * g['tgt_h'] / 2, sy * g['tgt_v'] / 2, 1.]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    photo_rays = [Ki @ np.array([u, v, 1.]) for u, v in SQ]
    solid = quad_solid(cut_rays) / quad_solid(photo_rays)
    # (5) the source's mixed-plane ratio, from the loader's own quantities
    mixed = g['tgt_h'] * g['tgt_v'] / (g['raw_h'] * g['raw_v'])
    return dict(turn=g['turn'], pixel=pixel, pixel_mc=mc, turned_plane=turned_plane, solid=solid, mixed=mixed, pre_inside_photo=inside_photo)


def main(argc: int, *argv: str) -> int:
    Ks = defaultdict(list)
    for ln in open(TSV):
        path, js = ln.rstrip('\n').split('\t'); s = path.split('/')[1]
        if s == 'ETH3D' and any(x in path for x in LOCKED): continue
        Ks[s].append(json.dumps(json.loads(js)['intrinsics']))
    out = {}
    print('set: photos, cameras | medians over photos (%): turn deg | source mixed ratio | pixel share exact | pixel share MC | turned-plane share | solid-angle share | preimage inside photo (all)')
    for s, a in ASPECT.items():
        cnt = Counter(Ks[s]); per = {k: shares(np.array(json.loads(k), dtype=np.float32), a) for k in cnt}
        keys = list(cnt); wts = [cnt[k] for k in keys]
        med = {f: float(np.median(np.repeat([per[k][f] for k in keys], wts))) for f in ('turn', 'pixel', 'pixel_mc', 'turned_plane', 'solid', 'mixed')}
        mn = {f: float(min(per[k][f] for k in keys)) for f in ('pixel', 'mixed')}
        allin = all(per[k]['pre_inside_photo'] for k in keys)
        out[s] = dict(photos=sum(wts), cameras=len(keys), median=med, smallest=mn, preimage_inside_photo=allin)
        print(f"{s}: {sum(wts)}, {len(keys)} | {med['turn']:.2f} | {100*med['mixed']:.2f} | {100*med['pixel']:.2f} | {100*med['pixel_mc']:.2f} | {100*med['turned_plane']:.2f} | {100*med['solid']:.2f} | {allin}")
    # cross-check: the printed most common camera of the source (pixels, rounded to .1) gives the same shares
    printed = {'DDAD': (1936, 973, 1057.1, 1056.0, -2.8, 102.7), 'iBims-1': (640, 480, 559.6, 558.1, 42.4, 2.5)}
    print('cross-check from the source-printed most common camera (cutouts.out.txt), pixel-unit K rounded to .1 px:')
    out['printed_camera_check'] = {}
    for s, (W, H, fx, fy, ox, oy) in printed.items():
        K = np.array([[fx / W, 0, .5 + ox / W], [0, fy / H, .5 + oy / H], [0, 0, 1]], dtype=np.float32)
        r = shares(K, ASPECT[s]); out['printed_camera_check'][s] = {k: (float(v) if not isinstance(v, bool) else v) for k, v in r.items()}
        print(f"  {s}: turn {r['turn']:.2f} | mixed {100*r['mixed']:.2f} | pixel {100*r['pixel']:.2f} | turned-plane {100*r['turned_plane']:.2f} | solid {100*r['solid']:.2f}")
    json.dump(out, open(f'{HERE}/verify_shares.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
