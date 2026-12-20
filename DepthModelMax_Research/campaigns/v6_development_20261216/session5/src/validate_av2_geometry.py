"""S5 Phase 1 real-data validation on Argoverse 2 (no depth model involved): can the metric pose chain city_SE3_ego(t) . ego_SE3_cam reproject LiDAR-depth pixels of an
anchor view into its temporal partner so that image content agrees? Photometric agreement (median |I_A - I_B|, 3x3-smoothed grey, static pixels, LiDAR points of A) must be best at the
TRUE metric pose and degrade when the pose is perturbed (translation scale, rotation, pose time shift). Reports the fraction of pairs where the true pose beats each perturbation.
This is independent of the depth-label pipeline (it uses the images of B)."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import cv2
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from depthModelMax.v6 import campaign as C, data as D
from depthModelMax.v6.mv import av2, geometry as G

S5 = C.CAMPAIGN / 'session5'
DT = torch.float64


def gray(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    return cv2.blur(g, (3, 3))


def load_pairs(limit=None):
    pairs = [json.loads(l) for l in (S5 / 'manifests' / 'av2_pairs.jsonl').read_text().splitlines()]
    pairs = [p for p in pairs if p['partner']]
    recs = {json.loads(l)['id']: json.loads(l) for l in (C.CAMPAIGN / 'manifests' / 'av2_samples.jsonl').read_text().splitlines()}
    return pairs[:limit], recs


def photometric(A, B, T_ba, K, mask_a=None, mask_b=None):
    da = torch.from_numpy(A['depth']).to(DT)
    valid = da > 0
    if mask_a is not None:
        valid &= ~torch.from_numpy(mask_a)
    r = G.reproject(da, K, K, T_ba, da.shape, valid)
    m = r['valid']
    if m.sum() < 200:
        return None
    ub, vb = r['u_b'][m], r['v_b'][m]
    gb = torch.from_numpy(B['gray']).to(DT)
    val, ok = G.bilinear_sample(gb, ub, vb)
    if mask_b is not None:
        mb, _ = G.bilinear_sample(torch.from_numpy(mask_b.astype(np.float64)), ub, vb)
        ok &= mb < 0.01
    ga = torch.from_numpy(A['gray']).to(DT)
    ia = ga[m]
    d = (ia - val).abs()[ok]
    return float(d.median()) if ok.sum() > 150 else None


def main(argc, *argv):
    limit = int(argv[1]) if argc > 1 else None
    pairs, recs = load_pairs(limit)
    logs = {}
    rng = np.random.default_rng(0)
    res = {k: [] for k in ('true', 'scale_t_0.8', 'scale_t_0.9', 'scale_t_1.1', 'scale_t_1.25', 'rot_1deg', 'rot_3deg', 'timeshift_+100ms', 'timeshift_-100ms', 'zero_translation', 'other_pair_pose')}
    rows = []
    for i, p in enumerate(pairs):
        ra = recs[p['anchor']]
        lg = logs.setdefault(p['log'], av2.Log(S5 / 'data' / 'av2_meta', p['log']))
        cam = p['camera']
        A_rgb, A_depth = D.load_sample(D.sample_dir(ra), ra['id'])
        B_rgb = cv2.imread(str(S5 / 'data' / 'av2_pairs' / f"{p['partner']}.jpg"))[:, :, ::-1].copy()
        if B_rgb.shape != A_rgb.shape:
            continue
        K = tuple(ra['K'])
        Kn, hwn = lg.K_native(cam)
        A = {'depth': A_depth.astype(np.float64), 'gray': gray(A_rgb)}
        B = {'gray': gray(B_rgb)}
        moving = lg.moving_tracks()
        ma = lg.moving_cuboid_mask(cam, p['anchor_ts'], K, A_depth.shape, moving)
        mb = lg.moving_cuboid_mask(cam, p['partner_ts'], K, A_depth.shape, moving)
        Ta, Tb = torch.from_numpy(lg.T_wc(cam, p['anchor_ts'])), torch.from_numpy(lg.T_wc(cam, p['partner_ts']))
        T_ba = G.rel_pose(Ta, Tb)
        def with_T(T):
            return photometric(A, B, T, K, ma, mb)
        out = {'true': with_T(T_ba)}
        for s in (0.8, 0.9, 1.1, 1.25):
            T = T_ba.clone(); T[:3, 3] *= s; out[f'scale_t_{s}'] = with_T(T)
        T = T_ba.clone(); T[:3, 3] = 0; out['zero_translation'] = with_T(T)
        for deg in (1, 3):
            a = np.deg2rad(deg); R = torch.tensor([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=DT)
            T = T_ba.clone(); T[:3, :3] = R @ T[:3, :3]; out[f'rot_{deg}deg'] = with_T(T)
        for sgn, nm in ((1, '+'), (-1, '-')):
            Tb2 = torch.from_numpy(lg.T_wc(cam, p['partner_ts'] + sgn * 100_000_000)); out[f'timeshift_{nm}100ms'] = with_T(G.rel_pose(Ta, Tb2))
        o = pairs[int(rng.integers(len(pairs)))]
        lo = logs.setdefault(o['log'], av2.Log(S5 / 'data' / 'av2_meta', o['log']))
        T_other = G.rel_pose(torch.from_numpy(lo.T_wc(o['camera'], o['anchor_ts'])), torch.from_numpy(lo.T_wc(o['camera'], o['partner_ts'])))
        out['other_pair_pose'] = with_T(T_other)
        if out['true'] is None or any(v is None for v in out.values()):
            continue
        rows.append({'anchor': p['anchor'], 'camera': cam, 'ego_disp_m': p['ego_disp_m'], 'dt_s': p['dt_s'], **out})
        if (i + 1) % 100 == 0:
            print(i + 1, len(pairs), len(rows), flush=True)
    summ = {'n_pairs': len(rows)}
    for k in res:
        v = np.array([r[k] for r in rows])
        t = np.array([r['true'] for r in rows])
        summ[k] = {'mean_median_abs_diff': float(v.mean()), 'frac_pairs_true_better': float((t < v).mean()) if k != 'true' else None}
    # restrict to large displacement
    big = [r for r in rows if r['ego_disp_m'] >= 5]
    summ['n_pairs_disp>=5m'] = len(big)
    for k in res:
        if k == 'true':
            continue
        summ[k]['frac_pairs_true_better_disp>=5m'] = float(np.mean([r['true'] < r[k] for r in big])) if big else None
    (S5 / 'tables' / 'av2_geometry_validation.json').write_text(json.dumps({'summary': summ, 'rows': rows}, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
