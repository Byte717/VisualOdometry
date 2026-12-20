"""E0: resolve the ARKitScenes `lowres_wide.traj` pose convention on REAL GT geometry (not on any model output): among 16 hypotheses (raw pose / inverse x ARKit-OpenGL axis flip x
camera-frame rotation k*90 deg for the upright image) pick the one for which cohort GT depth maps (FARO mesh) of two frames of the same visit reproject consistently. Uses 24 train
visits chosen by stable hash; metrics are GT-vs-GT only. The chosen convention is then frozen (e0/pose_convention.json) before any label is produced."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from depthModelMax.v6 import campaign as C, data as D
from depthModelMax.v6.mv import geometry as G

S5 = C.CAMPAIGN / 'session5'
DT = torch.float64
F = np.diag([1.0, -1.0, -1.0, 1.0])


SKY_DEG = {'Up': 0.0, 'Left': -90.0, 'Right': 90.0, 'Down': 180.0}      # camera-frame rotation about z implied by rotating the image upright (derivation: pixel map in b04 rotate_upright)


def Rz_deg(deg):
    a = np.deg2rad(deg)
    T = np.eye(4); T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return T


def hyp_pose(T_raw, base, mode, sky):
    """base: 0 raw, 1 inverse, 2 raw*F (OpenGL->OpenCV axes), 3 inverse*F; mode: 0 no image-rotation compensation, 1 theory (+SKY_DEG), 2 inverse sense (-SKY_DEG)."""
    T = {0: T_raw, 1: np.linalg.inv(T_raw), 2: T_raw @ F, 3: np.linalg.inv(T_raw) @ F}[base]
    deg = {0: 0.0, 1: SKY_DEG[sky], 2: -SKY_DEG[sky]}[mode]
    return T @ Rz_deg(deg)


def load_gt(vid_id, K, stride=4):
    rgb, depth = D.load_sample(C.SCRATCH / 'data' / 'arkitscenes', vid_id)
    d = depth[stride // 2::stride, stride // 2::stride]
    Ks = (K[0] / stride, K[1] / stride, (K[2] + 0.5) / stride - 0.5, (K[3] + 0.5) / stride - 0.5)
    return torch.from_numpy(d.astype(np.float64)), Ks


def main(argc, *argv):
    views = [json.loads(l) for l in (S5 / 'e0' / 'ark_views.jsonl').read_text().splitlines()]
    coh = {}
    for v in views:
        if v['cohort']:
            coh.setdefault(v['visit'], []).append(v)
    visits = D.stable_pick([k for k, v in coh.items() if len(v) == 3], lambda x: x, int(argv[1]) if argc > 1 else 24, 'e0_pose_convention')
    data = {}
    for vis in visits:
        for v in coh[vis]:
            data[v['id']] = load_gt(v['id'], tuple(v['K']))
    res = {}
    for base in range(4):
        for k in range(3):
            inl, resid = 0, []
            tot = 0
            for vis in visits:
                vs = coh[vis]
                for a in vs:
                    for b in vs:
                        if a['id'] == b['id']:
                            continue
                        Ta, Tb = torch.from_numpy(hyp_pose(np.array(a['T_raw']), base, k, a['sky'])), torch.from_numpy(hyp_pose(np.array(b['T_raw']), base, k, b['sky']))
                        da, Ka = data[a['id']]; db, Kb = data[b['id']]
                        out = G.consistency(da, db, Ka, Kb, G.rel_pose(Ta, Tb), da > 0, db > 0, occ_tol=0.05, band=0.2)
                        cls = out['cls']
                        att = int(((cls == 5) | (cls == 4) | (cls == 3)).sum())
                        n5 = int((cls == 5).sum())
                        inl += n5; tot += att
                        if n5 > 50:
                            resid.append(float(out['log_ratio'][cls == 5].abs().median()))
            res[f'base{base}_k{k}'] = {'inlier_frac_of_attempted': inl / max(tot, 1), 'median_resid': float(np.median(resid)) if resid else None, 'n_inliers': inl}
    best = max(res, key=lambda h: (res[h]['inlier_frac_of_attempted'], -(res[h]['median_resid'] or 9)))
    base, k = int(best[4]), int(best[-1])
    # translation scale check for the winner
    scale = {}
    for lam in (0.5, 0.8, 0.9, 1.0, 1.1, 1.25, 2.0):
        resid = []
        for vis in visits:
            vs = coh[vis]
            for a in vs:
                for b in vs:
                    if a['id'] == b['id']:
                        continue
                    Ta, Tb = hyp_pose(np.array(a['T_raw']), base, k, a['sky']), hyp_pose(np.array(b['T_raw']), base, k, b['sky'])
                    T_ba = G.rel_pose(torch.from_numpy(Ta), torch.from_numpy(Tb)); T_ba[:3, 3] *= lam
                    da, Ka = data[a['id']]; db, Kb = data[b['id']]
                    out = G.consistency(da, db, Ka, Kb, T_ba, da > 0, db > 0, occ_tol=0.05, band=0.2)
                    m = out['cls'] == 5
                    if m.sum() > 50:
                        resid.append(float(out['log_ratio'][m].abs().median()))
        scale[lam] = float(np.median(resid)) if resid else None
    skyk = {}
    for vis in visits:
        skyk.setdefault(coh[vis][0]['sky'], []).append(vis)
    out = {'hypotheses': res, 'best': best, 'base': base, 'rot_mode': k, 'translation_scale_check_median_resid': scale, 'n_visits': len(visits), 'sky_counts': {s: len(v) for s, v in skyk.items()}}
    (S5 / 'e0' / 'pose_convention.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({h: (round(v['inlier_frac_of_attempted'], 3), v['median_resid']) for h, v in res.items()}, indent=0))
    print('BEST', best, scale)
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
