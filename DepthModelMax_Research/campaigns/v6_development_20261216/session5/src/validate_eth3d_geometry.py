"""S5 Phase 1 real-GT validation on ETH3D: reproject laser-scan GT depth between calibrated DSLR views and compare with the GT depth of the other view.
Tests (all on real data): (1) depth convention planar-z vs ray-length, (2) residual statistics at co-visible pixels, (3) sensitivity to perturbed translation scale / rotation / focal
(a wrong transformation must be visible), (4) correct handling of the unit (metres): the scene extent is plausible.
Usage: validate_eth3d_geometry.py scene [scene ...]"""
import json
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
import torch
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from depthModelMax.v6.mv import eth3d as E, geometry as G
from depthModelMax.v6 import campaign as C

ROOT = C.CAMPAIGN / 'session5' / 'data' / 'eth3d'
DT = torch.float64


def pair_stats(va, vb, perturb=None, occ_tol=0.03, band=0.15):
    da, db = torch.from_numpy(va['depth']).to(DT), torch.from_numpy(vb['depth']).to(DT)
    T_wc_a, T_wc_b = torch.from_numpy(va['T_wc']), torch.from_numpy(vb['T_wc'])
    T_ba = G.rel_pose(T_wc_a, T_wc_b)
    Ka, Kb = va['K'], vb['K']
    if perturb:
        T_ba = T_ba.clone()
        if 'scale_t' in perturb:
            T_ba[:3, 3] *= perturb['scale_t']
        if 'rot_deg' in perturb:
            a = np.deg2rad(perturb['rot_deg']); Rz = torch.tensor([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], dtype=DT)
            T_ba[:3, :3] = Rz @ T_ba[:3, :3]
        if 'scale_f' in perturb:
            Kb = (Kb[0] * perturb['scale_f'], Kb[1] * perturb['scale_f'], Kb[2], Kb[3])
    out = G.consistency(da, db, Ka, Kb, T_ba, da > 0, db > 0, occ_tol=occ_tol, band=band)
    cls = out['cls']
    inl = cls == 5
    # co-visible = inlier or (occluded/front with the GT of b present): use inliers+front for 'attempted' count
    n_att = int(((cls == 5) | (cls == 4)).sum())
    lr = out['log_ratio'][inl]
    return {'n_valid_a': int((da > 0).sum()), 'n_inlier': int(inl.sum()), 'n_front': int((cls == 4).sum()), 'n_occluded': int((cls == 3).sum()),
            'inlier_frac_of_attempted': float(inl.sum() / max(n_att, 1)), 'median_abs_logratio': float(lr.abs().median()) if inl.any() else None,
            'p90_abs_logratio': float(lr.abs().quantile(0.9)) if inl.any() else None, 'frac_within_2pct': float((lr.abs() < 0.02).float().mean()) if inl.any() else None,
            'median_logratio': float(lr.median()) if inl.any() else None}


def main(argc, *argv):
    res = {}
    from depthModelMax.v6 import data as D
    for scene in argv[1:argc]:
        if D.bucket('eth3d', scene) not in ('train', 'dev'):
            raise PermissionError(f'{scene}: locked partition')
        S = E.Scene(ROOT, scene)
        names = S.names
        views = {}
        for conv in ('z', 'ray'):
            views[conv] = {n: S.view(n, out_w=776, depth_convention=conv, ss=4, min_frac=0.1) for n in names}
        # neighbour pairs: nearest by camera-centre distance (4 nearest per view)
        cen = {n: S.imgs[n]['T_wc'][:3, 3] for n in names}
        pairs = []
        for a in names:
            dist = sorted((np.linalg.norm(cen[a] - cen[b]), b) for b in names if b != a)
            pairs += [(a, b, d) for d, b in dist[:3]]
        rows = {'z': [], 'ray': []}
        pert = {'z': {k: [] for k in ('scale_t_1.05', 'rot_0.5deg', 'rot_2deg', 'focal_1.01')}}
        for a, b, d in pairs:
            for conv in ('z', 'ray'):
                r = pair_stats(views[conv][a], views[conv][b]); r.update({'a': a, 'b': b, 'baseline_m': float(d)}); rows[conv].append(r)
            for k, p in (('scale_t_1.05', {'scale_t': 1.05}), ('rot_0.5deg', {'rot_deg': 0.5}), ('rot_2deg', {'rot_deg': 2.0}), ('focal_1.01', {'scale_f': 1.01})):
                pert['z'][k].append(pair_stats(views['z'][a], views['z'][b], p))
        def agg(rs, key):
            v = [r[key] for r in rs if r[key] is not None and r['n_inlier'] > 200]
            return float(np.median(v)) if v else None
        summ = {conv: {'pairs': len(rows[conv]), 'pairs_with_>200_inliers': sum(r['n_inlier'] > 200 for r in rows[conv]), 'median_of_median_abs_logratio': agg(rows[conv], 'median_abs_logratio'),
                       'median_frac_within_2pct': agg(rows[conv], 'frac_within_2pct'), 'median_inlier_frac_of_attempted': agg(rows[conv], 'inlier_frac_of_attempted')} for conv in rows}
        summ['perturbation_z'] = {k: {'median_of_median_abs_logratio': agg(v, 'median_abs_logratio'), 'median_inlier_frac_of_attempted': agg(v, 'inlier_frac_of_attempted')} for k, v in pert['z'].items()}
        allz = [np.linalg.norm(cen[a] - cen[b]) for a in names for b in names if a < b]
        summ['camera_baseline_m'] = {'min': float(min(allz)), 'median': float(np.median(allz)), 'max': float(max(allz))}
        zs = np.concatenate([v['depth'][v['depth'] > 0] for v in views['z'].values()])
        summ['depth_m'] = {'p1': float(np.percentile(zs, 1)), 'p50': float(np.percentile(zs, 50)), 'p99': float(np.percentile(zs, 99))}
        res[scene] = {'summary': summ, 'pairs_z': rows['z']}
        print(scene, json.dumps(summ, indent=1), flush=True)
    out = C.CAMPAIGN / 'session5' / 'tables' / ('eth3d_geometry_validation_' + '_'.join(argv[1:argc]) + '.json')
    out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
