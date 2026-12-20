"""S5 Phase 2: cross-view metric diagnostics of frozen foundations on calibrated pairs (AV2 temporal pairs with LiDAR GT in the anchor; ETH3D multi-view with dense scan GT).

Everything is evaluated on POINT LISTS (GT pixels of the anchor view A), in float64:
  i in Omega_A : GT pixel (u_i, v_i) of A, GT planar depth g_i (static pixels only: moving-object cuboids excluded in both views, AV2)
  D_A(i), D_B(.) predicted planar depth (frozen foundation; regime U or K) sampled bilinearly from the fed-grid prediction (support/edge checks)
  true pose T_ba, true K (never the model's)
Outputs per (foundation, regime, pair): oracle log-scales y*_A, y*_B (B: GT where it exists, else LiDAR labels transferred through the true pose), cross-view residuals rho,
scale-only / focal / local decomposition, and the label-free common-scale estimate y_hat (argmin_y median |rho(e^y D_A, e^y D_B)|).
Visibility: ETH3D = GT-GT co-visibility; AV2 = transferred-label visibility gated after removing B's own median log-scale (oracle-scale-gated; flagged in the output).
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
import s5common as S
from depthModelMax.v6.mv import geometry as G
from depthModelMax.v6 import cachedata as cd

DT = torch.float64
YGRID = np.linspace(-0.7, 0.7, 141)
AGRID = np.round(np.arange(-0.4, 0.401, 0.05), 2)


class Pred:
    """Fed-grid prediction -> bilinear sampling at GT-grid pixel-centre coordinates."""

    def __init__(self, foundation, vid, regime, gt_hw):
        z = S.load_pred(foundation, vid)
        self.failed = 'failed' in z
        if self.failed:
            return
        d = z['dU' if regime == 'U' else 'dK'].astype(np.float64)
        ok = z['oU' if regime == 'U' else 'oK']
        self.d = torch.from_numpy(d)
        self.ok = torch.from_numpy(ok.astype(bool))
        fh, fw = self.d.shape
        self.sx, self.sy = fw / gt_hw[1], fh / gt_hw[0]
        self.focal_u, self.f_true = float(z['focal_u']), float(z['f_true'])

    def sample(self, u, v, edge_tol=0.15):
        uf, vf = (u + 0.5) * self.sx - 0.5, (v + 0.5) * self.sy - 0.5
        return G.bilinear_sample(self.d, uf, vf, self.ok, edge_tol)


def points_of(depth, mask_static=None, max_n=20000, seed=0):
    ys, xs = np.nonzero(depth > 0)
    if mask_static is not None:
        keep = ~mask_static[ys, xs]
        ys, xs = ys[keep], xs[keep]
    if len(ys) > max_n:
        sel = np.random.default_rng(seed).choice(len(ys), max_n, replace=False)
        ys, xs = ys[sel], xs[sel]
    return xs.astype(np.float64), ys.astype(np.float64)


def rays(u, v, K):
    fx, fy, cx, cy = K
    return torch.stack([(u - cx) / fx, (v - cy) / fy, torch.ones_like(u)], -1)


def reproject_points(depth_i, u, v, KA, KB, T_ba, hwB):
    P = rays(u, v, KA) * depth_i[:, None]
    Pb = G.transform(P, T_ba)
    ub, vb, zb = G.project(Pb, KB)
    inside = (zb > 1e-6) & (ub >= -0.5) & (ub <= hwB[1] - 0.5) & (vb >= -0.5) & (vb <= hwB[0] - 0.5)
    return ub, vb, zb, inside


def med_log_scale(logratio):
    return float(torch.median(logratio)) if len(logratio) else float('nan')


def pair_row(foundation, regime, A, B, pa, pb, moving_masks=None, gt_gate='gt'):
    """A, B: views from s5common.load_view; pa, pb: Pred. Returns dict (or None)."""
    if pa.failed or pb.failed:
        return None
    hwA, hwB = A['hw'], B['hw']
    maskA = moving_masks[0] if moving_masks else None
    u, v = points_of(A['depth'], maskA)
    if len(u) < 300:
        return None
    u_t, v_t = torch.from_numpy(u).to(DT), torch.from_numpy(v).to(DT)
    gA = torch.from_numpy(A['depth'][v.astype(int), u.astype(int)]).to(DT)
    KA, KB = A['K'], B['K']
    T_ba = G.rel_pose(torch.from_numpy(A['T_wc']), torch.from_numpy(B['T_wc']))
    t = T_ba[:3, 3]
    # --- predicted depth of A at its GT pixels
    dA, okA = pa.sample(u_t, v_t)
    # --- GT transfer: expected depth in B of A's GT points
    ub, vb, zgt_b, ins = reproject_points(gA, u_t, v_t, KA, KB, T_ba, hwB)
    dB_gt, okB = pb.sample(ub, vb)
    base = ins & okA & okB & (dA > 0) & (dB_gt > 0)
    if B['depth'] is not None and gt_gate == 'gt':
        gB, okgb = G.bilinear_sample(torch.from_numpy(B['depth']).to(DT), ub, vb, torch.from_numpy(B['depth'] > 0), 0.05)
        cov = base & okgb & ((torch.log(zgt_b.clamp_min(1e-6)) - torch.log(gB.clamp_min(1e-6))).abs() < 0.04)
        yB_star = float(cd.oracle_log_scale(np.log(dB_gt[cov].numpy())[None].astype(np.float32), gB[cov].numpy()[None].astype(np.float32))[0]) if cov.sum() > 50 else float('nan')
        gating = 'gt_gt'
    else:
        e = torch.log(zgt_b.clamp_min(1e-6)) - torch.log(dB_gt.clamp_min(1e-6))
        yB_med = med_log_scale(e[base])
        cov = base & ((e - yB_med).abs() < 0.25)
        yB_star = med_log_scale(e[cov])
        cov = base & ((e - yB_star).abs() < 0.25)
        yB_star = med_log_scale(e[cov])
        gating = 'transfer_scale_gated'
    if cov.sum() < 150:
        return None
    # --- oracle scale of A on its GT pixels (all valid), AbsRel-optimal as in the cohort cache
    allA = okA & (dA > 0)
    yA_star = float(cd.oracle_log_scale(np.log(dA[allA].numpy())[None].astype(np.float32), gA[allA].numpy()[None].astype(np.float32))[0])
    absrel_raw = float(((dA[allA] - gA[allA]).abs() / gA[allA]).mean())
    absrel_oracle = float(((dA[allA] * np.exp(yA_star) - gA[allA]).abs() / gA[allA]).mean())

    def rho_of(sA, sB):
        """cross-view log residual at the covisible set for predicted depths scaled by (e^sA, e^sB) (A's point cloud re-projected with the TRUE pose)."""
        ub2, vb2, zb2, ins2 = reproject_points(dA[cov] * np.exp(sA), u_t[cov], v_t[cov], KA, KB, T_ba, hwB)
        d2, ok2 = pb.sample(ub2, vb2)
        m = ins2 & ok2 & (d2 > 0)
        return torch.log(zb2[m].clamp_min(1e-6)) - torch.log(d2[m] * np.exp(sB)), m

    def robust(r):
        return float(r.abs().median()) if len(r) else float('nan')

    r_raw, m0 = rho_of(0.0, 0.0)
    r_scale, _ = rho_of(yA_star, yB_star)                           # per-view oracle scales removed -> local geometry (+focal, in U)
    # label-free common scale: argmin_y median|rho(y, y)|
    cost = []
    for y in YGRID:
        r, m = rho_of(y, y)
        cost.append(robust(r) if m.sum() > 100 else np.inf)
    cost = np.array(cost)
    j = int(np.argmin(cost))
    y_hat = float(YGRID[j]) if np.isfinite(cost[j]) else float('nan')
    # second (post-hoc, declared exploratory) estimator: scale of A only, with B's scale as a free global factor.
    # rho(sA, sB) = rho(sA, 0) - sB, so for each sA the best sB is median rho(sA, 0): cost2(sA) = median |rho(sA,0) - median rho(sA,0)|.
    Y2 = np.linspace(-0.8, 0.8, 81)
    cost2, offs2 = [], []
    for y in Y2:
        r, m = rho_of(y, 0.0)
        if m.sum() > 100:
            med = r.median(); cost2.append(float((r - med).abs().median())); offs2.append(float(med))
        else:
            cost2.append(np.inf); offs2.append(np.nan)
    cost2, offs2 = np.array(cost2), np.array(offs2)
    j2 = int(np.argmin(cost2))
    y_hat2A = float(Y2[j2]) if np.isfinite(cost2[j2]) else float('nan')
    y_hat2B = float(offs2[j2]) if np.isfinite(cost2[j2]) else float('nan')
    j_star = int(np.argmin(np.abs(Y2 - yA_star)))
    basin = float((cost2 <= cost2[j2] * 1.05).sum() * (Y2[1] - Y2[0])) if np.isfinite(cost2[j2]) else float('nan')
    # curvature of the cost around the minimum (information proxy) and the sensitivity of rho to a common scale error at the TRUE scale
    c_min, c_at0 = float(cost[j]), float(cost[70])
    # sensitivity: median |t_z| / z_B over the covisible points
    sens = float((t[2].abs() / zgt_b[cov].clamp_min(1e-3)).median())
    lat = float((t[:2].norm() / zgt_b[cov].clamp_min(1e-3)).median())
    absrel_yhat = float(((dA[allA] * np.exp(y_hat) - gA[allA]).abs() / gA[allA]).mean()) if np.isfinite(y_hat) else float('nan')
    absrel_yhat2 = float(((dA[allA] * np.exp(y_hat2A) - gA[allA]).abs() / gA[allA]).mean()) if np.isfinite(y_hat2A) else float('nan')
    absrel_grid = [float(((dA[allA] * np.exp(y) - gA[allA]).abs() / gA[allA]).mean()) for y in AGRID]
    return {'absrel_grid': absrel_grid, 'foundation': foundation, 'regime': regime, 'dataset': A['dataset'], 'group': A['group'], 'bucket': A['bucket'], 'anchor': A['id'], 'partner': B['id'], 'camera': A.get('camera', ''),
            'gating': gating, 'n_gt_A': int(len(u)), 'n_cov': int(cov.sum()), 'baseline_m': float(t.norm()), 'tz_m': float(t[2]), 'sens_tz_over_z': sens, 'lateral_over_z': lat,
            'y_star_A': yA_star, 'y_star_B': yB_star, 'y_hat': y_hat, 'absrel_raw': absrel_raw, 'absrel_oracle': absrel_oracle, 'absrel_yhat': absrel_yhat, 'absrel_yhat2': absrel_yhat2,
            'rho_raw_med_abs': robust(r_raw), 'rho_scale_removed_med_abs': robust(r_scale), 'rho_raw_rms': float(r_raw.pow(2).mean().sqrt()) if len(r_raw) else float('nan'),
            'rho_scale_removed_rms': float(r_scale.pow(2).mean().sqrt()) if len(r_scale) else float('nan'), 'cost_min': c_min, 'cost_at_zero': c_at0, 'y_hat2_A': y_hat2A, 'y_hat2_B': y_hat2B, 'cost2_curve': [round(float(c), 5) if np.isfinite(c) else None for c in cost2], 'cost2_min': float(cost2[j2]), 'cost2_at_ystarA': float(cost2[j_star]), 'cost2_at_zero': float(cost2[40]), 'basin_width_5pct': basin, 'focal_u': pa.focal_u, 'f_true': pa.f_true}


def run(foundation, regimes=('U', 'K'), subset='all', limit=None, out=None):
    from s5infer import view_ids
    pairs = []
    for p in S.av2_pairs():
        pairs.append({'anchor': p['anchor'], 'partner': p['partner'], 'kind': 'av2', 'log': p['log'], 'camera': p['camera']})
    ep = json.loads((S.S5 / 'manifests' / 'eth3d_pairs.json').read_text()) if (S.S5 / 'manifests' / 'eth3d_pairs.json').exists() else []
    pairs += [{**p, 'kind': 'eth3d'} for p in ep]
    ok_ids = set(view_ids(subset))
    pairs = [p for p in pairs if p['anchor'] in ok_ids and p['partner'] in ok_ids and S.pred_path(foundation, p['anchor']).exists() and S.pred_path(foundation, p['partner']).exists()]
    if limit:
        pairs = pairs[:limit]
    rows, t0 = [], time.time()
    cache_moving = {}
    for k, p in enumerate(pairs):
        A, B = S.load_view(p['anchor']), S.load_view(p['partner'])
        mm = None
        if p['kind'] == 'av2':
            lg = S.log_of(p['log'])
            if p['log'] not in cache_moving:
                cache_moving[p['log']] = lg.moving_tracks()
            mv = cache_moving[p['log']]
            mm = (lg.moving_cuboid_mask(p['camera'], A['ts'], A['K'], A['hw'], mv), lg.moving_cuboid_mask(p['camera'], B['ts'], B['K'], B['hw'], mv))
        for reg in regimes:
            pa, pb = Pred(foundation, p['anchor'], reg, A['hw']), Pred(foundation, p['partner'], reg, B['hw'])
            r = pair_row(foundation, reg, A, B, pa, pb, mm)
            if r:
                r['pair_kind'] = p['kind']
                rows.append(r)
        if (k + 1) % 50 == 0:
            print(foundation, k + 1, len(pairs), len(rows), f'{time.time() - t0:.0f}s', flush=True)
    if out:
        Path(out).write_text('\n'.join(json.dumps(r) for r in rows))
    return rows


def main(argc, *argv):
    o = dict(a.split('=', 1) for a in argv[1:argc])
    name = o['foundation']
    out = S.S5 / 'experiments' / f'diag_{name}_{o.get("subset", "all")}.jsonl'
    out.parent.mkdir(exist_ok=True)
    rows = run(name, subset=o.get('subset', 'all'), limit=int(o['limit']) if 'limit' in o else None, out=out)
    print('rows', len(rows), '->', out)
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
