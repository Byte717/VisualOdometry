"""Prerequisite: does a supplied focal change only an additive depth shift (MetricAnything, MoGe-2)? Dev half only."""
import sys, json; sys.path.insert(0, __file__.rsplit('/', 2)[0]); import lib, numpy as np
out = {}
for d in lib.VIDEO:
    for m in ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']:
        for reg in ['K', 'S']:
            rs = []
            for r in lib.pack(d, 'dev'):
                z = r.load()
                if f'{m}_{reg}' not in z: continue
                a, b = z[f'{m}_U'].astype(np.float64), z[f'{m}_{reg}'].astype(np.float64)
                k = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0); a, b = a[k], b[k]
                diff = b-a; c = np.median(diff); lr = np.log(b/a)
                # residual of each one-parameter model, in log depth (robust mean absolute)
                with np.errstate(invalid='ignore', divide='ignore'):
                    rs_shift = np.nanmean(np.abs(np.log(b/np.maximum(a+c, 1e-6))))
                rs_scale = np.mean(np.abs(lr-np.median(lr)))
                A = np.stack([a, np.ones_like(a)], 1) / b[:, None]; s, t = np.linalg.lstsq(A, np.ones_like(b), rcond=None)[0]
                rs_aff = np.mean(np.abs(np.log(np.maximum(s*a+t, 1e-6)/b)))
                rs.append((np.mean(np.abs(lr)), rs_shift, rs_scale, rs_aff, s, c/np.median(a)))
            if rs:
                v = np.array(rs); q = lambda i: float(np.median(v[:, i]))
                out[f'{d}/{m}/{reg}'] = dict(n=len(v), change=q(0), resid_shift_only=q(1), resid_scale_only=q(2), resid_affine=q(3), affine_slope=q(4), affine_slope_p10=float(np.percentile(v[:,4],10)), affine_slope_p90=float(np.percentile(v[:,4],90)), shift_frac=q(5))
                o = out[f'{d}/{m}/{reg}']; print(f'{d:6s} {m:24s} {reg}', {k: round(x, 4) if k != 'n' else x for k, x in o.items()})
json.dump(out, open(__file__.rsplit('/', 1)[0]+'/claim_dev.json', 'w'), indent=1)
