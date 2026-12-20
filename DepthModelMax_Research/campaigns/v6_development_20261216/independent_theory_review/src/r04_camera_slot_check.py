"""R04 — is the 'within-domain' part of the in-domain V6 gain actually camera-slot recognition inside Argoverse? (read-only, dev views)
Decomposes, within the av2 domain, the oracle y* and the head prediction into between-camera-slot and within-slot parts, and the head's
MSE into slot-offset and within-slot terms (same identity as R01-4 with domain -> camera slot)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CAMP = HERE.parent


def main(argc: int, *argv: str) -> int:
    import numpy as np
    import pandas as pd
    rows = []
    for f in ('A.vitb', 'A.vitl', 'foundationgeo'):
        m = pd.DataFrame([json.loads(l) for l in (CAMP / 'manifests' / f'cache_{f}.jsonl').read_text().splitlines()]).set_index('view_id')
        for reg in ('U', 'K'):
            tag = 'V604noaug' if f == 'A.vitb' else 'V604'
            z = np.load(CAMP / 'experiments' / f'{tag}_scale_{f}_{reg}' / 'predictions.npz')
            d = pd.DataFrame({'view_id': z['view_id'], 'ys': z['ystar'], 'yh': z['S_mlp_GP_seedmean']}).set_index('view_id').join(m[['dataset', 'camera_id', 'bucket', 'view']], how='inner')
            d = d[(d.dataset == 'av2') & (d.bucket == 'dev') & (d.view == 'orig') & np.isfinite(d.ys)]
            g = d.camera_id.values
            def eta(v):
                mu = v.mean(); return sum((g == k).sum() * (v[g == k].mean() - mu) ** 2 for k in np.unique(g)) / len(v) / v.var()
            r = d.yh.values - d.ys.values
            off = sum((g == k).mean() * r[g == k].mean() ** 2 for k in np.unique(g)); wit = sum((g == k).mean() * r[g == k].var() for k in np.unique(g))
            off0 = sum((g == k).mean() * d.ys.values[g == k].mean() ** 2 for k in np.unique(g)); wit0 = sum((g == k).mean() * d.ys.values[g == k].var() for k in np.unique(g))
            ysm = pd.Series(d.ys.values).groupby(g).transform('mean').values; yhm = pd.Series(d.yh.values).groupby(g).transform('mean').values
            rows.append({'foundation': f, 'regime': reg, 'n_av2_dev': len(d), 'n_slots': len(np.unique(g)), 'eta2_ystar_between_slots': eta(d.ys.values),
                         'eta2_head_between_slots': eta(d.yh.values), 'identity_slot_offset_mse': off0, 'identity_within_slot_mse': wit0,
                         'head_slot_offset_mse': off, 'head_within_slot_mse': wit, 'head_within_slot_corr': float(np.corrcoef(d.yh.values - yhm, d.ys.values - ysm)[0, 1])})
    out = pd.DataFrame(rows); out.to_csv(HERE / 'data' / 'r04_av2_camera_slot.csv', index=False)
    print(out.round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
