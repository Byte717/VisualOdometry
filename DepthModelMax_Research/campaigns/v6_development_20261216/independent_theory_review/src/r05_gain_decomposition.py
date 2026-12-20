"""R05 — three-level decomposition of the in-domain V6 head's mean-squared log-scale error (dev views, read-only):
  MSE(r) = sum_d w_d m_d^2                              (domain offset)
         + [sum_u w_u m_u^2 - sum_d w_d m_d^2]          (camera-unit offset inside a domain; unit = camera_id, i.e. the 8 Argoverse slots,
                                                          one unit per SUN sensor)
         + sum_u w_u var_u(r)                           (image level, inside a camera unit)
  with r = y_hat - y*, m_d / m_u the mean residual in domain d / unit u, w the view shares.
The share of the head's MSE reduction (identity -> head) coming from each level is reported. MSE in log units is a proxy for AbsRel."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CAMP = HERE.parent


def levels(r, dom, unit):
    import numpy as np
    dO = sum((dom == k).mean() * r[dom == k].mean() ** 2 for k in np.unique(dom))
    uO = sum((unit == k).mean() * r[unit == k].mean() ** 2 for k in np.unique(unit))
    wI = sum((unit == k).mean() * r[unit == k].var() for k in np.unique(unit))
    return dO, uO - dO, wI


def main(argc: int, *argv: str) -> int:
    import numpy as np
    import pandas as pd
    rows = []
    for f in ('A.vitb', 'A.vitl', 'foundationgeo'):
        m = pd.DataFrame([json.loads(l) for l in (CAMP / 'manifests' / f'cache_{f}.jsonl').read_text().splitlines()]).set_index('view_id')
        m['domain'] = ['av2' if a == 'av2' else 'sun_' + c.split('/')[1] for a, c in zip(m.dataset, m.camera_id)]
        for reg in ('U', 'K'):
            tag = 'V604noaug' if f == 'A.vitb' else 'V604'
            z = np.load(CAMP / 'experiments' / f'{tag}_scale_{f}_{reg}' / 'predictions.npz')
            d = pd.DataFrame({'view_id': z['view_id'], 'ys': z['ystar'], 'yh': z['S_mlp_GP_seedmean'], 'c': z['S0_train_constant']}).set_index('view_id').join(
                m[['domain', 'camera_id', 'bucket', 'view']], how='inner')
            d = d[(d.bucket == 'dev') & (d.view == 'orig') & np.isfinite(d.ys)]
            dom, unit = d.domain.values, d.camera_id.values
            L0 = levels(-d.ys.values, dom, unit); L1 = levels(d.yh.values - d.ys.values, dom, unit); Lc = levels(d.c.values - d.ys.values, dom, unit)
            red = [a - b for a, b in zip(L0, L1)]
            tot = sum(red)
            rows.append({'foundation': f, 'regime': reg, 'identity_mse': sum(L0), 'head_mse': sum(L1), 'constant_mse': sum(Lc),
                         'identity_domain_offset': L0[0], 'identity_unit_offset': L0[1], 'identity_image_level': L0[2],
                         'head_domain_offset': L1[0], 'head_unit_offset': L1[1], 'head_image_level': L1[2],
                         'share_of_reduction_domain_offset': red[0] / tot, 'share_of_reduction_camera_unit_offset': red[1] / tot, 'share_of_reduction_image_level': red[2] / tot,
                         'image_level_mse_reduction_%': 100 * (L1[2] / L0[2] - 1)})
    out = pd.DataFrame(rows); out.to_csv(HERE / 'data' / 'r05_gain_decomposition.csv', index=False)
    pd.set_option('display.width', 250)
    print(out.round(4).T.to_string())
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
