"""S5: how many pixels can a cross-view constraint touch compared with the LiDAR/scan labels? For up to N pairs per dataset (ViT-B predictions, regime K, true poses): fraction of the anchor's pixels
that reproject inside the partner (dense predicted geometry, no occlusion test) and fraction labelled by GT."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
import s5common as S
from depthModelMax.v6.mv import geometry as G

DT = torch.float64


def main(argc, *argv):
    pairs = [{'anchor': p['anchor'], 'partner': p['partner'], 'kind': 'av2'} for p in S.av2_pairs()]
    pairs = pairs[::10]
    ep = json.loads((S.S5 / 'manifests' / 'eth3d_pairs.json').read_text())
    pairs += [{**p, 'kind': 'eth3d'} for p in ep[::5]]
    rows = []
    for p in pairs:
        A, B = S.load_view(p['anchor']), S.load_view(p['partner'])
        z = S.load_pred('A.vitb', p['anchor'])
        d = torch.from_numpy(z['dK'].astype(np.float64)); ok = torch.from_numpy(z['oK'])
        fh, fw = d.shape
        hA = A['hw']
        sx, sy = hA[1] / fw, hA[0] / fh
        K_fed = (A['K'][0] / sx, A['K'][1] / sy, (A['K'][2] + 0.5) / sx - 0.5, (A['K'][3] + 0.5) / sy - 0.5)
        Kb = B['K']; hB = B['hw']
        # B intrinsics on the fed grid of A's resolution: reproject into B's native grid (K_B native), count inside
        T_ba = G.rel_pose(torch.from_numpy(A['T_wc']), torch.from_numpy(B['T_wc']))
        r = G.reproject(d, K_fed, Kb, T_ba, hB, ok)
        inside = float(r['valid'].sum() / ok.sum().clamp_min(1))
        lab = float((A['depth'] > 0).mean())
        rows.append({'kind': p['kind'], 'inside_partner_frac_of_valid_pixels': inside, 'labelled_frac': lab})
    out = {}
    for k in ('av2', 'eth3d'):
        r = [x for x in rows if x['kind'] == k]
        out[k] = {'n_pairs': len(r), 'median_inside_partner': float(np.median([x['inside_partner_frac_of_valid_pixels'] for x in r])), 'median_labelled_frac': float(np.median([x['labelled_frac'] for x in r]))}
        out[k]['coverage_ratio_median'] = float(np.median([x['inside_partner_frac_of_valid_pixels'] / max(x['labelled_frac'], 1e-9) for x in r]))
    (S.S5 / 'tables' / 'phase2_coverage.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
