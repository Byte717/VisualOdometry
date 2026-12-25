"""M103.7: own runs with the loader (x22 frame L) against the published per-photo errors (npz)."""
import sys, json
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N1_front_methods')
from common import load_x22, NPZ


def main(argc, *argv):
    z = np.load(NPZ)
    runs = [str(r) for r in z['runs']]
    key = {(str(s), str(f)): i for i, (s, f) in enumerate(zip(z['ds'], z['fn']))}
    R = load_x22()
    out = {}
    for field in ['e', 'e_in']:
        for cam in ['U', 'K']:
            for m in ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']:
                run = m + ('_withK' if cam == 'K' else '')
                d = []
                for r in R:
                    if r['frame'] == 'L' and r['cam'] == cam and r['model'] == m:
                        i = key[(r['set'], r['id'])]
                        if field in r: d.append(r[field] - z['E'][i, runs.index(run)])
                d = np.abs(np.array(d))
                if len(d) == 0: continue
                out['%s|%s|%s' % (field, cam, m)] = {'n': len(d), 'median_abs': float(np.median(d)), 'mean_abs': float(d.mean()), 'max_abs': float(d.max())}
    for k, v in out.items():
        print(k, v)
    json.dump(out, open('parity_x22.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
