"""Alternative only (not raw per-unit data): interpolate the stored per-set curve of along.json
(camera offset along the view, metres -> scatter of photo errors over 24 other photos) at the Table 4
truth scatter. The stored per-set answer fields of along.json are not read."""
import json
import os
import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth'
OUT = os.path.dirname(os.path.abspath(__file__))
TARGET = {'NYUv2': [0.053], 'DIODE': [0.047], 'iBims-1': [0.129, 0.113]}  # paper Table 4 / section 5.3


def main():
    a = json.load(open(os.path.join(ROOT, 'along.json')))
    res = {}
    for e in a:
        if e['set'] not in TARGET:
            continue
        m = np.array(e['metres'], float)
        sc = np.array(e['scatter'], float)
        assert np.all(np.diff(sc) > 0)
        for t in TARGET[e['set']]:
            lin = float(np.interp(t, sc, m))
            loglog = float(np.exp(np.interp(np.log(t), np.log(sc), np.log(m))))
            res[f"{e['set']}@{t}"] = {'linear': round(lin, 4), 'loglog': round(loglog, 4),
                                      'photos': e['photos'], 'median_depth_m': round(e['median'], 3)}
    json.dump(res, open(os.path.join(OUT, 'along_interp.json'), 'w'), indent=1)
    return res


if __name__ == '__main__':
    print(json.dumps(main(), indent=1))
