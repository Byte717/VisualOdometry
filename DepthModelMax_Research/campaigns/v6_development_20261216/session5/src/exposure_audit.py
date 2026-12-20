"""Foundation-pretraining exposure audit (post-E0 task 1). Two distinct notions:
  student-held-out : not used to fit OUR student/head (V6 hash partitions, LOFO folds)
  foundation-unseen: not in the foundation's own pretraining data (from the papers' training-data tables; official train/val splits as an empirical probe)
This script adds a MEASUREMENT: foundations' raw AbsRel on frames from the dataset's official TRAIN split (possibly seen in pretraining) versus official VAL/test split (not listed as used)
within our cohort (AV2 official split from the image URL; ARKitScenes Apple fold from the metadata). A gap supports leakage, no gap does not prove its absence."""
import json
import re
import sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from depthModelMax.v6 import campaign as C, cachedata as cd, s2cohort as S2

OUT = C.CAMPAIGN / 'session5' / 'tables'


def boot(x, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    return float(x.mean()), [float(v) for v in np.percentile([x[np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])].mean() for _ in range(n)], [2.5, 97.5])]


def main():
    man = {}
    for l in (C.CAMPAIGN / 'manifests' / 'av2_samples.jsonl').read_text().splitlines():
        r = json.loads(l); man[r['id']] = ('av2', re.search(r'/sensor/(\w+)/', r['url']).group(1))
    for l in (C.CAMPAIGN / 'manifests' / 'arkitscenes_samples.jsonl').read_text().splitlines():
        r = json.loads(l); man[r['id']] = ('arkitscenes', r['fold_apple'])
    res = {}
    for f in ('A.vitb', 'A.vitl', 'foundationgeo'):
        co = S2.Cohort2(f, views=('orig',), buckets=('train', 'dev'), load_tokens=False)
        for reg, L in (('U', co.logD_u), ('K', co.logD_k)):
            ar = cd.absrel_rows(L, co.gt)
            ys = cd.oracle_log_scale(L, co.gt)
            for ds in ('av2', 'arkitscenes'):
                for fold in sorted({v[1] for v in man.values() if v[0] == ds}):
                    m = np.array([man.get(i, (None, None)) == (ds, fold) for i in co.view_id])
                    if m.sum() < 10:
                        continue
                    a, ci = boot(ar[m], co.gkey[m])
                    res[f'{f}|{reg}|{ds}|{fold}'] = {'n_views': int(m.sum()), 'n_groups': int(len(set(co.gkey[m]))), 'absrel': a, 'ci': ci, 'ystar_mean': float(np.nanmean(ys[m])), 'ystar_sd': float(np.nanstd(ys[m]))}
    (OUT / 'exposure_split_probe.json').write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, v['n_views'], v['n_groups'], round(v['absrel'], 4), [round(x, 4) for x in v['ci']], 'y* mean %.3f sd %.3f' % (v['ystar_mean'], v['ystar_sd']))


if __name__ == '__main__':
    main()
