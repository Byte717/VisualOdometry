"""Table S6 last row: mean signed error of MoGe-2 on KITTI, photos equal (as printed) vs places (drives) equal."""
import json, os, sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x12'); os.chdir(RA)
import e28_without_diode as D
E, ds, pl, own, _ = D.read_public(); z = np.load('results/dimed_errors/errors_44runs.npz'); fn = z['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
E020 = f'{RA}/../research_reset/experiments/E020_camera_consistency/records_'; MAN = f'{RA}/../DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'
SET = dict(nyu='NYUv2', kitti='KITTI', eth3d='ETH3D', diode_indoor='DIODE', diode_outdoor='DIODE')
man = json.load(open(MAN))['domains']; src = {f'{d}_{e["index"]:03d}': (SET[d], e['source']) for d in man for e in man[d]['entries']}
rec = {src[r['sample_id']]: r for r in map(json.loads, open(f'{E020}moge2_vitl.jsonl'))}
keys = [k for k in rec if k in at and k[0] == 'KITTI']
p = pl[[at[k] for k in keys]]
for c, suf in (('U', ''), ('K', '_withK')):
    e1 = np.array([E['moge2_vitl_normal'+suf][at[k]] for k in keys]); e2 = np.array([rec[k]['full_'+c]['log_scale'] for k in keys])
    pm = lambda x: np.mean([x[p == u].mean() for u in np.unique(p)])
    print(c, len(keys), 'photos', len(set(p)), 'places | photo mean cut %+.3f uncut %+.3f | place mean cut %+.3f uncut %+.3f' % (e1.mean(), e2.mean(), pm(e1), pm(e2)))
