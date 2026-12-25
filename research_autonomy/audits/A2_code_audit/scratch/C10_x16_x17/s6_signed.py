"""Table S6 last row: mean signed error of MoGe-2 (normals) on the 191 photos, photos equal (as printed) vs places equal (docstring counting)."""
import json, os, sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x16'); sys.path.insert(0, f'{RA}/code/x12')
import same_photos as P
os.chdir(P.ROOT); E, ds, pl, own, _ = P.D.read_public(); fn = np.load('results/dimed_errors/errors_44runs.npz')['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
man = json.load(open(P.MAN))['domains']; src = {f'{d}_{x["index"]:03d}': (P.SET[d], x['source']) for d in man for x in man[d]['entries']}
rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{P.E020}{m}.jsonl'))} for m in P.PAIR}; keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in P.PAIR)]
s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]
for c, suf in (('U', ''), ('K', '_withK')):
    e1 = np.array([E['moge2_vitl_normal'+suf][at[k]] for k in keys]); e2 = np.array([rec['moge2_vitl'][k]['full_'+c]['log_scale'] for k in keys])
    for q in P.S4:
        k = s == q; pe = lambda x: np.mean([x[k & (p == v)].mean() for v in np.unique(p[k])])
        print(f'{c} {q:6s} photos equal: cut {e1[k].mean():+.3f} uncut {e2[k].mean():+.3f} | places equal: cut {pe(e1):+.3f} uncut {pe(e2):+.3f} | diff mean photos {np.mean(e2[k]-e1[k]):+.3f} median {np.median(e2[k]-e1[k]):+.3f}')
