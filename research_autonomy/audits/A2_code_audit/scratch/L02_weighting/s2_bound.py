"""S2 'An upper bound on what a photo may lack': NYUv2, root of the mean product of the two lines' errors after each line's set average is removed.
Paper prints .067 (unknown camera) and .056 (true camera), 'counted per photo'. K46 RULING: lead recount per photo .065 and .038; per place .053 and .044."""
import os, sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x12'); os.chdir(RA)
import e28_without_diode as D
E, ds, pl, own, _ = D.read_public(); k = ds == 'NYUv2'; p = pl[k]
def bound(a, b, how):
    if how == 'photo': x, y = a-a.mean(), b-b.mean(); return np.sqrt(max(np.mean(x*y), 0))
    u = np.unique(p); A = np.array([a[p == q].mean() for q in u]); B = np.array([b[p == q].mean() for q in u])
    if how == 'place': x, y = A-A.mean(), B-B.mean(); return np.sqrt(max(np.mean(x*y), 0))
    w = np.array([1/(p == q).sum() for q in p]); w /= w.sum(); x, y = a-w@a, b-w@b; return np.sqrt(max(w@(x*y), 0))
for name, L1, L2 in (('MoGe-2+MA vs UD+UK (section 3.2)', ['moge2', 'metricanything_pointmap'], ['unidepth_v2', 'unik3d']),
                     ('MoGe-2+MA+FG vs UD+UK (claim-1 plan)', ['moge2', 'metricanything_pointmap', 'foundationgeo'], ['unidepth_v2', 'unik3d']),
                     ('MA+FG vs UD+UK (without MoGe-2)', ['metricanything_pointmap', 'foundationgeo'], ['unidepth_v2', 'unik3d'])):
    for c, suf in (('U', ''), ('K', '_withK')):
        a = np.mean([E[m+suf][k] for m in L1], 0); b = np.mean([E[m+suf][k] for m in L2], 0)
        print(f'{name} {c}: per photo {bound(a, b, "photo"):.3f}; photos weighted 1/n_place {bound(a, b, "pw"):.3f}; per place (157 blocks) {bound(a, b, "place"):.3f}')
