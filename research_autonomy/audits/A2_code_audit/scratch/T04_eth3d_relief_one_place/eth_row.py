import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
z = np.load(RA+'/results/dimed_errors/errors_44runs.npz'); runs = list(z['runs'].astype(str)); ds, pl = z['ds'].astype(str), z['pl'].astype(str); k = ds == 'ETH3D'
E = lambda r: z['E'][k, runs.index(r)]
for arm, sfx in (('U', ''), ('K', '_withK')):
    a_ph = (E('moge2'+sfx)+E('metricanything_pointmap'+sfx))/2; b_ph = (E('unidepth_v2'+sfx)+E('unik3d'+sfx))/2
    for merge in (0, 1):
        p = np.where(pl[k] == 'relief_2', 'relief', pl[k]) if merge else pl[k]; u = np.unique(p)
        a = np.array([a_ph[p == q].mean() for q in u]); b = np.array([b_ph[p == q].mean() for q in u]); x, y = a-a.mean(), b-b.mean()
        print(arm, 'merge', merge, len(u), 'MoGe %+.4f Uni %+.4f' % (a.mean(), b.mean()), 'c %.3f c_place %.3f scatter %.4f calm %.4f' % (2*np.mean(a*b)/np.mean(a*a+b*b), 2*np.mean(x*y)/np.mean(x*x+y*y), np.sqrt(max(np.mean(x*y), 0)), min(a.std(), b.std())))
    for q in ('relief', 'relief_2'): print('  ', q, 'MoGe line %+.3f Uni line %+.3f' % (a_ph[pl[k] == q].mean(), b_ph[pl[k] == q].mean()))
