import gzip, json, numpy as np, collections
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
z=np.load(RA+'/results/dimed_errors/errors_44runs.npz')
for s in ['DDAD','KITTI','NYUv2','iBims-1','HAMMER','DIODE','ETH3D']:
    m=z['ds']==s
    pl=z['pl'][m]; fn=z['fn'][m]
    u=list(dict.fromkeys(pl))
    print('==',s,m.sum(),'unique pl',len(u))
    print('  pl ex:',u[:8], '...', u[-4:])
    print('  fn ex:',list(fn[:5]), list(fn[-3:]))
