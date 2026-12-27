import csv, numpy as np, sys
E='/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
def ell(p):
    d={}
    for r in csv.DictReader(open(p)):
        if r['mode']=='U': d[r['id']]=(float(r['log_metric_scale']), r['family'])
    return d
for ev in ('VOD-E016_tra_eval_i','VOD-E016_tra_eval_z'):
    L=ell(E+ev+'/L1200_dev/per_image.csv')
    import glob,os
    for row in sorted(glob.glob(E+ev+'/vitl*_dev')):
        S=ell(row+'/per_image.csv'); ids=sorted(set(S)&set(L))
        dl=np.array([S[i][0]-L[i][0] for i in ids])
        print(ev[-6:], os.path.basename(row), 'n %d mean dl %+.2f rms %.2f sd %.2f'%(len(ids),100*dl.mean(),100*np.sqrt((dl**2).mean()),100*dl.std()))
