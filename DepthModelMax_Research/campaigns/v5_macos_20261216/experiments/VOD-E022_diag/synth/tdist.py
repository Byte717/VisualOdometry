"""GT-free teacher-distance summaries from per_image.csv (U rows): |dl| = |log_metric_scale_S - _L|,
|dfoc| = |focal_log_err_S - focal_log_err_L| (GT focal cancels). Family-equal means, x100 (lp)."""
import csv, numpy as np
E='/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
def rd(run,lab):
    d={}
    for r in csv.DictReader(open(E+run+'/harness_reads/'+lab+'/per_image.csv')):
        if r['mode']=='U': d[r['id']]=r
    return d
L=rd('VOD-E022_b1_heal_tied_heads','L1200_dev')
fams=sorted({r['family'] for r in L.values()})
def fm(vals):
    return 100*np.mean([np.mean([v for i,v in vals.items() if L[i]['family']==f]) for f in fams])
for run in ('VOD-E022_a_heal_tied_lr2e5','VOD-E022_b1_heal_tied_heads','VOD-E022_a2_heal_width_lr2e5','VOD-E022_b2_heal_width_heads'):
    out=[]
    for u in ('u0000','u0100','u0250'):
        S=rd(run,f'{run}@{u}_dev')
        dl={i:abs(float(S[i]['log_metric_scale'])-float(L[i]['log_metric_scale'])) for i in L}
        df={i:abs(float(S[i]['focal_log_err'])-float(L[i]['focal_log_err'])) for i in L}
        fl={i:abs(float(S[i]['focal_log_err'])) for i in L}
        out.append('%s |dl| %.2f |dfoc| %.2f |fle| %.2f'%(u,fm(dl),fm(df),fm(fl)))
    print(run[8:], ' ; '.join(out))
print('teacher |fle| %.2f'%fm({i:abs(float(L[i]['focal_log_err'])) for i in L}))
