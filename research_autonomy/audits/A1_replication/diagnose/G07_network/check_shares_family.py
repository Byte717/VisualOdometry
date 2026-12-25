import json
IDX='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G07_network/ilab_index/'
I=[]
for f in ['ark','av2','ca','hs','ms1','ms2','pi','ta']:
    I+=[json.loads(l) for l in open(IDX+f+'.index.jsonl')]
fam=lambda r: 'MetricScenes' if r['family'].startswith('Metric') else r['family']
drop=lambda r: r['al']>=.25 or abs(r['e'])>=1
for f in sorted({fam(r) for r in I}):
    for vs in ((0,),(1,),(0,1)):
        q=[r for r in I if fam(r)==f and r['v'] in vs]
        print(f, vs, len(q), sum(map(drop,q)), '%.2f'%(100*sum(map(drop,q))/len(q)))
    # weighted by part weight (photo 2, video 1) as in fam()
    if f=='MetricScenes':
        for vs in ((0,),(0,1)):
            sp=[r for r in I if r['family']=='MetricScenes-photo' and r['v'] in vs]; sv=[r for r in I if r['family']=='MetricScenes-video' and r['v'] in vs]
            a=sum(map(drop,sp))/len(sp); b=sum(map(drop,sv))/len(sv); print('  MS part-weighted 2:1', vs, '%.2f'%(100*(2*a+b)/3), 'equal parts %.2f'%(100*(a+b)/2))
