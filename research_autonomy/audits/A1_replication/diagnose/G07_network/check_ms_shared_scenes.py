import json, collections
IDX='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G07_network/ilab_index/'
I=[]
for f in ['ms1','ms2']:
    I+=[json.loads(l) for l in open(IDX+f+'.index.jsonl')]
drop=lambda r: r['al']>=.25 or abs(r['e'])>=1
S=collections.defaultdict(lambda: collections.Counter())
for r in I:
    if not drop(r): S[r['scene']][r['family']]+=1
both={s:dict(c) for s,c in S.items() if len(c)>1}
for s,c in sorted(both.items()): print(s, c, [r['id'].split('/')[0] for r in I if r['scene']==s][:1], sorted({r['id'].split('/')[0] for r in I if r['scene']==s})[:4])
