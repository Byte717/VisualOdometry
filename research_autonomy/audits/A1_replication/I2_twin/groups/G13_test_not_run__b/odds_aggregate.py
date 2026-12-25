import json, numpy as np, glob
out={}
for R in ('R1','R2','R3','R4','R5'):
    fs=glob.glob(f'odds_{R}_0_10.json')
    if not fs: continue
    recs=json.load(open(fs[0]))
    o={}
    for t in ('0.02','0.025'):
        h=np.array([r['res'][t][0] for r in recs]); f=np.array([r['res'][t][1] for r in recs])
        o[t]=dict(hold_mean=h.mean(),hold_sd=h.std(ddof=1),ref_mean=f.mean(),ref_sd=f.std(ddof=1),n_seeds=len(recs),trials_per_seed=recs[0]['trials'])
    if recs[0]['per_set'] and R!='R5':
        ps={}
        for s in recs[0]['per_set']:
            ps[s]={t:[float(np.mean([r['per_set'][s][t][0] for r in recs])),float(np.mean([r['per_set'][s][t][1] for r in recs]))] for t in ('0.02','0.025')}
        o['per_set_pass_refuted']=ps
    out[R]=o
json.dump(out,open('odds_summary.json','w'),indent=1)
for R,o in out.items():
    for t in ('0.02','0.025'):
        x=o[t]; print(R,t,'hold %.4f (sd %.4f)  refuted>=1 %.4f (sd %.4f)  seeds %d x %d'%(x['hold_mean'],x['hold_sd'],x['ref_mean'],x['ref_sd'],x['n_seeds'],x['trials_per_seed']))
    if 'per_set_pass_refuted' in o:
        for s,v in o['per_set_pass_refuted'].items(): print('   ',s,v)
