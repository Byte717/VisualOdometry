"""Own recount of the fresh-data test (four-model average against MetricAnything) from the stored per-photo records; photos equal in a site, sites equal in a family, families equal."""
import gzip, json, sys
import numpy as np
B='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/gate1_records/'
def main(argc,*argv):
    rng=np.random.default_rng(77); T={}
    for z in('zedd','rellis','fiord'):
        R={}
        for l in gzip.open(B+z+'.jsonl.gz','rt'):
            r=json.loads(l); R.setdefault(r['id'],{'s':r['scene']})[r['arm']]=r
        if z=='zedd': print('arms',sorted({k for v in R.values() for k in v if k!='s'}),'fields',list(r))
        T[z]=R
    def tab(a,key):
        out=[]
        for z,R in T.items():
            S={}
            for v in R.values(): S.setdefault(v['s'],[]).append([abs(v[k][key]) for k in a])
            out.append(np.array([np.mean(x,0) for x in S.values()]))
        return out
    for key,a in(('e_med',('ensemble/U','metricanything_pointmap/U')),('e_med',('ensemble/U','unik3d/U')),('e_med',('ensemble/U','moge2/U')),('e_med',('ensemble/K','ensemble/U'))):
        try: S=tab(a,key)
        except KeyError as x: print('missing',x); continue
        g=lambda M:100*(1-np.mean([m[0] for m in M])/np.mean([m[1] for m in M])); P=[s.mean(0) for s in S]
        b=[g([s[rng.integers(0,len(s),len(s))].mean(0) for s in S]) for _ in range(4000)]
        print(a,'photos',[len(R) for R in T.values()],'sites',[len(s) for s in S],'errors',[np.round(p,3).tolist() for p in P],'all',np.round(np.mean(P,0),3),'gain %.1f [%.1f, %.1f]'%(g(P),*np.percentile(b,[2.5,97.5])),'by family',[round(float(100*(1-p[0]/p[1])),1) for p in P])
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
