"""More digits for a number already in FINAL_REPORT (.126 -> .124): gain from averaging C1's three seeds' outputs. Seven exposed sets, all 4,325 photos, no split by half. Places as c1_score.py."""
import sys, json, numpy as np
sys.path.insert(0,'/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/driver_x8')
import x8_recount as Q, x8_recount2 as W
def main(argc,*argv):
    B=Q.B+'results/r4_C1/runs/'; P={}
    for s in('b0','b1','b2'):
        for f in Q.SETS:
            for r in W.rows(B+s+f'/panel/{f}.jsonl',f=='ETH3D'): P.setdefault((f,r['id']),[r['scene'],[]])[1].append(r['e_new'])
    T={}
    for (f,i),(sc,e) in P.items(): T.setdefault(f,{}).setdefault(Q.blk(f,i,sc),[]).append((np.mean(np.abs(e)),abs(np.mean(e)),np.std(e,ddof=1)))
    print('photos',len(P),{f:len(t) for f,t in T.items()}); D={f:np.array([np.mean(v,0) for v in t.values()]) for f,t in T.items()}
    m=lambda d:np.mean([a.mean(0) for a in d.values()],0); a=m(D); rng=np.random.default_rng(9); g=[]
    for _ in range(4000): b=m({f:x[rng.integers(0,len(x),len(x))] for f,x in D.items()}); g.append(100*(1-b[1]/b[0]))
    print('seeds %.4f, average first %.4f, gain %.2f%% [%.2f, %.2f], sd between seeds per photo %.3f'%(a[0],a[1],100*(1-a[1]/a[0]),*np.percentile(g,[2.5,97.5]),a[2]))
    print({f:round(100*(1-x.mean(0)[1]/x.mean(0)[0]),1) for f,x in D.items()})
    return 0
if __name__=='__main__':
    argv=sys.argv; exit(main(len(argv),*argv))
