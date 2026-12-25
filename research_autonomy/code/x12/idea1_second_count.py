# second count of the main table of idea 1, own code: leader on six sets (mean ln ratio) against the seventh set
import numpy as np, itertools
def main(argc,*argv):
    z=np.load('results/dimed_errors/errors_44runs.npz'); E=np.abs(z['E']); runs=list(z['runs']); ds,pl=z['ds'],z['pl']; S=sorted(set(ds))
    print(S); print(runs)
    if argc<2: return 0
    names=[argv[1].split(','),argv[2].split(',')]
    def table(idx, w):   # mean |e| per run and set, photos equal
        return np.array([[np.nansum(E[ds==s][:,i]*w[ds==s])/np.sum(w[ds==s]*~np.isnan(E[ds==s][:,i])) for s in S] for i in idx])
    for M in names:
        idx=[runs.index(m) for m in M]; L=np.log(table(idx,np.ones(len(ds)))); hit=[]
        for a,b in itertools.combinations(range(len(M)),2):
            r=L[a]-L[b]
            for h in range(len(S)):
                lead=np.delete(r,h).mean()
                if abs(lead)>=abs(np.log(.9)): hit.append((np.sign(lead)==np.sign(r[h]),h,a,b))
        x=np.array([t[0] for t in hit]); by=[(S[h],round(np.mean([t[0] for t in hit if t[1]==h]),2)) for h in range(len(S)) if any(t[1]==h for t in hit)]
        print(M,'cells',len(hit),'of',len(M)*(len(M)-1)//2*len(S),'leader wins %.0f%%'%(100*x.mean()),by)
    return 0
if __name__=='__main__':
    argv=__import__('sys').argv; exit(main(len(argv),*argv))
