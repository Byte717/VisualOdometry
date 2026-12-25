import zipfile,struct,ast,math,statistics as st,collections,sys,array
P='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz'
z=zipfile.ZipFile(P)
def load(n):
    b=z.read(n+'.npy'); v=b[6]
    hl,o=(struct.unpack('<H',b[8:10])[0],10) if v==1 else (struct.unpack('<I',b[8:12])[0],12)
    h=ast.literal_eval(b[o:o+hl].decode()); d=b[o+hl:]; s=h['shape']; t=h['descr']
    if t[1]=='U':
        w=int(t[2:])*4; r=[d[i:i+w].decode('utf-32-le').rstrip('\0') for i in range(0,len(d),w)]
    else:
        r=array.array({'f4':'f','f8':'d','i4':'i','i8':'q'}[t[1:]]); r.frombytes(d)
    return r,s,h['fortran_order']
def main(argc,*argv):
    E,s,fo=load('E'); runs,_,_=load('runs'); ds,_,_=load('ds'); pl,_,_=load('pl')
    print(s,fo); print(list(runs)); 
    n,m=s
    get=(lambda i,j:E[j*n+i]) if fo else (lambda i,j:E[i*m+j])
    sets=sorted(set(ds)); print({d:(ds.count(d) if hasattr(ds,'count') else 0,len({pl[i] for i in range(n) if ds[i]==d})) for d in sets})
    tab={}
    for j,r in enumerate(runs):
        for d in sets:
            g=collections.defaultdict(list)
            for i in range(n):
                if ds[i]==d:
                    e=get(i,j)
                    if e==e: g[pl[i]].append(abs(e))
            tab[r,d]=sum(st.mean(v) for v in g.values())/len(g) if g else float('nan')
    import json; json.dump([[r,d,v] for (r,d),v in tab.items()],open(argv[1],'w'))
    for r in runs: print(r,' '.join('%.3f'%tab[r,d] for d in sets))
    return 0
if __name__=='__main__':
    argv=__import__('sys').argv; exit(main(len(argv),*argv))
