import sys, csv, time, importlib.util, numpy as np
sys.dont_write_bytecode=True
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X29_verdict_ledger'
sp=importlib.util.spec_from_file_location('x29',R+'/code/x29_ledger.py'); x=importlib.util.module_from_spec(sp); sp.loader.exec_module(x)
e,ds,blk,fn=x.read_cut()
e.update(x.read_whole('/private/tmp/claude-501/s/090657724405/scratchpad/x22rec',ds,fn,e))
ctx=x.Ctx(ds,blk); cn=x.Counter(ctx,e); S7=list(x.SEVEN)
cells=[]  # id,num,den,fd,leftout
BY={r['id']:r for r in x.ROWS}
for r in x.ROWS:
    if r['kind']=='gain': cells.append((r['id'],r['num'],r['den'],r['fd'],None))
    else:
        for m,(n,d) in r['members'].items():
            if (r['id'],m) not in x.SAME_AS: cells.append((f"{r['id']}/{m}",n,d,r['fd'],None))
for rid,m,s in [('L07',None,'HAMMER'),('L16',None,'DDAD'),('L16',None,'KITTI'),('L21',None,'DIODE'),('L14',None,'HAMMER'),('L23',None,'KITTI'),('L05',None,'DIODE'),('L01','unik3d','KITTI'),('L01','foundationgeo','KITTI'),('L01','depthpro2','KITTI')]:
    r=BY[rid]; n,d=(r['num'],r['den']) if m is None else r['members'][m]
    cells.append(((rid if m is None else f'{rid}/{m}')+' without '+s,n,d,r['fd'],s))
def one(c,seed):
    _,n,d,fd,s=c
    v=cn.gain(n,d,fd,[q for q in S7 if q!=s],seed)
    p=np.percentile(v[1:],[2.5,97.5,5,95]); lo,hi,l9,h9=p
    w=l9>-5 and h9<5
    k='ahead' if lo>0 else 'behind' if hi<0 else None
    cl=(k+', under 5%' if w else k) if k else ('within 5%' if w else 'unsettled')
    return cl,float(v[0]),lo,hi,l9,h9
base={c[0]:one(c,x.SEED) for c in cells}
# check against X29 ledger.csv
ref={}
for row in csv.reader(open(R+'/ledger.csv')):
    if len(row)>8 and row[6]:
        try: ref[(row[0],row[3],row[4])]=tuple(map(float,row[6:9]))
        except ValueError: pass
mx=0; nm=0
for c in cells:
    i=c[0]; key=(i,'base','base') if c[4] is None else None
    if c[4] is not None:
        a=i.split(' without ')[0]; full=a if '/' in a else a+'/'+a
        key=(full,'b','without '+c[4])
    elif '/' not in i: key=(i+'/'+i,'base','base')
    if key in ref: mx=max(mx,max(abs(p-q) for p,q in zip(ref[key],base[i][1:4]))); nm+=1
    else: print('no ref',i)
print('check vs ledger.csv: matched',nm,'of',len(cells),'max diff',mx)
with open('cells.csv','w') as f:
    w=csv.writer(f); w.writerow(['cell','class','low90','high90'])
    for c in cells: b=base[c[0]]; w.writerow([c[0],b[0],f'{b[4]:.4f}',f'{b[5]:.4f}'])
within=[c for c in cells if base[c[0]][0]=='within 5%']
refit=lambda c: c[1][0]=='refit' or c[2][0]=='refit'
cnt={c[0]:0 for c in within if not refit(c)}
for k in range(1000,1020):
    for c in within:
        if not refit(c): cnt[c[0]]+=one(c,k)[0]=='within 5%'
    cn.drop_seed(k); ctx.W.pop(k,None)
for c in within:
    b=base[c[0]]; print('WITHIN',c[0],f'pt {b[1]:.3f} 90[{b[4]:.3f},{b[5]:.3f}] 95[{b[2]:.3f},{b[3]:.3f}] seeds',cnt.get(c[0],'base only (refit)'))
from collections import Counter as Ct
print('all',len(cells),Ct(v[0] for v in base.values()))
print('row cells only',Ct(base[c[0]][0] for c in cells if c[4] is None),'named',Ct(base[c[0]][0] for c in cells if c[4]))
for name,ids in [('L03+L14',['L14' if m==x.DPH else 'L03/'+m for m in BY['L03']['members']]),('L11',['L11/'+m for m in BY['L11']['members']])]:
    print(name,len(ids),Ct(base[i][0] for i in ids),[i for i in ids if 'within' in base[i][0] or 'under' in base[i][0]])
for i in ['L20','L07 without HAMMER']: print(i,base[i])
print('under5',[c[0] for c in cells if 'under' in base[c[0]][0]])
# gate at L20
r=BY['L20']; cols=[('whole',r['num']),('whole',r['den']),('cut',r['num']),('cut',r['den'])]
X=np.stack([np.abs(e[fd,s[1],s[2]]) for fd,s in cols],1)
M={}
for s in S7:
    S=np.zeros((ctx.P[s],4)); np.add.at(S,ctx.j[s],X[ctx.idx[s]]); M[s]=S/ctx.n[s][:,None]
def stat(sc): return 100*(1-sc[...,0]/sc[...,1])-100*(1-sc[...,2]/sc[...,3])
g=float(stat(sum(M[s].mean(0) for s in S7)/7))
print('g',g,'gain row0',base['L20'][1])
hiC=loC=both1=both2=0
for o in range(200):
    rng=np.random.default_rng([20261226,1000+o]); out={}
    for s in S7:
        P=ctx.P[s]; out[s]=rng.multinomial(P,np.full(P,1/P))
    tot=0
    for s in S7:
        P=ctx.P[s]; W=rng.multinomial(P,out[s]/P,2000); tot=tot+W@M[s]/P
    l,h=np.percentile(stat(tot/7),[5,95])
    hiC+=h<g; loC+=l>g; both1+=(h<g and l>g-10); both2+=(l>g and h<g+10)
print('gate truth+5 within',hiC,'truth-5',loC,'two-sided variant',both1,both2)
print('cpu min',time.process_time()/60)
