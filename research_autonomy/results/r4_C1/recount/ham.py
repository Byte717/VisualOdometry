from score import *
import itertools
for d in('panel','panel_orig'):
    M=table('block',[fit()],d,sets=['HAMMER'])['HAMMER'][0]; W=np.array([np.bincount(x,minlength=7) for x in itertools.combinations_with_replacement(range(7),7)])
    from math import factorial,prod
    p=np.array([factorial(7)/prod(factorial(int(i)) for i in w) for w in W])/7**7; q=100*(1-(W@M[:,1])/(W@M[:,0])); o=np.argsort(q); c=np.cumsum(p[o]); print(d,'exact site bootstrap',q[o][np.searchsorted(c,[.02,.025,.03,.97,.975,.98])].round(2))
print(max(abs(P['panel'][s][1]-P['panel_orig'][s][1]).max() for s in S7+X),'max e_old difference panel vs panel_orig')
T=table('image',[fit(),.0469]); b=boot(T,100000,7); print('image-level .0469 lower bound, 100k draws',np.percentile(100*(1-b[:,1]/b[:,3]),[2.5,97.5]))
# closed form image level
d=[];v=[];m=0
for s in S7: M=T[s][0]; x=M[:,3]-M[:,1]; d.append(x.mean()); v.append(x.var(ddof=1)/len(x))
print('closed form image level .0469 z',np.mean(d)/np.sqrt(sum(v)/49))
# within-site correlation of the paired difference
for s in S7:
    rows,eo,en=P['panel'][s]; x=np.abs(eo+fit())-np.abs(en).mean(1); k=np.array([str(s_block(s,r)) for r in rows]); u,i=np.unique(k,return_inverse=True); n=np.bincount(i); m=np.bincount(i,x)/n; msw=((x-m[i])**2).sum()/max(1,len(x)-len(u)); msb=(n*(m-x.mean())**2).sum()/(len(u)-1); n0=(len(x)-(n**2).sum()/len(x))/(len(u)-1); print(s,'ICC of the paired difference %.2f'%((msb-msw)/(msb+(n0-1)*msw)) if len(u)<len(x) else 'single-frame sites')
