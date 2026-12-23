"""The bound now in code/x6_truth.py (value^2 / 5% point of redraws * n/(n-1)), but with places drawn, not scenes."""
from marks import *
wd=dict(WORLDS); u=np.full(26,1/26); w=redraw(); w26=K26/26; w125=K125/125
def new(Y,M,uu,W_,n):
    q=Y@uu; m=M@uu; qb=Y@W_.T; mb=M@W_.T; o=[]
    for th,b in ((q,qb),(np.maximum(q-m*m,0),np.maximum(qb-mb**2,0))): o.append(np.sqrt(th)**2/np.quantile(np.sqrt(b),.05,axis=1)*n/(n-1))
    return o
print('cover, mean size: total | place. New code bound with 26 places drawn ; larger of it and the bell-shaped bound ; new code bound with 125 scenes drawn (as the code does now)')
for n in wd:
    e=make(2000,**wd[n]); x=e[:,:na]; Y,M=(x*x)@G26,x@G26; b=bounds(Y,M,u); t=truth(e); A1=new(Y,M,u,w26,26); A2=new(x*x,x,np.full(125,1/125),w125,125); f=lambda z,p:'%.2f %.2fx'%((z>=t[p]).mean(),(z/t[p]).mean())
    print('  %-36s'%n,f(A1[0],'total'),'|',f(A1[1],'place'),' ; ',f(np.maximum(A1[0],b['total']['chi']),'total'),'|',f(np.maximum(A1[1],b['place']['chi']),'place'),' ; ',f(A2[0],'total'),'|',f(A2[1],'place'))
print('M1 M3 with the new bound (places) for sharing .5 / .6, spread .10, tau .02 / .03')
for c in (.5,.6):
    for T in (.02,.03):
        r=[]
        for n in ('every scene on its own','grows with speed (half), alike .5','8% bad places, 4x'):
            e=make(1000,**wd[n]); x=e[:,:na]; k=T/truth(e)['total']; A1=new((x*x)@G26,x@G26,u,w26,26); d=e[:,na+nh:]*k[:,None]; s=g.standard_normal((1000,78)); a,b=[.1*(np.sqrt(c)*s+np.sqrt(1-c)*g.standard_normal((1000,78)))+d for _ in (0,1)]; m1,m3=marks(a,b,A1[0]*k,A1[1]*k,w); r.append('%.2f %.2f (%.3f)'%(m1.mean(),m3.mean(),(A1[1]*k).mean()))
        print('  sharing %.1f tau %.2f'%(c,T),' | '.join(r))
