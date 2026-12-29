import pandas as pd,numpy as np
from an_model import *
f=lambda r:pd.read_csv(f'analysis/{r}__long.csv')
a,b=f('detail_depth'),f('moge_s'); k=(a.split=='arkit_dev').values
A,s=fit(a.scaled.values),a.size_log.values; dev=lambda v:round(.5*v[k].mean()+.5*v[~k].mean(),3)
Bm=fit(b.scaled.values); t=b.size_log.values
print('base',dev(raw(A,s)))
for q in (.95,.9,.85,.8,.71): print('shape error x',q,dev(raw(fit(a.scaled.values*q),s)))
for q in (.9,.8,.75,.7): print('size x',q,'our shape',dev(raw(A,s*q)),'MoGe shape',dev(raw(Bm,s*q)),'shape x.85',dev(raw(fit(a.scaled.values*.85),s*q)))
print('MoGe shape our size',dev(raw(Bm,s)),'our shape MoGe size',dev(raw(A,t)),'moge',dev(raw(Bm,t)))
rng=np.random.default_rng(0); z=np.exp(rng.uniform(np.log(.8),np.log(1.25),100000)); c=np.where(z<1,1-z*z,0)
print('padded photos',(z<1).mean().round(2),'mean border share among them',c[z<1].mean().round(3))
