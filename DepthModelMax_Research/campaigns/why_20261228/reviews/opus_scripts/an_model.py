import numpy as np
q=(np.arange(1,400)-.5)/399
L=np.where(q<.5,np.log(2*q),-np.log(2*(1-q)))   # unit Laplace quantiles
G=np.linspace(.002,.8,800); T=np.array([np.abs(np.exp(g*L)-1).mean() for g in G])
def fit(s): return np.interp(s,T,G)
def raw(b,s): return np.abs(np.exp(s[:,None]+b[:,None]*L)-1).mean(1)
def sharepos(b,s): return ((s[:,None]+b[:,None]*L)>0).mean(1)
