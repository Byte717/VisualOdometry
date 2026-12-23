import math, sys, statistics as st
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x5_c1 as C, x5_c1b as Q
def r(v): w=[d['w'] for d in v]; x=[-d['old'] for d in v]; a=[d['a'] for d in v]; return C.wc(x,a,w)/math.sqrt(C.wc(x,x,w)*C.wc(a,a,w))
h={f:r(Q.home(f)) for f in Q.HOME}; o={f:r(C.load(f)) for f in C.SETS+C.FR}
print('home',{k:'%.2f'%v for k,v in h.items()},'mean r2 %.2f'%st.fmean(v*v for v in h.values())); print('away',{k:'%.2f'%v for k,v in o.items()},'mean r %.2f'%st.fmean(o.values()))
