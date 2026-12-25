# toy: per-pixel best answer when the edge place is uncertain (normal, sd s px); two losses; true lean of the best map
import random,math,statistics as st
N=st.NormalDist()
def lean(R,s,loss):
    # pixel at x: near if edge e > x, e~N(0,s). pick near if exp. cost lower
    f=(lambda p,t:abs(p-t)/t) if loss=='rel' else (lambda p,t:abs(math.log(p/t)))
    grid=[math.exp(math.log(R)*i/60) for i in range(61)]
    x=-8*s; last=None
    while x<8*s:
        pn=1-N.cdf(x/s); best=min(grid,key=lambda p:pn*f(p,1)+(1-pn)*f(p,R))
        if best>math.sqrt(R): return x
        x+=.01
for R in (1.54,2.36,4.57):
    print(R,'rel',round(lean(R,1,'rel'),2),'log',round(lean(R,1,'log'),2),'formula',round(N.inv_cdf(R/(1+R)),2))
for R,d,h in ((1.54,.127,.100),(2.36,.245,.206),(4.57,.498,.436)):
    q=N.inv_cdf(R/(1+R)); print('implied s from measured difference: log midpoint %.2f, 1/depth midpoint %.2f'%(d/q,h/q))
