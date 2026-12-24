"""(1) s, r, gain along published size series, seven exposed sets, no camera. (2) Stop rule after 1/4 of a run. (3) Power of the 2x2 'floor' test on the dev half."""
import sys, json
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z, x8_stop as S
R='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
def main(argc,*argv):
    E4=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']; rng=np.random.default_rng(0)
    print('1.',{m:tuple(float(round(x,2)) for x in S.one({f:v for f,v in Z.load(E4+[m]).items() if f in Z.SETS})) for m in('moge2_vits','moge2_vitb','moge2','depthpro2_s','depthpro2_b','depthpro2','depthpro2_h')})
    F=[]
    for b in(0,1,2):
        v=[d['stop']['macro'] for d in map(json.loads,open(R+f'results/r4_C1/runs/b{b}/log.jsonl')) if 'stop' in d]; F.append([(v[0]-x)/(v[0]-min(v)) for x in v])
    F=np.array(F); print('2. share of the whole home gain reached after 10..100% of the steps, lowest seed',np.round(F.min(0)[1:],2),'mean',np.round(F.mean(0)[1:],2))
    N=200000
    for g0 in(-3,0):
        for G in(-2,0,2,5,8,10):
            for part,lo,hi,c in((.25,.70,.90,.80),(.5,.82,.97,.90)):
                ph=rng.uniform(lo,hi,N)
                if part==.25: dev=rng.normal(0,2.2,N); st=g0+dev+rng.normal(0,.7,N)
                now=g0+ph*(G-g0)+dev+rng.normal(0,1.,N); proj=st+(now-st)/c
                if part==.25: A=proj
                else: print('   frozen gain %+d, true final %+3d: P(stop) after 1/4 (projected <2) %.2f, after 1/2 (projected <3) %.2f, either %.2f'%(g0,G,(A<2).mean(),(proj<3).mean(),((A<2)|(proj<3)).mean()))
    n=dict(NYU=25,KITTI=20,ETH3D=5,iBims=30,DDAD=25,DIODE=30,HAMMER=4,ZEDD=30,RELLIS=27,FIORD=2); fam=np.repeat(np.arange(10),list(n.values())); w=1/np.bincount(fam)[fam]/10; T=len(fam); print('3. sites',T)
    def cov(a,b,w):
        W=np.bincount(fam,w,10); W=np.where(W>0,W,1); a=a-(np.bincount(fam,w*a,10)/W)[fam]; b=b-(np.bincount(fam,w*b,10)/W)[fam]; return (w*a*b).sum()
    def floor(H,w):
        s=lambda i,j:np.mean([cov(H[i][a],H[j][b],w) for a in range(3) for b in range(3) if i!=j or a!=b]); c={i:s(i,i) for i in H}; r=lambda i,j:s(i,j)/np.sqrt(max(c[i],1e-6)*max(c[j],1e-6))
        return np.array([(r((0,0),(1,1))+r((0,1),(1,0)))/2,(r((0,0),(0,1))+r((1,0),(1,1)))/2,(r((0,0),(1,0))+r((0,1),(1,1)))/2])
    for ph,tr,so in((.6,.2,.2),(.5,.25,.25),(.3,.35,.35),(.15,.425,.425)):
        O=[]
        for _ in range(60):
            z=lambda k:rng.normal(size=T)*np.sqrt(k)*.16; P=z(ph); t=[z(tr) for _ in 'ab']; q=[z(so) for _ in 'ab']; H={(i,j):[P+t[i]+q[j]+rng.normal(size=T)*.06 for _ in range(3)] for i in(0,1) for j in(0,1)}
            x=floor(H,w); B=[]
            for _ in range(60):
                m=np.concatenate([np.bincount(rng.integers(0,k,k),minlength=k) for k in n.values()]); B.append(floor(H,w*m)[0])
            O.append([*x,*np.percentile(B,[2.5,97.5])])
        O=np.array(O); print('   true shares photo %.2f trunk %.2f sources %.2f: found floor %.2f (sd %.2f), same trunk %.2f, same sources %.2f | interval half width %.2f | P(low end>=.35) %.2f P(high end<=.50) %.2f'%(ph,tr,so,O[:,0].mean(),O[:,0].std(),O[:,1].mean(),O[:,2].mean(),((O[:,4]-O[:,3])/2).mean(),(O[:,3]>=.35).mean(),(O[:,4]<=.5).mean()))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
