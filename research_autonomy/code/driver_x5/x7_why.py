"""Why do the two lines share nothing on KITTI and RELLIS-3D? Per set and place: offsets, sharing in total (c), place by place (cp), by rank; with and without MoGe-2; with the true camera (size part) and for the lens part (error without camera minus error with camera)."""
import gzip, json, sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z
rng=np.random.default_rng(3)
def places(g,E): n=np.bincount(g); return np.stack([np.bincount(g,E[:,j])/n for j in range(E.shape[1])],1)
rk=lambda x:np.argsort(np.argsort(x)).astype(float)
def st(a,b):
    v=(a@a+b@b)/2; A,B=a-a.mean(),b-b.mean(); return 2*0+a@b/v, A@B/((A@A+B@B)/2), np.corrcoef(rk(a),rk(b))[0,1], len(a)*a.mean()*b.mean()/v
def ci(a,b):
    o=np.array([st(a[i],b[i]) for i in rng.integers(len(a),size=(500,len(a)))]); return np.nanpercentile(o,[2.5,97.5],axis=0)
def load():
    U=Z.load(); K=Z.load([m+'_withK' for m in Z.M])
    out={f:(U[f][0],U[f][1],K[f][1]) for f in Z.SETS}
    for f,z in(('ZEDD','zedd'),('RELLIS-3D','rellis'),('FIORD','fiord')):
        R={}
        for l in gzip.open(Z.B+f'experiments/R2/gate1_records/{z}.jsonl.gz','rt'):
            r=json.loads(l); m=r['arm'][:-2]
            if m in Z.M: R.setdefault(r['id'],{'s':r['scene']})[r['arm']]=r['e_med']
        v=[r for r in R.values() if len(r)==11]; out[f]=(np.unique([r['s'] for r in v],return_inverse=True)[1],*(np.array([[r[m+x] for m in Z.M] for r in v]) for x in('/U','/K')))
    return out
def main(argc,*argv):
    for f,(g,U,K) in load().items():
        assert len(U)==len(K)==len(g); u,k=places(g,U),places(g,K); l=u-k; n=len(u)
        print('\n%s, %d places. offsets no camera'%(f,n),dict(zip(Z.SH,np.round(u.mean(0),2))),'| true camera',dict(zip(Z.SH,np.round(k.mean(0),2))))
        for lab,x in(('no camera',u),('true camera (size part)',k),('lens part',l)):
            for t,M in(('',[0,1,2]),(' without MoGe-2',[1,2])):
                a,b=x[:,M].mean(1),x[:,[3,4]].mean(1); s=st(a,b); q=ci(a,b) if n>=10 else np.full((2,4),np.nan)
                print('  %-24s%-16s line offsets %+.3f %+.3f | c %+.2f [%+.2f, %+.2f] = offsets %+.2f + places %+.2f | c_place %+.2f [%+.2f, %+.2f] rank %+.2f | rms %.3f %.3f, place part %.3f %.3f'%(lab,t,a.mean(),b.mean(),s[0],*q[:,0],s[3],s[0]-s[3],s[1],*q[:,1],s[2],np.sqrt((a*a).mean()),np.sqrt((b*b).mean()),a.std(),b.std()))
        r=[np.corrcoef(k[:,j],l[:,j])[0,1] for j in range(5)]; print('  inside a model, place correlation of size part with lens part:',dict(zip(Z.SH,np.round(r,2))))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
