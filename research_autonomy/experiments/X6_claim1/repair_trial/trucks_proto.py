"""Repair trial, trucks: PROTOTYPE. Measures how much lower the lens sits over the road than filed, and how late the photo is. No depth model. Written before the plan of the trial is frozen; NOT the frozen program, not reviewed.
Runs only on the three given-up truck scenes (groups/truck_dropped.txt), whose files lie beside it on ilab3 (claim1/repair/trucks), or on made-up streets.
  paint     laser echo strength against photo brightness on level road points, over key frames: height and time together, no outlines  (class of measurement 1: laser ON photo)
  two       two photos in a row and the filed truck motion: height of the lens above the road; the laser gives only where the road is    (class 2: photo ON photo)
  time      upright laser edges on photo edges (the judge's ob.py and fi.py, taken over unchanged in method)
usage: python trucks_proto.py paint A|B|C left|right [key frames ...]      A 0044384a, B 30b0fa9f, C 23160c4b
       python trucks_proto.py two   A|B|C left|right [key frames ...]
       python trucks_proto.py time  A|B|C left|right [key frames ...]
       python trucks_proto.py made  <number of streets>
Units: height in cm (+ = lens lower than filed), time in ms (+ = photo later than its stamp), turns in degrees, row time in microseconds per published row."""
import json, os, struct, sys, time
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares, minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot, Slerp
cv2.setNumThreads(1)

# ---------------------------------------------------------------- geometry of the open scenes
F_, CX, CY = 640., 960., 520.; ST = {'A': '0044384a', 'B': '30b0fa9f', 'C': '23160c4b'}; J, NAME, CAL = {}, {}, {}


def tables(index='open_index.json', meta='../../fault/trucks/meta/'):
    """index = rows of the three open scenes from the public tables (scene, sample, pose, file name and place in the archive); meta = mounting table"""
    J.update(json.load(open(index))); NAME.update({s['name'][6:14]: s['name'] for s in J['scene']}); s = {x['token']: x['channel'] for x in json.load(open(meta+'sensor.json'))}; CAL.update({s[c['sensor_token']]: c for c in json.load(open(meta+'calibrated_sensor.json'))})
    allowed = {l.split()[0] for l in open('../../repo/research_autonomy/experiments/X6_claim1/groups/truck_dropped.txt') if l.strip()}; assert set(NAME.values()) == allowed, 'not the open scenes'


Q=lambda q: Rot.from_quat([q[1],q[2],q[3],q[0]])
def lzf(b,n):
    o=bytearray(n); i=p=0
    while i<len(b):
        c=b[i]; i+=1
        if c<32: o[p:p+c+1]=b[i:i+c+1]; i+=c+1; p+=c+1
        else:
            L=c>>5
            if L==7: L+=b[i]; i+=1
            r=p-((c&31)<<8)-b[i]-1; i+=1; L+=2
            if r+L<=p: o[p:p+L]=o[r:r+L]
            else:
                for k in range(L): o[p+k]=o[r+k]
            p+=L
    assert p==n; return bytes(o)
def pcd(f):
    b=open(f,'rb').read(); e=b.index(b'DATA'); e=b.index(b'\n',e)+1; H={l.split()[0]:l.split()[1:] for l in b[:e].decode().splitlines() if l.strip()}
    n=int(H['POINTS'][0]); ty=[{'F':'<f','U':'<u','I':'<i'}[t]+s for t,s in zip(H['TYPE'],H['SIZE'])]
    if H['DATA'][0]=='binary_compressed':
        c,u=struct.unpack('<II',b[e:e+8]); d=lzf(b[e+8:e+8+c],u); a={}; k=0
        for f_,t,s in zip(H['FIELDS'],ty,H['SIZE']): a[f_]=np.frombuffer(d,t,n,k).astype(float); k+=n*int(s)
    else: z=np.frombuffer(b,list(zip(H['FIELDS'],ty)),n,e); a={f_:z[f_].astype(float) for f_ in H['FIELDS']}
    return a
class Scene:
    def __init__(s,k):
        s.k=ST.get(k,k); nm=NAME[s.k]; tk=[x['token'] for x in J['scene'] if x['name']==nm][0]; s.sm=sorted((x['timestamp'] for x in J['sample'] if x['scene_token']==tk)); s.t0=s.sm[20]
        P=sorted((p['timestamp'],p['translation'],p['rotation']) for p in J['poses'] if s.sm[0]-6e5<=p['timestamp']<=s.sm[-1]+1.2e6); T=np.array([p[0] for p in P]); u=np.r_[True,np.diff(T)>0]; P=[p for p,q in zip(P,u) if q]
        s.pt=np.array([(p[0]-s.t0)/1000. for p in P]); X=np.array([p[1] for p in P]); s.org=X[len(X)//2]; s.px=X-s.org; s.S=Slerp(s.pt,Rot.from_quat([[p[2][1],p[2][2],p[2][3],p[2][0]] for p in P]))
        s.F={}
        for f in J['files']:
            if f['scene']==nm:
                p='raw/'+'/'.join(f['name'].split('/')[-3:])
                if os.path.exists(p): s.F.setdefault(f['channel'],[]).append(((f['t']-s.t0)/1000.,p,f['kind']))
        for c in s.F: s.F[c].sort()
        s.keys=[i for i in range(40) if any(abs(t-(s.sm[i]-s.t0)/1000.)<60 and k=='samples' for t,_,k in s.F.get('LIDAR_LEFT',[]))]
    def pos(s,t): t=np.atleast_1d(t); return np.stack([np.interp(t,s.pt,s.px[:,k]) for k in range(3)],-1)
    def rot(s,t): return s.S(np.atleast_1d(t))
    def file(s,ch,t,tol=60):
        f=min(s.F[ch],key=lambda x:abs(x[0]-t)); return f if abs(f[0]-t)<tol else None
    def cloud(s,ch,i):
        """world points of laser ch at key frame i, with time (ms) and strength; body of the truck cut away"""
        f=s.file(ch,(s.sm[i]-s.t0)/1000.); a=pcd(f[1]); p=np.stack([a['x'],a['y'],a['z']],1); k=np.isfinite(p).all(1)&(np.linalg.norm(p,axis=1)>.5); p=p[k]; t=(a['timestamp'][k]-s.t0)/1000.; c=CAL[ch]; e=Q(c['rotation']).apply(p)+c['translation']
        body=(e[:,0]<5.9)&(abs(e[:,1])<1.9)&(e[:,2]>.1); e,t,I=e[~body],t[~body],a['intensity'][k][~body]; return dict(w=s.rot(t).apply(e)+s.pos(t),t=t,I=I)
    def speed(s,t): d=(s.pos(t+100)-s.pos(t-100))[0]/.2; return np.linalg.norm(d),np.degrees((s.rot(t-100).inv()*s.rot(t+100)).as_rotvec()[0,2])/.2
class Cam:
    """lens of channel ch: low = metres the lens sits lower than filed, turn = (pitch about right axis, yaw about down axis, roll about ahead) degrees, late ms, row microseconds per row"""
    def __init__(s,ch,late=0.,row=0.,low=0.,turn=(0,0,0),ahead=0.):
        c=CAL[ch]; s.C=Q(c['rotation'])*Rot.from_rotvec(np.radians(turn)); s.c=np.array(c['translation'])-[0,0,low]+np.array([ahead,0,0]); s.late,s.row=late,row
    def when(s,u,v):
        """ms after the photo's middle row. The published photo is a straightened wide lens: rows of the sensor go with the angle, so far from the axis one published row takes less time; row = microseconds per published row at the axis"""
        x,y=(np.asarray(u,float)-CX)/F_,(np.asarray(v,float)-CY)/F_; r=np.hypot(x,y)+1e-9; return s.row/1000.*F_*y*np.arctan(r)/r
    def pose(s,S,stamp,u,v):
        t=stamp+s.late+s.when(u,v); R=S.rot(t); return R,S.pos(t)
    def ray(s,S,stamp,u,v,dR=None):
        R,x=s.pose(S,stamp,u,v); d=np.stack([(u-CX)/F_,(v-CY)/F_,np.ones(len(u))],1); 
        if dR is not None: d=dR.apply(d)
        return x+R.apply(np.repeat(s.c[None],len(u),0)),R.apply(s.C.apply(d))
    def project(s,S,stamp,w,dR=None,it=3):
        v=np.full(len(w),CY); u_=np.full(len(w),CX)
        for _ in range(it if s.row else 1):
            R,x=s.pose(S,stamp,u_,v); q=s.C.inv().apply(R.inv().apply(w-x)-s.c)
            if dR is not None: q=dR.inv().apply(q)
            z=np.where(q[:,2]>.1,q[:,2],np.nan); u=F_*q[:,0]/z+CX; v_=F_*q[:,1]/z+CY; v=np.clip(np.nan_to_num(v_,nan=CY),-600,1600); u_=np.clip(np.nan_to_num(u,nan=CX),-900,2800)
        return u,v_,q[:,2]
class Road:
    """level surface under the laser points of cloud W, in the truck frame at time t; quadratic; `ok` = cells of .5 m with points that lie on it"""
    def __init__(s,S,W,t,ch,far=26.,near=2.):
        s.R=S.rot(t)[0]; s.x=S.pos(t)[0]; e=s.R.inv().apply(W-s.x); y0=CAL[ch]['translation'][1]; s.back='BACK' in ch; s.x0=-20. if s.back else 0.; k=((e[:,0]>-19)&(e[:,0]<4)&(e[:,1]*np.sign(y0)>1.9)&(abs(e[:,1])<12) if s.back else (e[:,0]>5.2+near)&(e[:,0]<5.2+far)&(abs(e[:,1]-y0)<9))&(e[:,2]<1.2)&(e[:,2]>-1.5); e=e[k]; s.o=np.array([-5.,4*np.sign(y0)] if s.back else [14.,y0]); s.valid=False; s.n=0
        if len(e)<400: return
        G=np.random.default_rng(0); A=np.c_[np.ones(len(e)),e[:,:2]-s.o]; w=1/np.maximum(np.hypot(*(e[:,:2]-[5.2,y0]).T),3)**-1.5; best=(0,None)
        for _ in range(300):
            j=G.choice(len(e),3,p=w/w.sum())
            try: a=np.linalg.solve(A[j],e[j,2])
            except np.linalg.LinAlgError: continue
            if np.hypot(*a[1:])>.12: continue
            n=(w*(abs(A@a-e[:,2])<.05)).sum()
            if n>best[0]: best=(n,a)
        if best[1] is None: return
        a=best[1]; q=e[:,:2]-s.o; B=np.c_[A,q[:,0]**2/100,q[:,1]**2/100,q[:,0]*q[:,1]/100]; k=abs(A@a-e[:,2])<.12; b=np.r_[a,0,0,0]
        for tol in (.10,.06,.04,.04): k=abs(B@b-e[:,2])<tol; sw=np.sqrt(w[k]); M=np.r_[B[k]*sw[:,None],np.diag([0,0,0,.3,.3,.3])]; b=np.linalg.lstsq(M,np.r_[e[k,2]*sw,np.zeros(6)],rcond=None)[0]
        s.b=b; r=B@b-e[:,2]; s.rms=np.sqrt(np.mean(r[abs(r)<.04]**2)); c=np.floor((e[:,:2]-[s.x0,0])/.5).astype(int); H={}
        for (i,j),x in zip(map(tuple,c),r): H.setdefault((i,j),[]).append(x)
        s.ok={k for k,x in H.items() if np.mean(np.abs(x)<.035)>.9}; s.bad={k for k,x in H.items() if np.mean(np.abs(x)<.035)<=.9}; s.valid=True; s.n=len(e)
        O=np.zeros((80,80),bool); [O.__setitem__((i,j+40),True) for i,j in s.ok if 0<=i<80 and -40<=j<40]; Bd=np.zeros((80,80),bool); [Bd.__setitem__((i,j+40),True) for i,j in s.bad if 0<=i<80 and -40<=j<40]
        O=cv2.morphologyEx(O.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,3),np.uint8))>0; s.M=O&~(cv2.dilate(Bd.astype(np.uint8),np.ones((3,3),np.uint8))>0)
    def z(s,x,y): p,q=x-s.o[0],y-s.o[1]; b=s.b; p,q=np.clip(np.nan_to_num(p),-60,60),np.clip(np.nan_to_num(q),-60,60); return b[0]+b[1]*p+b[2]*q+(b[3]*p*p+b[4]*q*q+b[5]*p*q)/100
    def hit(s,o,d):
        """world rays on the surface: points in the truck frame at the road's time, and distance factor"""
        o=s.R.inv().apply(o-s.x); d=s.R.inv().apply(d); k=(s.b[0]-o[:,2])/np.where(abs(d[:,2])>1e-6,d[:,2],1e-6)
        for _ in range(8): p=o+k[:,None]*d; k=np.clip(k,-99,99); k=k+(s.z(p[:,0],p[:,1])-p[:,2])/np.where(d[:,2]<-1e-3,d[:,2]-s.b[1]*d[:,0]-s.b[2]*d[:,1],-1e-3)
        k=np.where((d[:,2]<-.01)&(k>0)&(k<60),k,np.nan); return o+k[:,None]*d,k
    def inside(s,p):
        i,j=np.floor((np.nan_to_num(p[:,0],nan=-99)-s.x0)/.5).astype(int),np.floor(np.nan_to_num(p[:,1],nan=-99)/.5).astype(int)+40; g=(i>=0)&(i<80)&(j>=0)&(j<80); o=np.zeros(len(p),bool); o[g]=s.M[i[g],j[g]]; return o
    def world(s,p): return s.R.apply(p)+s.x


# ---------------------------------------------------------------- photo on photo: height above the road
def grey(p): return p if isinstance(p,np.ndarray) else cv2.cvtColor(cv2.imread(p),cv2.COLOR_BGR2GRAY).astype(np.float32)
def road_matches(S,rd,ch,t1,t2,g1,g2,late=0.,row=0.,step=10,far=22.,win=25,low=0.,turn=(0,0,0)):
    """photo 2 is laid on photo 1 over the road surface; what is left over is read patch by patch. Returns pixels in photo 1 and photo 2, weight"""
    H,W=g1.shape; C=Cam(ch,late,row,low,turn); uu,vv=np.meshgrid(np.arange(0,W,4),np.arange(0,H,4)); u,v=uu.ravel().astype(float),vv.ravel().astype(float); o,d=C.ray(S,t1,u,v); p,k=rd.hit(o,d); ok=rd.inside(p)&np.isfinite(k); 
    p2=np.where(np.isfinite(p),p,0); a,b,z=C.project(S,t2,rd.world(p2)); bad=~np.isfinite(k)|~np.isfinite(a)|~np.isfinite(b)
    mu=np.where(bad,-999,a).reshape(uu.shape).astype(np.float32); mv=np.where(bad,-999,b).reshape(uu.shape).astype(np.float32); big=(W,H)
    A=np.float32([[4,0,0],[0,4,0]]); up=lambda m: cv2.warpAffine(m,A,big,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); MU,MV=up(mu),up(mv); I2=cv2.remap(g2,MU,MV,cv2.INTER_CUBIC,borderValue=0)
    M=up((ok&~bad).reshape(uu.shape).astype(np.float32))>.99; M&=(MU>8)&(MV>8)&(MU<W-9)&(MV<H-9); M=cv2.erode(M.astype(np.uint8),np.ones((13,13),np.uint8))>0
    # same strength of light in both: local mean and spread
    n=lambda g:(lambda m:(g-m)/np.sqrt(cv2.GaussianBlur((g-m)**2,(0,0),12)+4))(cv2.GaussianBlur(g,(0,0),12)); a1,a2=n(cv2.GaussianBlur(g1,(0,0),.8)),n(cv2.GaussianBlur(I2,(0,0),.8)); e=lambda a:np.clip(a*40+128,0,255).astype(np.uint8); b1,b2=e(a1),e(a2)
    ys,xs=np.nonzero(M[::step,::step]); q=np.c_[xs,ys].astype(np.float32)*step
    if len(q)<30: return None
    cr=dict(winSize=(win,win),maxLevel=2,criteria=(3,40,.003)); r,s1,_=cv2.calcOpticalFlowPyrLK(b1,b2,q[:,None],None,**cr); f,s2,_=cv2.calcOpticalFlowPyrLK(b2,b1,r,None,**cr); r,f=r[:,0],f[:,0]; h=win//2; g=(s1[:,0]>0)&(s2[:,0]>0)&(np.hypot(*(f-q).T)<.15)&(np.hypot(*(r-q).T)<25)
    gx=cv2.Sobel(b1.astype(np.float32),cv2.CV_32F,1,0,ksize=3)/8; gy=cv2.Sobel(b1.astype(np.float32),cv2.CV_32F,0,1,ksize=3)/8; box=lambda x:cv2.boxFilter(x,-1,(win,win)); Jx,Jy,Jo=box(gx*gx),box(gy*gy),box(gx*gy); ev=.5*(Jx+Jy)-np.sqrt(.25*(Jx-Jy)**2+Jo**2); i=q.astype(int); g&=ev[i[:,1],i[:,0]]>3.
    # likeness of the two patches at the found place
    keep=[]
    for j in np.flatnonzero(g):
        x=cv2.getRectSubPix(b1,(win,win),(float(q[j,0]),float(q[j,1]))).astype(np.float32).ravel(); y=cv2.getRectSubPix(b2,(win,win),(float(r[j,0]),float(r[j,1]))).astype(np.float32).ravel()
        if np.corrcoef(x,y)[0,1]>.75: keep.append(j)
    if len(keep)<30: return None
    q,r=q[keep],r[keep]; s=lambda m:cv2.remap(m,r[:,None,0],r[:,None,1],cv2.INTER_LINEAR)[:,0]; return dict(u1=q[:,0].astype(float),v1=q[:,1].astype(float),u2=s(MU).astype(float),v2=s(MV).astype(float),off=r-q)
def still_matches(g1,g2,S,ch,t1,t2,late,row,M=None):
    """things beside the road, matched freely; used only for how the camera turned and where it was heading"""
    e=lambda g:cv2.createCLAHE(3.,(16,9)).apply(np.clip(g,0,255).astype(np.uint8)); b1,b2=e(g1),e(g2); H,W=b1.shape; m=np.full((H,W),255,np.uint8); m[int(CY+130):]=0; m[:, :6]=0; q=cv2.goodFeaturesToTrack(b1,1500,.004,9,mask=m)
    cr=dict(winSize=(21,21),maxLevel=5,criteria=(3,40,.005)); r,s1,_=cv2.calcOpticalFlowPyrLK(b1,b2,q,None,**cr); f,s2,_=cv2.calcOpticalFlowPyrLK(b2,b1,r,None,**cr); q,r,f=q[:,0],r[:,0],f[:,0]; g=(s1[:,0]>0)&(s2[:,0]>0)&(np.hypot(*(f-q).T)<.3); return q[g].astype(float),r[g].astype(float)
NP=('low','pitch','roll','hp','hy','r1','r2','r3','row')
def fit(S,rd,ch,t1,t2,m,st,late=0.,row=0.,free=NP,use=None,x0=None,speed=1.):
    """unknown: low (cm the lens is lower over the road than filed), pitch and roll (deg, lens against the laser's road), hp, hy (deg, heading of the truck in the lens, up and to the side), r1..r3 (deg, extra turn between the photos).
    Lens frame of photo 1; road as the laser sees it, moved up by `low` and turned by pitch, roll about the lens."""
    C=Cam(ch,late,row); ix=[NP.index(a) for a in free]; u1,v1,u2,v2=(m[a] if use is None else m[a][use] for a in ('u1','v1','u2','v2'))
    # filed relative motion for each pixel pair with its own moments
    def rel(u1,v1,u2,v2,C=C):
        R1,x1=C.pose(S,t1,u1,v1); R2,x2=C.pose(S,t2,u2,v2); A=(R1*C.C); B=(R2*C.C); c1=x1+R1.apply(np.repeat(C.c[None],len(v1),0)); c2=x2+R2.apply(np.repeat(C.c[None],len(v2),0)); return B.inv()*A,A.inv().apply(c2-c1)       # X2 = Rr (X1 - T), T in lens 1
    Rr,T=rel(u1,v1,u2,v2); T=T*speed; D=Cam(ch,late,row+10.); Rr_,T_=rel(u1,v1,u2,v2,D); gR=(Rr_*Rr.inv()).as_rotvec()/10; gT=(T_-T)/10; o_,d_=D.ray(S,t1,u1,v1); d1=np.stack([(u1-CX)/F_,(v1-CY)/F_,np.ones(len(u1))],1); o,d=C.ray(S,t1,u1,v1)
    if st is not None and len(st[0])>20: q,r=st; Rs,Ts=rel(q[:,0],q[:,1],r[:,0],r[:,1]); ds=np.stack([(q[:,0]-CX)/F_,(q[:,1]-CY)/F_,np.ones(len(q))],1); de=np.stack([(r[:,0]-CX)/F_,(r[:,1]-CY)/F_,np.ones(len(r))],1)
    else: ds=None
    Rp=S.rot(t1+late+C.when(u1,v1))*C.C; go=(o_-o)/10
    def split(x): y=np.zeros(9); y[ix]=x; return y
    def f(x,parts=False):
        y=split(x); tilt=Rot.from_rotvec(np.radians([y[1],0,y[2]])); H=Rot.from_rotvec(np.radians([y[3],y[4],0])); dR=Rot.from_rotvec(np.radians(y[5:8]))
        # ray of the true lens, turned by tilt against the filed one, meets the laser's road from a lens `low` lower
        dd=Rp.apply(tilt.apply(d1)); oo=o+go*y[8]-np.array([0,0,1.])*y[0]/100; p,k=rd.hit(oo,dd); X=d1*k[:,None]; X2=dR.apply((Rot.from_rotvec(gR*y[8])*Rr).apply(X-H.apply(T+gT*y[8]))); e=np.stack([F_*X2[:,0]/X2[:,2]+CX-u2,F_*X2[:,1]/X2[:,2]+CY-v2],1); e=np.nan_to_num(e,nan=20.)
        if ds is None: es=np.zeros(0)
        else: a=dR.apply(Rs.apply(ds)); b=dR.apply(Rs.apply(H.apply(Ts))); n=np.cross(a,b); l=np.hypot(n[:,0],n[:,1])/F_+1e-9; es=(n*de).sum(1)/l
        if parts: return e,es
        return np.r_[(e/.25).ravel(),np.minimum(1.,30/np.sqrt(len(es)+1))*es/.5 if len(es) else es,np.array([y[1]/2.,y[2]/2.,y[3]/2.,y[4]/2.,y[5]/.5,y[6]/.5,y[7]/.5,y[8]/60.])]
    s=least_squares(f,np.zeros(len(ix)) if x0 is None else x0,loss='soft_l1',f_scale=1.5,x_scale=np.array([1.,.1,.1,.1,.1,.02,.02,.02,5.])[ix]); e,es=f(s.x,True); J=s.jac; cv=np.linalg.pinv(J.T@J); return dict(zip(free,s.x)),dict(zip(free,np.sqrt(np.diag(cv)))),dict(n=len(e),rms=float(np.sqrt(np.median((e**2).sum(1)))),still=float(np.median(abs(es))) if len(es) else np.nan,e=e)


# ---------------------------------------------------------------- road paint: laser on photo
J0={'A':30.,'B':20.,'C':0.}; PN=('low','late','pitch','roll','yaw','row'); SC=np.array([3.,10.,.1,.2,.1,10.])
def load(k,ch,i,far=18.,S=None):
    S=S or Scene(k); la='LIDAR_LEFT' if 'LEFT' in ch else 'LIDAR_RIGHT'; t=(S.sm[i]-S.t0)/1000.; W=S.cloud(la,i); f1=S.file(ch,t); rd=Road(S,W['w'],f1[0],ch)
    if not rd.valid: return None
    e=rd.R.inv().apply(W['w']-rd.x); lens=np.array(CAL[ch]['translation'])[:2]; D=np.hypot(*(e[:,:2]-lens).T); k_=rd.inside(e)&(abs(e[:,2]-rd.z(e[:,0],e[:,1]))<.05)&(D<far); w=W['w'][k_]; I=np.log(W['I'][k_]+.02); e=e[k_]
    if len(w)<500: return None
    T=cKDTree(e[:,:2]); L=np.array([I[n]-np.median(I[j]) for n,j in enumerate(T.query_ball_point(e[:,:2],1.0))]); L=np.clip(L,*np.quantile(L,(.01,.99))); g=grey(f1[1]); g=np.log(g+5); g=cv2.GaussianBlur(g,(0,0),1.)-cv2.GaussianBlur(g,(0,0),14); TT=np.arange(-95.,141.,5.); c=CAL[ch]; q=Q(c['rotation']).inv(); P=np.stack([S.rot(f1[0]+a).inv().apply(w-S.pos(f1[0]+a)) for a in TT]).astype(np.float32)
    return dict(ch=ch,t=f1[0],P=P,q=q.as_matrix(),c=np.array(c['translation']),L=L,g=g,i=i,V=S.speed(t))
def like(d,x):
    low,late,p,r,y,row=x; n=np.arange(d['P'].shape[1]); M=Rot.from_rotvec(np.radians([p,y,r])).as_matrix().T@d['q']; u=np.full(len(n),CX); v=np.full(len(n),CY); lens=d['c']-[0,0,low/100.]
    for _ in range(2):
        X,Y=(np.clip(u,-900,2800)-CX)/F_,(np.clip(v,-600,1600)-CY)/F_; r_=np.hypot(X,Y)+1e-9; t=np.clip((late+row/1000.*F_*Y*np.arctan(r_)/r_+95.)/5.,0,len(d['P'])-1.001); j=t.astype(int); f=(t-j)[:,None]; e=(d['P'][j,n]*(1-f)+d['P'][j+1,n]*f-lens)@M.T; z=np.where(e[:,2]>.1,e[:,2],np.nan); u=np.nan_to_num(F_*e[:,0]/z+CX,nan=-999); v=np.nan_to_num(F_*e[:,1]/z+CY,nan=-999)
    ok=(u>10)&(v>10)&(u<d['g'].shape[1]-11)&(v<d['g'].shape[0]-11)
    if ok.sum()<250: return np.nan
    a=cv2.remap(d['g'],u[ok].astype(np.float32)[:,None],v[ok].astype(np.float32)[:,None],cv2.INTER_LINEAR)[:,0]; b=d['L'][ok]; a=a-a.mean(); b=b-b.mean(); return np.arctanh((a@b)/np.sqrt((a@a)*(b@b)+1e-12))
def best(L,free,x0,wide=3.):
    ix=[PN.index(a) for a in free]
    def f(q):
        x=np.array(x0,float); x[ix]+=np.asarray(q)*SC[ix]; return -np.nansum([like(d,x) for d in L])/len(L)+.002*np.sum((np.asarray(q)/wide)**4)
    s=None
    for a in (0,-1.5,1.5):
        q0=np.zeros(len(ix)); q0[0]=a; r=minimize(f,q0,method='Powell',options=dict(xtol=.01,ftol=1e-5,maxiter=8)); s=r if s is None or r.fun<s.fun else s
    x=np.array(x0,float); x[ix]+=np.atleast_1d(s.x)*SC[ix]; return x,-s.fun


# ---------------------------------------------------------------- upright edges: time (method of fault_hunt/trucks_judge.md)
def matrix(q): return Q(q).as_matrix()
class OneFrame:
    """one key frame (scene, number) in the form that the judge's edge code expects"""
    def __init__(s,ki):
        k,i=ki; m=Scene(k); s.t0=m.sm[i]; t=(m.sm[i]-m.t0)/1000.; s.ch={}
        for c in m.F: f=min((x for x in m.F[c] if x[2]=='samples'),key=lambda x:abs(x[0]-t)); q=CAL[c]; s.ch[c]=dict(file=f[1],t=int(round(f[0]*1000))+m.t0,R=matrix(q['rotation']),T=np.array(q['translation']),K=np.array(q['camera_intrinsic'] or np.eye(3),float),wh=(1980,943))
        w=abs(m.pt-t)<1300; s.pt=m.pt[w]-t; s.px=m.px[w]-m.px[w][w.sum()//2]; q=m.rot(m.pt[w]).as_quat()[:,[3,0,1,2]].copy()
        for j in range(1,len(q)): q[j]*=1 if q[j]@q[j-1]>=0 else -1
        s.pq=q
    def pose(s,t):
        """rotation(n,3,3), place at t (ms from the sample stamp); linear between neighbours"""
        t=np.atleast_1d(np.asarray(t,float)); x=np.stack([np.interp(t,s.pt,s.px[:,k]) for k in range(3)],-1); q=np.stack([np.interp(t,s.pt,s.pq[:,k]) for k in range(4)],-1); q/=np.linalg.norm(q,axis=1)[:,None]; w,a,b,c=q.T
        R=np.stack([1-2*(b*b+c*c),2*(a*b-w*c),2*(a*c+w*b),2*(a*b+w*c),1-2*(a*a+c*c),2*(b*c-w*a),2*(a*c-w*b),2*(b*c+w*a),1-2*(a*a+b*b)],-1).reshape(-1,3,3); return R,x
    def cloud(s,l):
        """points in the world, time in ms from sample stamp, intensity, sensor-frame points"""
        c=s.ch[l]; a=pcd(c['file']); p=np.stack([a['x'],a['y'],a['z']],1); k=np.isfinite(p).all(1)&(np.linalg.norm(p,axis=1)>.3); p=p[k]; t=(a['timestamp'][k]-s.t0)/1000.; R,x=s.pose(t); e=p@c['R'].T+c['T']; w=np.einsum('nij,nj->ni',R,e)+x; o=np.einsum('nij,j->ni',R,c['T'])+x
        return dict(w=w,t=t,I=a.get('intensity',np.zeros(len(k)))[k],p=p,o=o,e=e)
    def project(s,w,cam,dt=0.,turn=(0,0,0),shift=(0,0,0),tw=0.,row_us=0.,it=3):
        """world points into the raw photo taken dt ms after its stamp; turn (rad) and shift (m) in camera axes; row_us: rolling shutter around the photo's row cy; returns u,v,z"""
        c=s.ch[cam]; t=(c['t']-s.t0)/1000.+dt; t=np.full(len(w),t) if np.ndim(t)==0 else t; v=None
        a=np.array(turn,float); th=np.linalg.norm(a); k=a/th if th>0 else a; S=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]); D=np.eye(3)+np.sin(th)*S+(1-np.cos(th))*S@S
        for i in range(it if row_us else 1):
            tt=t if v is None else t+(v-c['K'][1,2])*row_us/1000.; R,x=s.pose(tt); e=np.einsum('nji,nj->ni',R,w-x); q=(e-c['T'])@c['R']; q=q@D.T+np.array(shift); z=q[:,2]; zz=np.where(z>.1,z,np.nan); u=c['K'][0,0]*q[:,0]/zz+c['K'][0,2]; v=c['K'][1,1]*q[:,1]/zz+c['K'][1,2]; v=np.where(np.isfinite(v),v,c['K'][1,2])
        return u,v,z
def edges(s,l,kmin=1.12):
    c=s.cloud(l); p=c['p']; r=np.linalg.norm(p,axis=1); el=np.degrees(np.arcsin(p[:,2]/r)); az=np.degrees(np.arctan2(p[:,1],p[:,0]))
    # rings: sort elevations, cut at gaps
    o=np.argsort(el); e=el[o]; h=np.histogram(el,np.arange(-30,20,.02)); ring=np.zeros(len(el),int)
    g=np.flatnonzero(np.diff(e)>.03); ring[o]=np.searchsorted(g,np.arange(len(o)),'left')
    E=[]
    for k in np.unique(ring):
        i=np.flatnonzero(ring==k)
        if len(i)<20: continue
        i=i[np.argsort(c['t'][i])]; a=np.unwrap(np.radians(az[i])); st=np.median(abs(np.diff(a))); rr=r[i]; d=abs(np.diff(a))
        for j in range(1,len(i)-2):
            gap=d[j]; ra=rr[j+1]/rr[j]
            if gap<2.5*st and (ra>kmin or ra<1/kmin) or gap>=4*st:
                # near point and direction of travel
                for near,far,q in ((j,j+1,1),(j+1,j,-1)):
                    if gap<2.5*st and rr[near]>rr[far]: continue
                    nb=near-q
                    if abs(rr[nb]/rr[near]-1)>.04 or not .3<abs(a[nb]-a[near])/st<1.7: continue     # the near thing holds two returns
                    ii=i[near]; f=.5*(a[near]-a[nb]); 
                    E.append((ii,k,np.degrees(f),q, rr[far]/rr[near] if gap<2.5*st else 9.))
    E=np.array(E); ii=E[:,0].astype(int); an=np.radians(E[:,2]); q=p[ii]; q=np.stack([q[:,0]*np.cos(an)-q[:,1]*np.sin(an),q[:,0]*np.sin(an)+q[:,1]*np.cos(an),q[:,2]],1)
    R,x=s.pose(c['t'][ii]); C=s.ch[l]; w=np.einsum('nij,nj->ni',R,q@C['R'].T+C['T'])+x
    side=np.where(E[:,3]*1.>0,1,-1)
    return dict(w=w,wn=c['w'][ii],t=c['t'][ii],ring=E[:,1].astype(int),r=r[ii],jump=E[:,4],ii=ii,el=el[ii]),c
def things(s,cam,l,minr=4):
    E,c=edges(s,l); u,v,z=s.project(E['w'],cam); W,H=s.ch[cam]['wh']; k=np.isfinite(u)&(z>1.5)&(u>20)&(u<W-20)&(v>5)&(v<H-5)
    E={a:b[k] for a,b in E.items()}; u,v,z=u[k],v[k],z[k]
    # side: does the near thing lie left (-1) or right (+1) of the edge in the photo? neighbour toward inside
    un,_,_=s.project(E['wn'],cam); E['side']=np.sign(u-un).astype(int); n=len(u); I,J=[],[]
    for a in range(n):
        m=np.flatnonzero((abs(u-u[a])<1.2+.12*abs(v-v[a]))&(abs(v-v[a])<22+900/z[a])&(abs(z/z[a]-1)<.04)&(E['ring']!=E['ring'][a])&(E['side']==E['side'][a])); I+=[a]*len(m); J+=m.tolist()
    return E,u,v,z,I,J,c
DS=np.arange(-60,60.01,.25)
def measure(k,cam,l,minr=4,dt=0.,sig=1.0,im=None):
    """list of things: median u,v,z, members, score curve over sideways offset D"""
    s=OneFrame(k); s.ch[cam]['t']+=dt*1000; E,u,v,z,I,J,c=things(s,cam,l); n=len(u); lab=connected_components(coo_matrix((np.ones(len(I)),(I,J)),(n,n)),False)[1]
    if im is None: im=cv2.imread(s.ch[cam]['file'])
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),sig); gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)/8; gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)/8
    m=np.sqrt(cv2.GaussianBlur(gx*gx+gy*gy,(0,0),12))+1.5; N=gx/m; O=[]
    for q in range(lab.max()+1):
        i=np.flatnonzero(lab==q)
        if len(np.unique(E['ring'][i]))<minr or np.ptp(v[i])<6: continue
        U=u[i][:,None]+DS[None]; V=np.repeat(v[i][:,None],len(DS),1); S=cv2.remap(N,U.astype(np.float32),V.astype(np.float32),cv2.INTER_LINEAR,borderValue=0)
        S=np.clip(S,-3,3); c_=S.mean(0)*np.sqrt(len(i)); O.append(dict(k=k,cam=cam,i=i,u=np.median(u[i]),v=np.median(v[i]),z=np.median(z[i]),side=int(E['side'][i][0]),rings=len(np.unique(E['ring'][i])),span=np.ptp(v[i]),w=E['w'][i],t=E['t'][i],uu=u[i],vv=v[i],S=S,c=c_))
    return s,O
TG=np.arange(-120,161,4.)
def prep(k,cam,l,fake=0.,im=None,minr=4,soft=.6):
    s,o=measure(k,cam,l,dt=fake,im=im,minr=minr)
    for x in o:
        z=x['c']/np.sqrt(np.mean(x['c']**2)); e=soft*.5*np.minimum(z*z,16); p=np.exp(e-e.max()); x['p']=p/p.sum()/(DS[1]-DS[0]); x['fake']=fake
        f=lambda **a: float(np.median(s.project(x['w'],cam,**a)[0]-x['uu'])); x['T']=np.array([f(dt=t) for t in TG]); e=np.radians(.1)
        x['yaw'],x['pit'],x['rol']=(f(turn=tuple(e*np.eye(3)[j]))/.1 for j in (1,0,2)); x['X'],x['Y'],x['Z']=(f(shift=tuple(.02*np.eye(3)[j]))/2 for j in range(3))   # px per degree, px per cm
        x['row']=x['T']*0+ (x['v']-520)   # rows from the photo's axis
    return o
def off(x,dt,w=0.,row=0.,g=None):
    d=np.interp(dt+row*x['row'][0]/1000.,TG,x['T'])+w*x['side']
    if g is not None: d+=g[0]*x['yaw']+g[1]*x['pit']+g[2]*x['rol']+(g[3]*x['X']+g[4]*x['Y']+g[5]*x['Z'] if len(g)>3 else 0)
    return d
EPS=.5; WD=DS[-1]-DS[0]
def ll(x,d): 
    p=np.interp(d,DS,x['p'],left=1/WD,right=1/WD); return np.log(EPS+(1-EPS)*p*WD)


# ---------------------------------------------------------------- made-up streets on the real drives and laser rays
def tex(G,n=1024):
    a=np.zeros((n,n),np.float32)
    for s,w in ((1.2,.5),(4,.5),(16,.6)): b=gaussian_filter(G.normal(0,1,(n,n)).astype(np.float32),s,mode='wrap'); a+=w*b/b.std()
    return a/a.std()
class Made(Scene):
    def __init__(s,k,seed):
        super().__init__(k); s.G=G=np.random.default_rng(seed); s.T1,s.T2=tex(G),tex(G); s.true=dict(low=G.uniform(-3,9),late=G.uniform(-15,45),pitch=G.normal(0,.04),roll=G.normal(0,.05),yaw=G.normal(0,.05),row=38.); s.scale=1+G.normal(0,.001); s.world={}; s.paint=G.uniform(.4,1.)
        s.jit={}; s.a=G.uniform(.2,.6)     # share of the asphalt pattern that laser and photo have in common
    def ref(s,i):
        if i not in s.world: G=s.G; y=G.uniform(1.4,2.2); s.world[i]=dict(t=(s.sm[i]-s.t0)/1000.,z=G.normal(0,.05),b=G.normal(0,.012),c=G.normal(0,.02),h=G.normal(0,.03),L=[y,y-3.6,y+3.4],ph=G.uniform(0,9),amp=G.uniform(0,.008),w=G.uniform(5,9),cross=G.uniform(8,22) if G.random()<.25 else None)
        return s.world[i]
    def ground(s,i,x,y): r=s.ref(i); return r['z']+r['b']*(x-8)+r['c']*y+r['amp']*np.sin(2*np.pi*x/r['w'])
    def colour(s,i,x,y,which):
        r=s.ref(i); X,Y=x+r['h']*y,y-r['h']*x; p=np.zeros(len(x),np.float32)
        for j,l in enumerate(r['L']): on=(abs(Y-l)<.07)&((((X+r['ph'])%9)<3.) if j else True); p[on]=1
        if r['cross']: p[(abs(X-r['cross'])<1.5)&((Y%1.)<.5)&(abs(Y)<5)]=1
        t=lambda T: T[(np.floor(y/.02).astype(int))%1024,(np.floor(x/.02).astype(int))%1024]; own=s.T2 if which=='photo' else np.roll(s.T2,(511,333),(0,1)); return s.paint*2.2*p+.30*(s.a*t(s.T1)+(1-s.a**2)**.5*t(own))
    def onroad(s,i,o,d):
        r=s.ref(i); R=s.rot(r['t'])[0]; X=s.pos(r['t'])[0]; o=R.inv().apply(o-X); d=R.inv().apply(d); k=(-o[:,2]+r['z'])/np.minimum(d[:,2],-1e-4)
        for _ in range(6): p=o+k[:,None]*d; k=k+(s.ground(i,p[:,0],p[:,1])-p[:,2])/np.minimum(d[:,2],-1e-4)
        k=np.where((d[:,2]<-.02)&(k>0),k,np.nan); return o+k[:,None]*d,k,R,X
    def cloud(s,ch,i):
        W=super().cloud(ch,i); c=CAL[ch]; o=s.rot(W['t']).apply(np.repeat(np.array(c['translation'])[None],len(W['t']),0))+s.pos(W['t']); d=W['w']-o; d/=np.linalg.norm(d,axis=1)[:,None]; p,k,R,X=s.onroad(i,o,d); g=np.isfinite(k)&(k<40); p,k,d,o=p[g],k[g],d[g],o[g]; I=s.colour(i,p[:,0],p[:,1],'laser'); k=k+s.G.normal(0,.012,len(k)); return dict(w=o+k[:,None]*d,t=W['t'][g],I=np.exp(I))
    def shot(s,ch,i,stamp,move=(0,0,0),turn=(0,0,0)):
        t=s.true; C=Cam(ch,t['late']+s.G.normal(0,.5),t['row'],t['low']/100.,(t['pitch'],t['yaw'],t['roll'])); J=s.jit.setdefault((ch,i),s.G.normal(0,[.06,.04,.08])); C.C=C.C*Rot.from_rotvec(np.radians(J))*Rot.from_rotvec(np.radians(turn)); C.c=C.c+np.array(move); H,W=943,1980; q=2; u,v=np.meshgrid(np.arange(0,W,q),np.arange(400,H,q)); u,v=u.ravel().astype(float),v.ravel().astype(float); o,d=C.ray(s,stamp,(u-CX)*s.scale+CX,(v-CY)*s.scale+CY); p,k,_,_=s.onroad(i,o,d); g=np.isfinite(k)&(k<60); a=np.zeros(len(u),np.float32); f=np.zeros(len(u),np.float32)
        for j in range(4): e=s.G.uniform(-.5,.5,(2,)); x=p[g]; fp=k[g]*q/640.; a[g]+=s.colour(i,x[:,0]+e[0]*fp*np.minimum(k[g]/2,8),x[:,1]+e[1]*fp,'photo')/4
        a[~g]=.5; im=np.full((H,W),90.,np.float32); im[400:]=cv2.resize(90*np.exp(.35*a.reshape(-1,W//q)),(W,H-400),interpolation=cv2.INTER_LINEAR); return cv2.GaussianBlur(im,(0,0),.7)+s.G.normal(0,1.5,(H,W)).astype(np.float32)

NM = {'left': 'CAMERA_LEFT_FRONT', 'right': 'CAMERA_RIGHT_FRONT'}


def paint(k, ch, ids, S=None, x0=None):
    """frozen in the trial: far 18 m, row time 40, starts 0 and 30 ms, free = height and time; a key frame with likeness under .3 at the answer does not count"""
    L = [d for d in (load(k, ch, i, S=S) for i in ids) if d is not None]; L = [d for d in L if np.isfinite(like(d, [3., 10., 0, 0, 0, 40.]))]
    if len(L) < 2: return None
    b = max((best(L, ('low', 'late'), [3., t, 0, 0, 0, 40.]) for t in (0., 30.)), key=lambda r: r[1]); L2 = [d for d in L if like(d, b[0]) > .3]; b = best(L2, ('low', 'late'), b[0]) if 2 <= len(L2) < len(L) else b
    return dict(height=b[0][0], time=b[0][1], likeness=b[1], frames=len(L2), filed=float(np.nanmean([like(d, [0, 0, 0, 0, 0, 40.]) for d in L])))


def two_photos(k, ch, ids, late, row=40., S=None, shots=None):
    S = S or Scene(k); O = []
    for i in ids:
        t = (S.sm[i]-S.t0)/1000.; W = S.cloud('LIDAR_LEFT' if 'LEFT' in ch else 'LIDAR_RIGHT', i); a = S.file(ch, t); rd = Road(S, W['w'], a[0]+late, ch)
        for b in [f for f in S.F[ch] if a[0]+20 < f[0] < a[0]+700][:2] if rd.valid else ():
            m = road_matches(S, rd, ch, a[0], b[0], grey(a[1]), grey(b[1]), late, row)
            if m is None: continue
            x, e, q = fit(S, rd, ch, a[0], b[0], m, None, late, row, NP[:8])
            if q['n'] >= 200 and e['low'] < 1.5: O.append((x['low'], x['pitch'], x['roll']))
    O = np.array(O); return dict(height=float(np.median(O[:, 0])), pitch=float(np.median(O[:, 1])), roll=float(np.median(O[:, 2])), pairs=len(O), scatter=float(1.4826*np.median(abs(O[:, 0]-np.median(O[:, 0]))))) if len(O) else None


def edge_time(k, ch, ids):
    """time that puts the most upright laser edges on photo edges; the edge width w is free"""
    ts, C = np.arange(-80, 101, 1.), 0
    for i in ids: C = C+sum(np.array([[ll(x, np.interp(t, TG, x['T'])+w*x['side']) for t in ts] for w in np.arange(-2, 1.1, .5)]) for x in prep((k, i), ch, 'LIDAR_LEFT' if 'LEFT' in ch else 'LIDAR_RIGHT'))
    c = C.max(0); j = int(c.argmax()); return dict(time=ts[j], ahead_of_next=float(c[j]-c[abs(ts-ts[j]) > 15].max()))


def main(argc: int, *argv: str) -> int:
    if argc < 3: print(__doc__); return 2
    tables()
    if argv[1] == 'made':
        for n in range(int(argv[2])):
            k = 'ABC'[n % 3]; S = Made(k, 100+n); ids = np.random.default_rng(n).choice(np.arange(2, 40, 3), 5, replace=False); o = []
            for ch in NM.values():
                keep = list(S.F[ch]); S.F[ch] = [(f[0], S.shot(ch, i, f[0]), 'samples') for i in ids for f in [S.file(ch, (S.sm[i]-S.t0)/1000.)]]; o.append(paint(k, ch, ids, S)); S.F[ch] = keep
            print(k, 'true height %.1f time %.1f' % (S.true['low'], S.true['late']), '| found', [(round(x['height'], 1), round(x['time'], 1), round(x['likeness'], 2)) if x else None for x in o], flush=True)
        return 0
    k, ch = argv[2], NM[argv[3]]; ids = [int(x) for x in argv[4:]] or list(range(2, 40, 3)); print(argv[1], ST[k], ch, {'paint': lambda: paint(k, ch, ids), 'two': lambda: two_photos(k, ch, ids, 0.), 'time': lambda: edge_time(k, ch, ids)}[argv[1]]()); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
