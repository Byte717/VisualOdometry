# Runs on iLab via stdin (no files written there). PAIRS is prepended by run_match.py.
import cv2, numpy as np, json, io, base64, time, sys
ROOT='/common/users/$USER/vo/data/moge_eval/DIODE/val/'
cv2.setNumThreads(4)
sift=cv2.SIFT_create(nfeatures=8000)
cache={}
def feats(p):
    if p not in cache:
        g=cv2.imread(ROOT+p+'/image.jpg', cv2.IMREAD_GRAYSCALE)
        if g is None:
            cache[p]=None
        else:
            kp,des=sift.detectAndCompute(g,None)
            pts=np.array([k.pt for k in kp],np.float32).reshape(-1,2)
            cache[p]=(pts,des,g.shape)
    return cache[p]
bf=cv2.BFMatcher(cv2.NORM_L2)
recs=[]; arrs={}
t0=time.time()
for i,pr in enumerate(PAIRS):
    fa=feats(pr['a']); fb=feats(pr['b'])
    r=dict(pr)
    if fa is None or fb is None:
        r.update(usable=False, why='photo missing'); recs.append(r); continue
    (p1,d1,s1),(p2,d2,s2)=fa,fb
    r['shape']=list(s1); r['nkp']=[len(p1),len(p2)]
    m12=bf.knnMatch(d1,d2,k=2); m21=bf.knnMatch(d2,d1,k=2)
    nn21=np.array([m[0].trainIdx if len(m)>0 else -1 for m in m21])
    ia=[];ib=[]; ia_b=[]; ib_b=[]
    for m in m12:
        if len(m)<2: continue
        a,b=m[0],m[1]
        if a.distance<0.75*b.distance and nn21[a.trainIdx]==a.queryIdx:
            ia.append(a.queryIdx); ib.append(a.trainIdx)
            mb=m21[a.trainIdx]
            if len(mb)>=2 and mb[0].distance<0.75*mb[1].distance:
                ia_b.append(a.queryIdx); ib_b.append(a.trainIdx)
    nm=len(ia); r['matches']=nm; r['matches_ratio_both']=len(ia_b)
    if nm<4:
        r.update(inliers=0, cells=0); recs.append(r); continue
    q1=p1[ia]; q2=p2[ib]
    cv2.setRNGSeed(20261224)
    H,mask=cv2.findHomography(q1,q2,cv2.RANSAC,3.0,maxIters=10000,confidence=0.99999)
    if H is None:
        r.update(inliers=0, cells=0); recs.append(r); continue
    mk=mask.ravel().astype(bool)
    ni=int(mk.sum()); r['inliers']=ni
    cx=np.clip((q1[mk,0]//128).astype(int),0,7); cy=np.clip((q1[mk,1]//128).astype(int),0,5)
    r['cells']=int(len(set(zip(cx.tolist(),cy.tolist()))))
    r['H']=H.ravel().tolist()
    # same for the both-ways-ratio variant (alternative reading)
    if len(ia_b)>=4:
        cv2.setRNGSeed(20261224)
        Hb,mb_=cv2.findHomography(p1[ia_b],p2[ib_b],cv2.RANSAC,3.0,maxIters=10000,confidence=0.99999)
        if Hb is not None:
            mkb=mb_.ravel().astype(bool); r['inliers_b']=int(mkb.sum())
            cxb=np.clip((p1[ia_b][mkb,0]//128).astype(int),0,7); cyb=np.clip((p1[ia_b][mkb,1]//128).astype(int),0,5)
            r['cells_b']=int(len(set(zip(cxb.tolist(),cyb.tolist()))))
    arrs['p%d'%i]=np.concatenate([q1[mk],q2[mk]],1).astype(np.float32)
    recs.append(r)
bio=io.BytesIO(); np.savez_compressed(bio,**arrs)
print('RECS', json.dumps(recs))
print('NPZ', base64.b64encode(bio.getvalue()).decode())
print('TIME', time.time()-t0, 'cv2', cv2.__version__, file=sys.stderr)
