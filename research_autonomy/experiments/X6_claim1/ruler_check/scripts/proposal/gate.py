"""The question before the fit, as proposed. Uses edge_points of x6_truth.py, changes nothing there."""
import sys; sys.dont_write_bytecode = True
import numpy as np, cv2
cv2.setNumThreads(1)
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import x6_truth as t
from scipy.spatial.transform import Rotation as Ro
I3 = np.eye(3); D26 = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)], float); D26 /= np.linalg.norm(D26, axis=1)[:, None]
turns = lambda deg: [s*e*deg for e in I3 for s in (-1, 1)]; z3 = np.zeros(3)
NEAR = np.array([np.r_[z3, z3]]+[np.r_[d*.05, z3] for d in D26]+[np.r_[z3, q] for q in turns(.25)])
FIVE = [np.r_[d*.05, z3] for d in D26]; AX5 = [np.r_[s*e*.05, z3] for e in I3 for s in (-1, 1)]; TU = [np.r_[z3, q] for q in turns(.25)]; NONE = [np.zeros(6)]
FAR1 = np.array([np.r_[d*c, q] for c in (.2, .25, .3, .4) for d in D26 for q in [z3]+turns(.25)]+[np.r_[z3, d*c] for c in (2, 3, 4) for d in D26]+[np.r_[d*.25, q] for d in D26 for q in turns(1.)])       # the adviser's 962
FAR = np.array([m for c in (.2, .25, .3, .4) for d in D26 for k in NONE+FIVE+TU+[a+b for a in AX5 for b in TU] for m in [np.r_[d*c, z3]+k] if np.linalg.norm(m[:3]) >= .2-1e-9]+[np.r_[z3, d*c]+k for c in (2, 3, 4) for d in D26 for k in NONE+AX5+TU]+[np.r_[d*.25, q] for d in D26 for q in turns(1.)])
ALL = np.r_[NEAR, FAR1, FAR]; RT = Ro.from_rotvec(np.radians(ALL[:, 3:])).as_matrix().astype(np.float32); assert (len(NEAR), len(FAR1)) == (33, 962)

def outlines(P, r, mask=None):
    E, N = t.edge_points(P, r)
    if mask is not None and len(E):
        K = np.array(r['K']); m = cv2.erode((mask > 0).astype(np.uint8), np.ones((2*(r['wh'][0]//80)+1,)*2)); u, v = ((K[i, i]*E[:, i]/E[:, 2]+K[i, 2]).round().astype(int).clip(0, r['wh'][i]-1) for i in (0, 1)); s = m[v, u] > 0; E, N = E[s], N[s]
    return E, N

def scores(P, r, img, mask=None, EN=None):
    E, N = EN or outlines(P, r, mask); o = np.full(len(ALL), np.nan, np.float32)
    if len(E) < 50: return o, len(E)
    E, N = E.astype(np.float32), N.astype(np.float32); K = np.array(r['K'], np.float32); g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2*r['wh'][0]/800); G = [cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)]; m = np.hypot(*G); m = m+np.quantile(m, .9)+1e-9; G = [x/m for x in G]
    for a in range(0, len(ALL), 128):
        X = np.einsum('mij,nj->mni', RT[a:a+128], E)+ALL[a:a+128, None, :3].astype(np.float32); z = np.maximum(X[..., 2], .05); u, v = K[0, 0]*X[..., 0]/z+K[0, 2], K[1, 1]*X[..., 1]/z+K[1, 2]
        o[a:a+128] = abs(cv2.remap(G[0], u, v, cv2.INTER_LINEAR)*N[:, 0]+cv2.remap(G[1], u, v, cv2.INTER_LINEAR)*N[:, 1]).mean(1)
    return o, len(E)

def answer(o, old=False):
    """None = cannot be asked; else (place right, peak there)"""
    if np.isnan(o[0]): return None
    a, b = o[:33].max(), o[33:995] if old else o[995:]; return bool(a >= b.max()), bool(a >= 1.3*b.mean())
