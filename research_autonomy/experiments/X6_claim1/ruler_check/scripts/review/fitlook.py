import sys, time; sys.dont_write_bytecode = True
import w, run, numpy as np; from run import p, t
from scipy.spatial.transform import Rotation as Ro
t0 = time.time(); print('wanted move, cm: -2.7 +4.1 +4.4 (side, down, ahead), no turn')
for s in range(int(sys.argv[1]), 12):
    for k in w.FOOT:
        if time.time()-t0 > 45: sys.exit()
        r, img, mask, P, true = w.scene(k, 1000+s, 'day')[0]; Q = p.shifted(P, (2.7, -4.1, -4.4)); bad = np.zeros(len(Q), bool); x, V, n = t.fit(Q, r, img, mask); g0 = t.cells(Q, bad, r)[0]
        M = t.moved(Q, x, V); g = t.cells(M, bad, r)[0]; b = t.mid(t.change(Q, r, g)); e = lambda C: run.harm(C, r, true)[0]
        best = t.mid(t.change(Q, r, t.cells(P, np.zeros(len(P), bool), r)[0])); print(f"{k:7s} {s} outlines {n} | found cm {np.round(x[:3]*5, 1)} deg {np.round(x[3:6]*.2, 2)} | truth off: filed {e(Q):+.3f}, after the fit {e(M):+.3f}, right laser {e(P):+.3f} | (b) says {b:+.3f}, a perfect fit would say {best:+.3f}", flush=True)
