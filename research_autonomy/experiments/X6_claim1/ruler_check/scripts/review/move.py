"""The move that today's fit() finds, stored: python move.py <seconds>"""
import sys, time, json, os; sys.dont_write_bytecode = True
import w, run, numpy as np; from run import p, t
from scipy.spatial.transform import Rotation as Ro
LAY = np.array([[0, 0, 1.], [-1, 0, 0], [0, -1, 0]]); out = 'move.jsonl'; have = {tuple(json.loads(l)[:3]) for l in open(out)} if os.path.exists(out) else set(); t0 = time.time()
for s in range(10):
    for k in w.ROAD+w.FOOT:
        l = ('day', 'day', 'day', 'day', 'day', 'day', 'day', 'blur', 'night', 'night')[s]
        if (k, s, l) in have: continue
        if time.time()-t0 > float(sys.argv[1]): print('more'); sys.exit()
        O = []
        for i, (r, img, mask, P, true) in enumerate(w.scene(k, 1000+s, l)[:2]):
            v = 14.
            if r['set'] == 'trucks': a = (15, -15)[i]; r.update(cam=dict(q=Ro.from_matrix(Ro.from_euler('z', a, degrees=True).as_matrix()@LAY).as_quat()[[3, 0, 1, 2]].tolist(), t=[0, 0, 0]), poses=[[int(x), v*x*1e-6, 0, 0, 1, 0, 0, 0] for x in range(-150000, 150001, 10000)])
            C = run.conditions(r['set'], i, np.random.default_rng([s, i])); o = {}
            for n in ('right', '4cm', 'low', 'late28', 'low+late28') if r['set'] == 'trucks' else ('right', '4cm', 'filed'):
                x, V, m = t.fit(p.shifted(P, *C[n]), r, img, mask); y = None
                if x is not None:       # the whole move at 10 m ahead, time included, in cm: side, down, ahead
                    X = np.array([[0, 0, 10.]]); y = ((t.moved(X, x, V)-X)[0]*100).round(2).tolist()+(np.r_[x, 0][3:6]*.2).round(3).tolist()+[float(x[6])*10 if len(x) > 6 else 0, *(x[:3]*5).round(2).tolist()]
                o[n] = y
            O.append(o)
        open(out, 'a').write(json.dumps([k, s, l, O])+'\n')
print('all done')
