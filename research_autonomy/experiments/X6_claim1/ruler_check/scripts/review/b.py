"""What today's part (b) says for the faults the lead already knows (trucks 4.4 cm low, photo late; foot 6.6 cm slanted), beside what the truth is off by. python b.py <seconds> <part>"""
import sys, os, json, time; sys.dont_write_bytecode = True
import run, w, numpy as np; from run import p, t
from scipy.spatial.transform import Rotation as Ro
t0 = time.time(); LAY = np.array([[0, 0, 1.], [-1, 0, 0], [0, -1, 0]]); out = 'b.jsonl'; J = [(k, s) for s in range(12) for k in w.ROAD+w.FOOT]
have = {tuple(q[:2]) for q in map(json.loads, open(out))} if os.path.exists(out) else set()
for j, (k, s) in enumerate(J):
    if j % 2 != int(sys.argv[2]) or (k, s) in have: continue
    if time.time()-t0 > float(sys.argv[1]): print('more'); break
    S = w.scene(k, 1000+s, 'day')
    for i, (r, img, mask, P, true) in enumerate(S[:2]):
        if r['set'] == 'trucks':
            a = (15, -15)[i]; r.update(cam=dict(q=Ro.from_matrix(Ro.from_euler('z', a, degrees=True).as_matrix()@LAY).as_quat()[[3, 0, 1, 2]].tolist(), t=[0, 0, 0]), poses=[[int(x), 14*x*1e-6, 0, 0, 1, 0, 0, 0] for x in range(-150000, 150001, 10000)])
        g = np.random.default_rng(0); C = run.conditions(r['set'], i, g); o = {}
        for n in ('right', 'low', 'late28', 'low+late28') if r['set'] == 'trucks' else ('right', 'filed'):
            Q = p.shifted(P, *C[n]); bad = np.zeros(len(Q), bool); x, V, m = t.fit(Q, r, img, mask); b = np.nan if x is None else t.mid(t.change(Q, r, t.cells(t.moved(Q, x, V), bad, r)[0])); o[n] = [run.harm(Q, r, true)[0], float(b)]
        open(out, 'a').write(json.dumps([k, s, i, o])+'\n')
else: print('all done')
