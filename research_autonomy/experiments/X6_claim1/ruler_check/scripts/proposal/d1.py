"""design: far sets that also carry the small corrections of the near set. busy/truck seeds already looked at. python d1.py <world> <first> <last>"""
import sys; w, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); sys.argv = ['t1.py', w, '0', '0', '0', '/dev/null']
exec(open('t1.py').read().split('for s in range(a, b):')[0])
import gate
near = [np.r_[z3, z3]]+[np.r_[d*.05, z3] for d in D26]+[np.r_[z3, q] for q in turns(.25)]
def plus(L, C): return [x+c for x in L for c in C]
sh = [np.r_[d*c, z3] for c in (.2, .25, .3, .4) for d in D26]; tu = [np.r_[z3, d*c] for c in (2, 3, 4) for d in D26]; axis5 = [np.r_[s*e*.05, z3] for e in I3 for s in (-1, 1)]; t25 = [np.r_[z3, q] for q in turns(.25)]
A = [x for x in plus(sh, near) if np.linalg.norm(x[:3]) >= .2-1e-9]; both = [x for x in plus(sh, plus(axis5, t25)) if np.linalg.norm(x[:3]) >= .2-1e-9]; T2 = plus(tu, near[:1]+axis5+t25)
SETS = {'old': gate.FAR, 'shift x near': np.array(A), 'shift x (5 cm x .25)': np.array(both), 'turn x near': np.array(T2)}; print({k: len(v) for k, v in SETS.items()})
def sc(EN, r, img, M, G=None):
    E, N = EN; E, N = E.astype(np.float32), N.astype(np.float32); K = np.array(r['K'], np.float32); R = Ro.from_rotvec(np.radians(M[:, 3:])).as_matrix().astype(np.float32); o = np.empty(len(M), np.float32)
    for i in range(0, len(M), 128):
        X = np.einsum('mij,nj->mni', R[i:i+128], E)+M[i:i+128, None, :3].astype(np.float32); z = np.maximum(X[..., 2], .05); u, v = K[0, 0]*X[..., 0]/z+K[0, 2], K[1, 1]*X[..., 1]/z+K[1, 2]; o[i:i+128] = abs(cv2.remap(G[0], u, v, cv2.INTER_LINEAR)*N[:, 0]+cv2.remap(G[1], u, v, cv2.INTER_LINEAR)*N[:, 1]).mean(1)
    return o
out = f'd_{w}.jsonl'
for s in range(first, last):
    if time.time()-T0 > 35: break
    if os.path.exists(out) and any(json.loads(l)['seed'] == s for l in open(out)): continue
    r, img, P0 = make(s); g = np.random.default_rng(70000+s); m = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2*r['wh'][0]/800); G = [cv2.Sobel(m, cv2.CV_32F, 1, 0), cv2.Sobel(m, cv2.CV_32F, 0, 1)]; m = np.hypot(*G); m = m+np.quantile(m, .9)+1e-9; G = [x/m for x in G]
    for c in ('0', 'small', 'mid', '+s15', '+d15', '+a15', '+s25', '+d25', '+a25', 'other'):
        e = g.normal(0, .025, 3), g.normal(0, .12, 3); d, q = (np.zeros(3), np.zeros(3)) if c in ('0', 'other') else (e[0]*1.6, e[1]*2) if c == 'mid' else e; P = make(s+500)[2] if c == 'other' else P0
        if c[0] == '+': d = d+I3['sda'.index(c[1])]*g.choice([-1, 1])*float(c[2:])/100
        P = Ro.from_euler('xyz', q, degrees=True).apply(P)+d; P = P[P[:, 2] > .05]; EN = outlines(P, r); t0 = time.process_time(); n = sc(EN, r, img, gate.NEAR, G).max(); row = dict(seed=s, cond=c, n=len(EN[0]), near=float(n))
        for k, M in SETS.items(): v = sc(EN, r, img, M, G); row[k] = float(v.max()); row['m '+k] = float(v.mean())
        row['cpu'] = round(time.process_time()-t0, 2); open(out, 'a').write(json.dumps(row)+'\n')
    print(w, s, round(time.time()-T0), flush=True)
