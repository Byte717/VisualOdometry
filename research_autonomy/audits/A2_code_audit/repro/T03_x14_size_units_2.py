"""T03 candidate 2: size.py's sparse reader returns nan for moved laser points that land where the unmoved map has no support (e.g. above the
top ring / on sky), and push() drops them. A: printed road-set sizes from size.json (original logic) and the relative bias of the up-down push
that would change them. B: synthetic street (geo.picture, seeds 100-109, as scratch/T03_x14_size_units/drop_sim.py): push by the code's reader
vs a dense ray-cast oracle at the landing pixel, (i) sky = 300 m, (ii) sky landings left out (as an evaluation that drops invalid predictions).
No real depth map is local: B shows only how the bias depends on what lies beyond the laser's reach."""
import json, sys, numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'; X = RA+'experiments/X14_old_truth/'; sys.path.insert(0, X)
import geo, size
PX = np.array(size.PX, float)
print('A. set | kind | need, original | printed | smallest relative understatement b of up_down (true = ud/(1-b)) that changes the print')
for t in json.load(open(X+'size.json')):
    if t['set'] not in size.SPARSE: continue
    for kind, k in (('turn', 1.), ('shift', t['near_over_median'])):
        ud = np.array(t[f'{kind} push']['up_down']); px = k*PX; n0 = size.cross(px, ud, t['matters'])
        bc = next(b for b in np.linspace(0, .2, 4001) if f'{size.cross(px, ud/(1-b), t["matters"]):.1f}' != f'{n0:.1f}')
        print(f"   {t['set']} | {kind} | {n0:.3f} | {n0:.1f} | {bc:.4f} (then {size.cross(px, ud/(1-bc), t['matters']):.2f}); at b=.07: {size.cross(px, ud/.93, t['matters']):.1f}")
w, h, f = 640, 480, 560.; out = []
for seed in range(100, 110):
    _, d, K = geo.picture('street', seed); B = geo.world('street', seed); v, u = np.mgrid[:h, :w]
    Dr = np.stack([(u-K[0, 2])/f, (v-K[1, 2])/f, np.ones((h, w))], -1).reshape(-1, 3); tt, _, _ = geo.cast(B, np.zeros(3), Dr); sky = ~np.isfinite(tt).reshape(h, w); dense = np.where(sky, 300., tt.reshape(h, w))
    vv, uu = np.nonzero(d > 0); D = d[vv, uu].astype(float); R = size.reader(d.astype(float), True); i = np.random.default_rng(0).permutation(len(D))[:size.N]
    z0 = size.push(np.log(D[i]/R(np.stack([uu[i]+.01, vv[i]], 1).astype(float))))[0]; o0 = size.push(np.log(D[i]/dense[vv[i], uu[i]]))[0]
    for px in (4, 8):
        for deg in (90, 270):
            q = size.move(uu[i], vv[i], D[i], f, 'turn', px, deg, 0.); r = R(q); x, y = np.rint(q[:, 0]).astype(int), np.rint(q[:, 1]).astype(int); ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            s = np.zeros(len(q), bool); s[ok] = sky[y[ok], x[ok]]; lost = ~np.isfinite(r)
            pc = size.push(np.log(D[i]/r))[0]-z0; po = size.push(np.log(D[i][ok]/dense[y[ok], x[ok]]))[0]-o0; pn = size.push(np.log(D[i][ok & ~s]/dense[y[ok & ~s], x[ok & ~s]]))[0]-o0; kk = ok & ~lost; pk = size.push(np.log(D[i][kk]/dense[y[kk], x[kk]]))[0]-o0
            out.append((px, deg, lost.mean(), (lost & s).mean(), pc, po, pn, pk))
o = np.array(out)
print('B. synthetic street, 10 pictures | px | dir | points lost by reader | of them landing on sky | push code | oracle sky=300 m | oracle, sky landings left out | oracle on the points the reader keeps (gap code-vs-this = how the reader reads, not the drop)')
for px in (4, 8):
    for deg in (90, 270):
        m = (o[:, 0] == px) & (o[:, 1] == deg); print(f'   {px} | {"down" if deg == 90 else "up"} | {o[m, 2].mean():.3f} | {o[m, 3].mean():.3f} | {o[m, 4].mean():.4f} | {o[m, 5].mean():.4f} | {o[m, 6].mean():.4f} | {o[m, 7].mean():.4f}')
    m = o[:, 0] == px; r = lambda c: np.sqrt(np.mean(o[m, c]**2)); print(f'   {px} px RMS: code {r(4):.4f} | oracle sky=300 {r(5):.4f} (code low by {100*(1-r(4)/r(5)):.0f}%) | oracle no sky {r(6):.4f} (code low by {100*(1-r(4)/r(6)):.0f}%) | oracle on kept points {r(7):.4f}: drop alone lowers by {100*(1-r(7)/r(5)):.0f}% (sky=300), {100*(1-r(7)/r(6)):.0f}% (no sky)')
