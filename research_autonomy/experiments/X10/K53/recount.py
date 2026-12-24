"""K53, recount by the lead with own code: ensemble errors again from the stored maps, cameras and pools again from the stored guesses, own draws (place by place), set averages fitted again in every draw. Report only.
usage (ilab1): python recount.py <vo folder> <K53 map folder>"""
import collections, json, sys
import cv2, numpy as np
M = ('metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d')
def main(argc, *argv):
    V, B = argv[1], argv[2]; R = [r for r in (json.loads(l) for l in open(f'{V}/data/r4/B/full/index.jsonl') if '"half": "dev"' in l)]; nm = lambda i: i.replace('/', '__'); E = collections.defaultdict(list); G = {m: {} for m in M}
    for m in M:
        for l in open(f'{V}/results/r4/B_members/{m}.jsonl'):
            q = json.loads(l) if l.split('"id": "', 1)[1].split('"', 1)[0] in {r['id'] for r in R} else None
            if q: G[m][q['id']] = q['fov']
    lf = lambda a: -np.log(2*np.tan(np.radians(a)/2)); gt = {}
    for r in R:
        z = np.load(f"{V}/data/r4/B/full/{r['npz']}"); d = z['depth']; h, w = z['rgb'].shape[:2]; k = 384/max(h, w); s = (round(w*k), round(h*k)); g = cv2.resize(d, s, interpolation=cv2.INTER_NEAREST); gt[r['id']] = (round(w/h, 2), np.degrees(2*np.arctan(w/2/z['K'][0, 0])))
        for a, f in (('U', f'{V}/results/r4/B_members/maps/%s_U'), ('own', f'{B}/own/%s_S'), ('pool', f'{B}/pool/%s_S'), ('K', f'{B}/K/%s_K')):
            with np.errstate(all='ignore'): L = sum(np.log(cv2.resize(np.load(f'{f % m}/{nm(r["id"])}.npy').astype('f4'), s, interpolation=cv2.INTER_NEAREST).astype('f8')) for m in M)/4
            v = (g > 0) & np.isfinite(g) & np.isfinite(L); E[a].append(float(np.median((L-np.log(np.where(v, g, 1)))[v])))
    S = np.array([r['family'] for r in R]); P = np.array([r['scene'] for r in R]); cam = {}
    for key in sorted({(r['family'], gt[r['id']][0]) for r in R}):                    # cameras: angle at most 2% above the smallest of the group
        lo = None
        for r in sorted((r for r in R if (r['family'], gt[r['id']][0]) == key), key=lambda r: gt[r['id']][1]):
            if lo is None or gt[r['id']][1] > 1.02*lo: lo = gt[r['id']][1]
            cam[r['id']] = key+(lo,)
    dl = []
    for r in R:
        o = collections.defaultdict(list); [o[q['scene']].append(q['id']) for q in R if cam[q['id']] == cam[r['id']]]; n = len(o); o.pop(r['scene'], None)
        dl.append(0. if n < 3 else np.mean([np.mean([np.mean([lf(G[m][i]) for i in I]) for I in o.values()])-lf(G[m][r['id']]) for m in M]))
    E = {k: np.array(v) for k, v in E.items()}; E['A0'] = E['U']+.65*np.array(dl); sets = list(dict.fromkeys(S)); print(len(R), 'photos', len(set(cam.values())), 'cameras', len(sets), 'sets')
    def gains(rng=None, keep=sets, off=False):
        o = collections.defaultdict(list)
        for s in keep:
            U = sorted(set(P[S == s])); U = U if rng is None else [U[i] for i in rng.integers(0, len(U), len(U))]; J = [IX[s, u] for u in U]
            for a, e in E.items():
                c = np.mean([e[j].mean() for j in J]) if off else 0.; o[a].append(np.mean([abs(e[j]-c).mean() for j in J]))
        return {a: np.mean(v) for a, v in o.items()}
    IX = {(s, u): np.flatnonzero((S == s) & (P == u)) for s in sets for u in set(P[S == s])}
    for off in (False, True):
        for t, keep in (('ten sets', sets), ('without KITTI, DDAD', [s for s in sets if s not in ('KITTI', 'DDAD')])):
            m = gains(None, keep, off); g = np.random.default_rng(7); D = [gains(g, keep, off) for _ in range(600)]; print('set average off' if off else 'plain', '|', t, {a: round(x, 4) for a, x in m.items()}, ' | '.join('%s over %s %.1f [%.1f, %.1f]' % (a, b, 100*(1-m[a]/m[b]), *np.percentile([100*(1-d[a]/d[b]) for d in D], [2.5, 97.5])) for a, b in (('own', 'U'), ('A0', 'U'), ('pool', 'U'), ('K', 'U'), ('pool', 'own'), ('pool', 'K'))))
    return 0
if __name__ == '__main__': sys.exit(main(len(sys.argv), *sys.argv))
