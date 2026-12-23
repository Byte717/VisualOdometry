"""Lead's own check: root mean square size error per place of the MoGe line, the Uni line and their average on the ten exposed sets, no camera.
cut_pooled = 1 - rms(avg)/sqrt((mean a^2 + mean b^2)/2); cut_better = against the line with the smaller error, known only afterwards. Locked ETH3D scenes are skipped by name."""
import gzip, hashlib, json, re, sys
import numpy as np


def main(argc: int, *argv: str) -> int:
    D, R = argv[1], argv[2]; A, B = ('moge2', 'metricanything_pointmap'), ('unidepth_v2', 'unik3d'); G = np.random.default_rng(10)
    lock = lambda s: int(hashlib.sha256(f'v6split1:eth3d:{s}'.encode()).hexdigest(), 16) % 100 >= 80
    def pl(s, f):
        p = f.split('/'); return p[0] if s in ('KITTI', 'ETH3D') else '/'.join(p[1:4]) if s == 'DIODE' else re.match(r'scene\d+', p[0])[0] if s == 'HAMMER' else int(f)//8 if s == 'NYUv2' else int(p[1])//80 if s == 'DDAD' else f
    T = []; print('%-10s %4s | %5s %5s %5s | c %5s | cut: %6s | %-22s | over MoGe %6s, over Uni %6s' % ('set', 'n', 'MoGe', 'Uni', 'avg', '', 'pooled', 'better line [95%]', '', ''))
    for s, g in (('NYUv2', 0), ('KITTI', 0), ('ETH3D', 0), ('iBims-1', 0), ('DDAD', 0), ('DIODE', 0), ('HAMMER', 0), ('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('FIORD', 'fiord')):
        M, P = {m: {} for m in A+B}, {}
        if g:
            for r in map(json.loads, gzip.open(f'{R}/experiments/R2/gate1_records/{g}.jsonl.gz', 'rt')):
                m, q = r['arm'].rsplit('/', 1)
                if q == 'U' and m in M: M[m][r['id']] = r['e_med']; P[r['id']] = r['scene']
        else:
            for m in M:
                for l in open(f'{D}/{m}/{s}.jsonl'):
                    f = re.search(r'"filename": ?"([^"]+)"', l[:400])[1]
                    if s == 'ETH3D' and lock(f.split('/')[0]): continue
                    v = json.loads(l)['metric_scale']
                    if v and v > 0: M[m][f] = -np.log(v); P[f] = pl(s, f)
        K = sorted(set.intersection(*map(set, M.values()))); U = sorted({P[k] for k in K}, key=str); a, b = [np.array([np.mean([np.mean([M[m][k] for m in L]) for k in K if P[k] == u]) for u in U]) for L in (A, B)]
        def f(i):
            x, y = a[i], b[i]; r = [np.sqrt((v**2).mean()) for v in (x, y, (x+y)/2)]; return r, 2*(x*y).mean()/((x**2).mean()+(y**2).mean()), 100*(1-r[2]/np.sqrt((r[0]**2+r[1]**2)/2)), 100*(1-r[2]/min(r[:2]))
        r, c, cp, cb = f(np.arange(len(U))); w = np.percentile([f(G.integers(0, len(U), len(U)))[3] for _ in range(2000)], [2.5, 97.5]); T.append(r+[cb])
        print('%-10s %4d | %.3f %.3f %.3f | c %5.2f | cut: %6.1f | %6.1f [%6.1f, %5.1f] | over MoGe %6.1f, over Uni %6.1f' % (s, len(U), *r, c, cp, cb, *w, 100*(1-r[2]/r[0]), 100*(1-r[2]/r[1])))
    T = np.array(T); print('mean of the ten sets: MoGe line %.3f, Uni line %.3f, average %.3f; average beats the better line on %d of 10' % (*T[:, :3].mean(0), (T[:, 3] > 0).sum()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
