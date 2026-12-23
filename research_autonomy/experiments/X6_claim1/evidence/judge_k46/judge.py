"""Judge's own check of K46. Real NYUv2 line errors with the true camera (exposed); every reader is made up.
1: does R say 'missing' when nothing is missing (real lines, saturated reader)? 2: power of the 5% mark over reader error x correlation. 3: does a 10% jitter remove a size cue that sits only in the exact box ratios?"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[k] = '1'
import sys, json, numpy as np
D = '/private/tmp/claude-501/s/926784174036/scratchpad/dimed/results/main/'
G = np.random.default_rng(4646)


def load():
    E = []
    for m in ('moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d'):
        d = [json.loads(l) for l in open(D+m+'_withK/NYUv2.jsonl')]; E.append({r['filename']: -np.log(r['metric_scale']) for r in d})
    k = sorted(set.intersection(*map(set, E))); return np.array([int(i) for i in k]), np.array([[e[i] for e in E] for i in k])


def boot(site, f, n=300):
    """f: columns whose site sums are redrawn; returns redrawn sums"""
    _, s = np.unique(site, return_inverse=True); q = s.max()+1; W = G.multinomial(q, np.full(q, 1/q), n)
    return np.stack([W @ np.bincount(s, c, q) for c in f], 1)


def ratio(site, a, b, r):
    m = (a+b)/2; B = boot(site, [np.ones(len(a)), r, m, r*m, a, b, a*b]).T; N = B[0]
    return np.percentile((B[3]/N-B[1]*B[2]/N**2)/(B[6]/N-B[4]*B[5]/N**2), [2.5, 97.5])


def gain(site, m, r):
    u = np.unique(site); half = np.isin(site, G.permutation(u)[:len(u)//2]); e = np.zeros(len(m)); f = np.zeros(len(m))
    for h in (half, ~half):
        x, y = m[h]-m[h].mean(), r[h]-r[h].mean(); w = np.clip(((x-y) @ x)/((x-y) @ (x-y)), 0, 1); f[~h] = m[~h]-m[h].mean(); e[~h] = f[~h]+w*(r[~h]-r[h].mean()-f[~h])
    B = boot(site, [e*e, f*f]); q = 100*(1-np.sqrt(B[:, 0]/B[:, 1])); return 100*(1-np.sqrt((e @ e)/(f @ f))), np.percentile(q, 2.5)


def tied(site, sd):
    _, s = np.unique(site, return_inverse=True); return sd*(.5**.5*G.normal(size=s.max()+1)[s]+.5**.5*G.normal(size=len(s)))


def main(argc, *argv):
    i, E = load(); a, b = E[:, :2].mean(1), E[:, 2:].mean(1); a, b = a-a.mean(), b-b.mean(); m = (a+b)/2; P = (a*b).mean(); site = i//8
    print('photos %d, sites of 8 neighbours by file number %d, two-line average %.4f, shared root %.4f, shared part of average %.2f' % (len(m), len(set(site)), m.std(), P**.5, P/m.var()))
    print('1. the truth: 0% missing. The whole shared error is a picture cue that the lines use in part; the reader lacks it fully.')
    for used in (.25, .5, .75):
        o = []
        for _ in range(150):
            h = P/m.var()*m/(1-used); r = h+tied(site, .06); lo, hi = ratio(site, a, b, r); o.append((r.std(), (r-r.mean()) @ m/len(m)/P, lo >= .5, r.std() <= .15))
        print('   lines use %.0f%% of the cue: reader error %.3f, R %.2f, "missing" %.2f, readable (<= .15) %.2f' % (100*used, *np.mean(o, 0)))
    print('2. chance that the lower end of the gain is >= 5% (mean gain), rows reader error, columns correlation of reader error with the lines')
    C = (0, .2, .4, .6, .8); print('        ', *('%13.1f' % c for c in C))
    for sd in (.06, .08, .10, .12, .15, .20):
        L = []
        for c in C:
            o = []
            for _ in range(80):
                r = c*sd*m/m.std()+tied(site, sd*(1-c*c)**.5); g, lo = gain(site, m, r); o.append((lo >= 5, g))
            L.append('%.2f (%+5.1f%%)' % tuple(np.mean(o, 0)))
        print('   %.2f  ' % sd, *L)
    print('3. a cue of .056 that sits only in one exact ratio (spread of ln ratio .3, the photo shows nothing of it); the ratio is jittered, the reader is refitted')
    for jit in (0, .05, .10, .20, .5, 1.):
        o = []
        for _ in range(100):
            t = tied(site, .3); T = t*P**.5/.3; r0 = tied(site, .08); x = t+jit*G.normal(size=len(t)); s = (x @ T)/(x @ x); own = tied(site, (.0021/4)**.5); g, lo = gain(site, -T+own, -(T-s*x)-r0); o.append((g, lo >= 5))
        print('   jitter %3.0f%%: gain %+5.1f%%, mark reached %.2f' % (100*jit, *np.mean(o, 0)))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
