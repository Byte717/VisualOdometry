"""K24, part 0: did C1 learn the video or the single photo? Rules: experiments/X3/K24/PART0.md. Open readings: experiments/X3/K24/NOTES_part0.md.
Uses K23's stored predictions only (CPU, no model). Only `score` computes an error by state, once; every other command prints counts and "ok".

usage: python x3_places.py selftest                       made-up data with a known P; no real file is opened
       python x3_places.py check                          replays the draws, rebuilds the photo lists, compares all fingerprints; prints no error
       python x3_places.py score <out.json> reviewed      runs check, then the one look
`check` and `score` need the node that holds the training views (ilab1) and train_c1.py (found in $VO/code/ra)."""
import collections
import contextlib
import hashlib
import io
import json
import multiprocessing
import os
import sys
import tempfile
import time

import numpy as np

USER = os.environ.get('USER', ''); VO = os.environ.get('VO', f'/common/users/{USER}/vo'); C1 = f'/freespace/local/{USER}/train/c1'
K23 = f'{VO}/results/x3/K23'; PART0 = f'{VO}/results/x3/K24/part0'; DONE = f'{PART0}/SCORED'
RUNS, VIDEO = ('b0', 'b1', 'b2'), 'MetricScenes-video'
FILES = {f'{K23}/preds.jsonl': '97615b0225120f2a5ade47a6799062b1', f'{PART0}/lists.json': '967eff83bac7a3f606c144ad40c149b7'}                       # md5
SETS = dict(main=('42af0e4f5f8cd0f5', 791, 354, 155), apart=('8bb895c5b1071c34', 464, 236, 104), stop=('0ea13046a6b7e334', 148, None, 33))     # sha256, photos, videos, places
NEVER = (2692, 2672, 2712)                    # never drawn photos per run, PART0.md section 2
SECONDS, ALIKE, BIG = 20, .6, 100             # apart: at least 20 s away and likeness under .6; big: more than 100 photos
REDRAWS, GRID = 10000, np.arange(601)/100-2   # c from -2 to 4
WORDS = dict(
    unread='The gap between drawn photos and new videos is too small or too uncertain here. No statement.',
    video="In the MetricScenes videos, most of C1's extra gain on training material also shows on photos it never drew, if it drew other moments of the same video.",
    photo="In the MetricScenes videos, most of C1's extra gain on training material sits in the very photos it drew.",
    open='Not resolved.')


def need(ok, why):
    """Stops the script. `why` never holds an error value."""
    if not ok:
        raise SystemExit(f'STOP: {why}')


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


# ---- photos and states
def replay():
    """Training views in C1's order, how often each run trained on them (views x 3), and the role of every place. Uses C1's own sampler. The stored errors are dropped at once."""
    sys.path.insert(0, f'{VO}/code/ra'); os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import train_c1
    C = [json.load(open(f'{C1}/runs/{x}/config.json')) for x in RUNS]; c = C[0]
    need([x['seed'] for x in C] == [0, 1, 2] and all(dict(x, seed=0) == c for x in C) and (c['lr'], c['new'], c['steps'], c['overfit']) == (4.5e-6, 0, 1700, 0), 'the three configs are not C1')
    with contextlib.redirect_stdout(io.StringIO()):
        R = train_c1.load(c['dirs'])
    need(hashlib.sha256(json.dumps([[r['id'], r['v'], r['p']] for r in R]).encode()).hexdigest()[:12] == c['key'], 'the photo list is not the one of the runs')
    role = {(r['g'], r['scene']): r['role'] for r in R}; R = [{k: r[k] for k in ('g', 'family', 'scene', 'id', 'v', 'p', 's', 'w')} for r in R if r['role'] == 'train']
    with multiprocessing.get_context('fork').Pool(3) as pool:
        N = pool.starmap(_draws, [(R, x['bs'], x['accum']*x['steps'], x['seed'], x['new']) for x in C])
    return R, np.array(N).T, role


def _draws(R, *a):
    from train_c1 import micro
    return np.bincount([i for q in micro(R, *a) for i, _ in q], minlength=len(R))


def thumb(path):
    """Grey 48 x 32 picture, mean 0, length 1. The product of two of them is the likeness r."""
    import cv2
    x = cv2.resize(cv2.imread(path, 0), (48, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel(); x -= x.mean(); return x/(np.linalg.norm(x)+1e-6)


def states(drawn, video, t=None, X=None):
    """photos x runs: d = drawn; n = not drawn, but another photo of its video was; x = nothing of its video drawn.
    With times and thumbs (set apart): n only if every drawn photo of the video is far enough away and unlike enough, else x."""
    S = np.where(drawn, 'd', 'x'); V = collections.defaultdict(list); [V[v].append(i) for i, v in enumerate(video)]
    for v in map(np.array, V.values()):
        for r in range(drawn.shape[1]):
            d = v[drawn[v, r]]
            for i in v[~drawn[v, r]] if len(d) else ():
                if t is None or np.abs(t[d]-t[i]).min().round(2) >= SECONDS and round(float((X[d]@X[i]).max()), 3) < ALIKE:
                    S[i, r] = 'n'
    return S


def pairs(key, S, full):
    """Sorted [place, photo, states] of the photos with a full view, at least one n run and one d run."""
    return sorted([*k, ''.join(s)] for k, s, f in zip(key, S, full) if f and 'n' in s and 'd' in s)


def sha(L):
    return hashlib.sha256('\n'.join(' '.join(x) for x in L).encode()).hexdigest()[:16]


def lists():
    """The three lists, rebuilt from the replay and the pictures, and the big places. Prints counts only."""
    R, N, role = replay(); print('training views', len(R), '| places', len({(r['g'], r['scene']) for r in R}), '| draws per run', N.sum(0).tolist())
    Q = collections.defaultdict(lambda: [np.zeros(3, int), {}])
    for r, n in zip(R, N):
        if r['family'] == VIDEO:
            q = Q[r['scene'], r['id']]; q[0] = q[0]+n; q[1][r['v']] = r['p']
    key = list(Q); full = np.array([0 in Q[k][1] for k in key]); drawn = np.array([Q[k][0] for k in key]) > 0; never = tuple((~drawn[full]).sum(0).tolist())
    # A photo whose full view was not usable for training has no prediction, so it is never scored. Its crop may have been drawn, so it still counts as another photo of its video; its likeness is read from the full view on disk.
    video = [i.split('/')[0] for _, i in key]; t = np.array([int(i.split('/')[1].split('_')[0])/1e6 for _, i in key]); path = [Q[k][1].get(0) or Q[k][1][1].replace('_v1.jpg', '_v0.jpg') for k in key]; need(all(map(os.path.exists, path)), 'a picture is missing')
    with multiprocessing.get_context('fork').Pool(8) as pool:
        X = np.array(pool.map(thumb, path, chunksize=64))
    print('video photos with a full view', full.sum(), '| with a crop only', (~full).sum(), '| places', len({k[0] for k, f in zip(key, full) if f}), '| never drawn per run', list(never)); need(never == NEVER, 'never drawn photos differ from PART0.md')
    L = dict(main=pairs(key, states(drawn, video), full), apart=pairs(key, states(drawn, video, t, X), full), stop=sorted(q[1:] for q in json.load(open(f'{K23}/k23_photos.json'))['stop_clean'] if q[0] == VIDEO))
    for name, (want, *n) in SETS.items():
        q = L[name]; s = ''.join(x[2] for x in q) if name != 'stop' else ''; got = [len(q), len({x[1].split('/')[0] for x in q}), len({x[0] for x in q})]
        print(f'{name:6} photos {got[0]}, videos {got[1]}, places {got[2]}' + (f' | runs n {s.count("n")}, d {s.count("d")}, x {s.count("x")} | n per run {[sum(x[2][r] == "n" for x in q) for r in range(3)]}' if s else ''), '| sha256', sha(q))
        need(sha(q) == want and all(b in (None, a) for a, b in zip(got, n)), f'fingerprint or size of the list {name} differs')
        guard(q, role, 'stop' if name == 'stop' else 'train')
    need(L == json.load(open(f'{PART0}/lists.json')), 'lists.json is not what the replay gives')
    big = {s for s, n in collections.Counter(k[0] for k, f in zip(key, full) if f).items() if n > BIG}; need(len(big) == 7, 'not seven big places'); print('places over 100 photos', len(big), '| photos of main outside them', sum(x[0] not in big for x in L['main'])); return L, big


def guard(L, role, want):
    bad = [x[0] for x in L if role.get(('MetricScenes', x[0])) != want]; need(not bad, f'a gate place or a place of the wrong side is in a list ({len(bad)} photos)')


# ---- predictions
def predictions(path=f'{K23}/preds.jsonl'):
    P = [json.loads(x) for x in open(path)]; D = {(r['scene'], r['id']): r for r in P if r['family'] == VIDEO}; need(len(D) == sum(r['family'] == VIDEO for r in P), 'a photo stands twice in preds.jsonl'); return P, D


def pick(D, L, want):
    """Rows of the photos of a list, in its order."""
    miss = [x for x in L if (x[0], x[1]) not in D]; need(not miss, f'{len(miss)} photos are missing in preds.jsonl'); R = [D[x[0], x[1]] for x in L]
    need(all(r['role'] == want for r in R), 'wrong role in preds.jsonl'); need(all(len(r['s']) == 3 and np.isfinite([r['e'], r['s0'], *r['s']]).all() for r in R), 'a prediction is missing or not finite'); return R


def order(P):
    """The three columns of ln S belong to b0, b1, b2 in this order: each must repeat the stop errors its own run logged at the last step, and no other run may fit as well. Stop photos only; prints no value."""
    from train_c1 import summary
    R = [dict(g=r['g'], scene=r['scene'], v=0) for r in P if r['role'] == 'stop']; E = errors([r for r in P if r['role'] == 'stop'])[1]; new = [summary(R, x) for x in E.T]
    log = [[json.loads(x) for x in open(f'{C1}/runs/{b}/log.jsonl')][-1] for b in RUNS]; need(all(q['step'] == 1700 and 'stop' in q for q in log), 'a log does not end at step 1,700')
    d = np.array([[max(abs(q['stop'][f]-n[f]) for f in n if f != 'macro') for n in new] for q in log]); need((d.diagonal() < .002).all() and (d.argmin(0) == range(3)).all() and (d.argmin(1) == range(3)).all(), 'the columns of preds.jsonl do not fit the runs')


# ---- the number, PART0.md section 4
def errors(R):
    """MoGe-2's error per photo; C1's error per photo and run."""
    e, s0, s = (np.array([r[k] for r in R], float) for k in ('e', 's0', 's')); return abs(e), abs(e[:, None]+s-s0[:, None])


def by_place(L, v):
    """places x columns, photos equal in a place."""
    T = collections.defaultdict(list); [T[x[0]].append(q) for x, q in zip(L, v)]; return np.array([np.mean(T[p], 0) for p in sorted(T)])


def train_table(L, R):
    """places x (U, D, M)."""
    M, E = errors(R); S = np.array([list(x[2]) for x in L]); n, d = S == 'n', S == 'd'; return by_place(L, np.c_[(E*n).sum(1)/n.sum(1), (E*d).sum(1)/d.sum(1), M])


def stop_table(L, R):
    """places x (C, K)."""
    K, E = errors(R); return by_place(L, np.c_[E.mean(1), K])


def stat(a, b):
    """N and G from the means over places (last axis: U, D, M and C, K)."""
    a, b = np.log(a), np.log(b); return a[..., 0]-a[..., 1], b[..., 0]-b[..., 1]-a[..., 1]+a[..., 2]


def part(A, B, n=REDRAWS):
    """N, G, T = N - .5 G and P = N / G with 95% intervals. Training and stop places are redrawn separately."""
    N, G = map(float, stat(A.mean(0), B.mean(0))); g = np.random.default_rng(0)
    a, b = stat(A[g.integers(len(A), size=(n, len(A)))].mean(1), B[g.integers(len(B), size=(n, len(B)))].mean(1)); ci = lambda x: np.percentile(x, [2.5, 97.5]).tolist()
    lo, hi = np.percentile(a-GRID[:, None]*b, [2.5, 97.5], axis=1); k = np.flatnonzero((lo <= 0) & (hi >= 0))
    return dict(places=len(A), stop_places=len(B), N=[N, *ci(a)], N_percent=[100*(np.exp(x)-1) for x in (N, *ci(a))], G=[G, *ci(b)], T=[N-.5*G, *ci(a-.5*b)],
                P=[N/G, *(GRID[k[[0, -1]]].round(2).tolist() if len(k) else (None, None))], P_note='' if len(k) and k[0] > 0 and k[-1] < 600 and len(k) == k[-1]-k[0]+1 else 'the interval reaches the end of the range -2 to 4, has a hole or is empty')


def verdict(m, a):
    """The first line that fits. m = main, a = apart."""
    if m['G'][1] <= .1 or a['G'][1] <= .1:
        return 'unread'
    if m['T'][2] < 0 and a['T'][2] < 0:
        return 'video'
    return 'photo' if m['T'][1] > 0 and a['P'][0] > .5 else 'open'


# ---- commands
def check():
    """Everything that must hold before the look. Returns what `score` needs."""
    t = time.time()
    for p, want in FILES.items():
        need(md5(p) == want, f'md5 of {os.path.basename(p)} differs')
    L, big = lists(); P, D = predictions(); order(P); R = {k: pick(D, L[k], 'stop' if k == 'stop' else 'train') for k in L}
    print('predictions: every photo of the three lists is there, roles right, all values finite; the three columns belong to b0, b1, b2\nno gate place in a list\nok, %.0f s' % (time.time()-t), flush=True); return L, big, R


def free(out, word, done=DONE):
    need(word == ('reviewed',), 'the word `reviewed` is needed: python x3_places.py score <out.json> reviewed'); need(out.endswith('.json') and os.path.isdir(os.path.dirname(os.path.abspath(out))), 'the result must be a .json file in a folder that exists')
    need(not os.path.exists(out) and not os.path.exists(done), 'scored already, there is only one look')


def score(out, load=check, done=DONE):
    """The one look. `load` and `done` are changed by the self test only."""
    L, big, R = load(); B = stop_table(L['stop'], R['stop']); T = {k: part(train_table(L[k], R[k]), B) for k in ('main', 'apart')}; v = verdict(T['main'], T['apart'])
    i = [j for j, x in enumerate(L['main']) if x[0] not in big]; small = part(train_table([L['main'][j] for j in i], [R['main'][j] for j in i]), B)
    o = dict(verdict=v, words=WORDS[v], **T, report_only_main_without_big_places=small, protocol='setting U, no alignment, view at 1,200 tokens; K23 predictions of b0, b1, b2 at step 1,700; 95% intervals, 10,000 redraws, seed 0', script_md5=md5(os.path.abspath(__file__)), md5={os.path.basename(k): x for k, x in FILES.items()})
    json.dump(o, open(out+'.tmp', 'w'), indent=1); os.replace(out+'.tmp', out); open(done, 'w').write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {os.path.basename(out)} {o["script_md5"]}\n'); show(o)


def show(o):
    f = lambda x, d=3: '%s [%s, %s]' % tuple('-' if y is None else f'{y:.{d}f}' for y in x)
    for k, name in (('main', 'main'), ('apart', 'apart'), ('report_only_main_without_big_places', 'report only: main without the seven big places')):
        q = o[k]; print(f"{name}, {q['places']} places\n  N: never drawn against drawn {f(q['N_percent'], 1)} % (ln {f(q['N'])})\n  G: whole gap to new videos {f(q['G'])}\n  T = N - .5 G {f(q['T'])}\n  P = N / G {f(q['P'], 2)} {q['P_note']}")
    print('VERDICT', o['verdict'].upper()+':', o['words'], *([f"P = {f(o['main']['P'], 2)} in main, {f(o['apart']['P'], 2)} in apart."] if o['verdict'] == 'open' else []), '\nWhat may not be said: PART0.md, section 5.')


# ---- self test, made-up data only
def world(g, G, P, places=155, stops=33):
    """Lists and prediction rows with a known truth: on drawn photos C1's error is exp(-.5 - G) of MoGe-2's, on never drawn ones exp(-.5 - (1 - P) G), on new videos exp(-.5), all times chance. Then N = P G."""
    key, video, t = [], [], []
    for p in range(places):
        for v in range(g.integers(1, 4)):
            for x in np.sort(g.choice(40, g.integers(2, 9), replace=False)):
                key.append((f'p{p}', f'v{p}.{v}/{x}')); video.append(f'v{p}.{v}'); t.append(6.68*x)
    X = g.normal(size=(len(key), 40)); X /= np.linalg.norm(X, axis=1, keepdims=True); drawn = g.random((len(key), 3)) < .55; t = np.array(t)
    def rows(k, f, role):           # f: true factor per photo and run. Place, photo and run noise; the sign of the error is random
        c = {}; m = np.array([c.setdefault(p, .27*np.exp(g.normal(0, .5))) for p, _ in k])*np.exp(g.normal(0, .3, len(k))); c = {}; h = np.array([c.setdefault(p, g.normal(0, .25)) for p, _ in k]); E = m[:, None]*f*np.exp(h[:, None]+g.normal(0, .25, f.shape)); e = m*g.choice([-1, 1], len(k)); s0 = g.normal(0, 1, len(k)); s = E*g.choice([-1, 1], (len(k), 1))-e[:, None]+s0[:, None]
        return {q: dict(family=VIDEO, scene=q[0], id=q[1], role=role, e=e[i], s0=s0[i], s=list(s[i])) for i, q in enumerate(k)}
    D = rows(key, np.exp(-.5-G*np.where(drawn, 1, 1-P)), 'train'); st = [(f'q{p}', f'w{p}/{i}') for p in range(stops) for i in range(5)]; D.update(rows(st, np.full((len(st), 3), np.exp(-.5)), 'stop'))
    full = np.ones(len(key), bool); return dict(main=pairs(key, states(drawn, video), full), apart=pairs(key, states(drawn, video, t, X), full), stop=[list(x) for x in st]), D


def stops(f, *a):
    """Does the call stop the script?"""
    try:
        f(*a); return False
    except SystemExit:
        return True


def selftest():
    # 1. states by hand: one video of five photos at 0, 10, 20, 40, 41 s, one other video. Run 0 drew the first; run 1 the first and the last; run 2 only the other video
    d = np.zeros((6, 3), bool); d[0, 0] = d[0, 1] = d[4, 1] = d[5, 2] = True; v = ['a']*5+['b']; t = np.array([0, 10, 20, 40, 41, 0.]); X = np.eye(6); X[3] = [.6, 0, 0, .8, 0, 0]
    need([''.join(x) for x in states(d, v)] == ['ddx', 'nnx', 'nnx', 'nnx', 'ndx', 'xxd'], 'states'); need([''.join(x) for x in states(d, v, t, X)] == ['ddx', 'xxx', 'nnx', 'xxx', 'ndx', 'xxd'], 'states, set apart')       # exactly 20 s counts, exactly .6 does not
    k = [('p', str(i)) for i in range(6)]; need(pairs(k, states(d, v), [True]*6) == [['p', '4', 'ndx']] and pairs(k, states(d, v), [True]*4+[False]*2) == [], 'pairs')
    # 2. the number by hand: U = .3, D = .125, M = .35, C = .3, K = .6, so N = ln 2.4 and G = ln 1.4
    row = lambda m, E: dict(e=m, s0=2., s=[2-m+x for x in E]); L = [['p', '0', 'nnd'], ['q', '0', 'ndd'], ['q', '1', 'dnx']]; A = train_table(L, [row(-.5, (.4, -.2, .1)), row(.3, (.2, -.1, .3)), row(-.1, (-.1, .4, 9))])
    B = stop_table([['r', '0'], ['s', '0'], ['s', '1']], [row(.5, (.1, -.2, .3)), row(-.6, (.3, .3, .3)), row(.8, (.5, -.5, .5))]); need(np.allclose(A, [[.3, .1, .5], [.3, .15, .2]]) and np.allclose(B, [[.2, .5], [.4, .7]]), 'tables'); q = part(A, B, 200); need(np.allclose([q['N'][0], q['G'][0]], np.log([2.4, 1.4])), 'N and G')
    # 3. the verdict lines and their order
    r = lambda g, lo, hi, p: dict(G=[1, g, 2], T=[0, lo, hi], P=[p]); lo, mid, up = r(.5, -.3, -.1, .1), r(.5, -.1, .1, .5), r(.5, .1, .3, .9); thin = r(.1, -.3, -.1, .1)
    need([verdict(*x) for x in ((lo, lo), (lo, mid), (mid, lo), (up, up), (up, r(.5, -.1, .1, .51)), (up, mid), (mid, up), (mid, mid), (up, lo), (lo, up), (thin, lo), (lo, thin), (up, thin))] == ['video', 'open', 'open', 'photo', 'photo', 'open', 'open', 'open', 'open', 'open', 'unread', 'unread', 'unread'], 'verdict')
    # 4. refusals
    with tempfile.TemporaryDirectory() as f:
        out, done = f'{f}/score.json', f'{f}/SCORED'; need(not stops(free, out, ('reviewed',), done) and stops(free, out, (), done) and stops(free, out, ('yes',), done) and stops(free, f'{f}/no/score.json', ('reviewed',), done), 'word or folder'); need(stops(main, 3, 'x', 'score', out) and stops(main, 4, 'x', 'score', f'{f}/no/score.json', 'reviewed'), 'command line'); open(done, 'w').close(); need(stops(free, out, ('reviewed',), done), 'second look, other name'); os.remove(done); open(out, 'w').close(); need(stops(free, out, ('reviewed',), done), 'second look')
    with tempfile.TemporaryDirectory() as f:       # the whole path of `score`, on a made-up world
        L, D = world(np.random.default_rng(5), .9, .5); R = {k: pick(D, L[k], 'stop' if k == 'stop' else 'train') for k in L}; out, done, text = f'{f}/score.json', f'{f}/SCORED', io.StringIO()
        with contextlib.redirect_stdout(text):
            score(out, lambda: (L, {'p0', 'p1'}, R), done)
        o, text = json.load(open(out)), text.getvalue(); need(os.path.exists(done) and stops(free, out, ('reviewed',), done) and stops(free, f'{f}/other.json', ('reviewed',), done) and WORDS[o['verdict']] in text and text.count('P = N / G') == 3 and o['main']['places']-o['report_only_main_without_big_places']['places'] == 2, 'dry run of score')
        o['main']['P'] = [9., None, None]
        with contextlib.redirect_stdout(io.StringIO()):
            show(o)         # an empty interval must not stop the printing
    role = {('MetricScenes', 'p'): 'train', ('MetricScenes', 'g'): 'gate'}; need(not stops(guard, [['p', '0']], role, 'train') and stops(guard, [['p', '0'], ['g', '0']], role, 'train') and stops(guard, [['p', '0']], role, 'stop') and stops(guard, [['new', '0']], role, 'train'), 'gate place')
    D = {('p', '0'): dict(row(.1, (1, 2, 3)), role='train')}; need(not stops(pick, D, [['p', '0', 'nnd']], 'train') and stops(pick, D, [['p', '1', 'nnd']], 'train') and stops(pick, D, [['p', '0']], 'stop') and stops(pick, {('p', '0'): dict(row(.1, (1, np.nan, 3)), role='train')}, [['p', '0', 'nnd']], 'train'), 'missing photo'); print('states, numbers by hand, verdict lines, refusals, dry run of score: ok', flush=True)
    # 5. made-up worlds with a known P
    for G, P, want, least in ((.9, 0, 'video', 19), (.9, 1, 'photo', 19), (.9, .5, 'open', 17), (0, .5, 'unread', 19)):
        c, p, n, cover = collections.Counter(), [], [], 0
        for s in range(20):
            L, D = world(np.random.default_rng([s, int(10*G), int(10*P)]), G, P); R = {k: pick(D, L[k], 'stop' if k == 'stop' else 'train') for k in L}; B = stop_table(L['stop'], R['stop']); m, a = (part(train_table(L[k], R[k]), B, 2000) for k in ('main', 'apart')); c[verdict(m, a)] += 1; p.append([m['P'][0], a['P'][0]]); n.append([m['N'][0], a['N'][0]]); cover += m['P'][1] is not None and m['P'][1] <= P <= m['P'][2]
            for q in (m, a):
                need(q['P_note'] or (q['P'][1] <= .5 <= q['P'][2]) == (q['T'][1] <= 0 <= q['T'][2]), 'the intervals of P and T disagree')
        print(f'true gap {G}, true P {P}: {dict(c)} of 20 | photos {len(L["main"])} and {len(L["apart"])}' + (f' | median P %.2f and %.2f, main interval holds the true P in {cover}' % tuple(np.median(p, 0)) if G else ''), flush=True)
        need(c[want] >= least, f'{want} came out too rarely'); need(not G or abs(np.median(p, 0)-P).max() < .1 and abs(np.mean(n, 0)-P*G).max() < .05, 'P or N is off')
    print('ok')


def main(argc: int, *argv: str) -> int:
    c = argv[1] if argc > 1 else ''
    if c == 'score' and argc > 2:
        free(argv[2], argv[3:]); score(argv[2])
    elif c in ('selftest', 'check') and argc == 2:
        dict(selftest=selftest, check=check)[c]()
    else:
        print(__doc__); return 2
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
